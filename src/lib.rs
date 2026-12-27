//! Single-image, local Z-Image-Turbo inference.

mod checkpoint;
mod packed;
#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::z_image::{
    AutoEncoderKL, ZImageTextEncoder, ZImageTransformer2DModel, get_schedule, postprocess_image,
};
use checkpoint::Checkpoint;
use image::RgbImage;
use mage_inference::noise::Noise;
use tokenizers::Tokenizer;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub seed: u32,
}

fn tokenize(root: &Path, prompt: &str, limit: usize) -> Result<Vec<u32>> {
    let path = root.join("tokenizer/tokenizer.json");
    let mut tokenizer = Tokenizer::from_file(&path)
        .map_err(anyhow::Error::from_boxed)
        .with_context(|| format!("loading {}", path.display()))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(anyhow::Error::from_boxed)?;
    // Qwen3's one-user chat template, with generation prompt and thinking enabled.
    let chat = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let tokens = tokenizer
        .encode(chat, false)
        .map_err(anyhow::Error::from_boxed)?;
    ensure!(!tokens.is_empty(), "tokenizer returned no tokens");
    Ok(tokens.get_ids().iter().take(limit).copied().collect())
}

fn denoise(
    mut x: Tensor,
    steps: usize,
    shift: f64,
    predict: impl Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    // get_schedule takes the log of the static FlowMatch shift.
    let sigmas = get_schedule(steps, shift.ln());
    for (i, pair) in sigmas.windows(2).enumerate() {
        eprintln!("Denoising {}/{steps}", i + 1);
        let t = Tensor::new(&[(1.0 - pair[0]) as f32], x.device())?;
        let pred = predict(&x, &t)?;
        // Z-Image predicts negative velocity. Accumulate Euler updates in f32.
        x = (x + (pred.to_dtype(DType::F32)? * (pair[0] - pair[1]))?)?;
    }
    Ok(x)
}

/// Run the three model stages sequentially so their weights need not coexist.
/// The memory-mapped local checkpoint files must not change during inference.
pub fn generate(
    root: &Path,
    prompt: &str,
    opts: Options,
    device: &Device,
    dtype: DType,
) -> Result<RgbImage> {
    let Options {
        width,
        height,
        steps,
        seed,
    } = opts;
    ensure!(
        [width, height]
            .iter()
            .all(|&n| n > 0 && n.is_multiple_of(16) && u32::try_from(n).is_ok()),
        "width and height must be positive multiples of 16"
    );
    ensure!(steps > 0, "steps must be positive");
    let ckpt = Checkpoint::load(root)?;
    let ids = tokenize(root, prompt, ckpt.text.max_position_embeddings)?;
    let len = ids.len();
    let axes = &ckpt.transformer.axes_lens;
    ensure!(
        len + 1 < axes[0] && height / 16 <= axes[1] && width / 16 <= axes[2],
        "prompt or image exceeds transformer rotary position limits"
    );
    let features = {
        let vb = ckpt.text_weights.builder(dtype, device)?;
        let encoder = ZImageTextEncoder::new(&ckpt.text, vb).context("loading text encoder")?;
        let input = Tensor::from_vec(ids, (1, len), device)?;
        encoder.forward(&input).context("encoding prompt")?
    };
    let mask = Tensor::ones((1, len), DType::U8, device)?;
    let shape = (1, ckpt.transformer.in_channels, 1, height / 8, width / 8);
    let noise = Noise::new(seed).latent(shape.1 * shape.3 * shape.4);
    let x = Tensor::from_vec(noise, shape, device)?;
    let x = {
        let vb = ckpt.transformer_weights.builder(dtype, device)?;
        if device.is_cpu() && mage_inference::candle09::enabled() {
            let model = packed::Transformer::new(&ckpt.transformer, vb)
                .context("loading packed transformer")?;
            denoise(x, steps, ckpt.shift, |x, t| {
                model.forward(&x.to_dtype(dtype)?, t, &features, &mask)
                    .context("predicting Z-Image velocity")
            })?
        } else {
            let model =
                ZImageTransformer2DModel::new(&ckpt.transformer, vb).context("loading transformer")?;
            denoise(x, steps, ckpt.shift, |x, t| {
                model
                    .forward(&x.to_dtype(dtype)?, t, &features, &mask)
                    .context("predicting Z-Image velocity")
            })?
        }
    };
    let vb = ckpt.vae_weights.builder(DType::F32, device)?;
    let vae = AutoEncoderKL::new(&ckpt.vae, vb).context("loading VAE")?;
    let image = vae.decode(&x.squeeze(2)?).context("decoding latents")?;
    to_rgb(&image, width, height)
}

fn to_rgb(image: &Tensor, width: usize, height: usize) -> Result<RgbImage> {
    ensure!(
        image.dims() == [1, 3, height, width],
        "unexpected VAE output shape: {:?}",
        image.dims()
    );
    let pixels = postprocess_image(image)?
        .squeeze(0)?
        .permute((1, 2, 0))?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<u8>()?;
    RgbImage::from_raw(width as u32, height as u32, pixels).context("unexpected VAE output size")
}
