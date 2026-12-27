use std::fs;

use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::z_image::{ZImageTextEncoder, ZImageTransformer2DModel};
use serde_json::json;
use tokenizers::{
    AddedToken, models::wordlevel::WordLevel, pre_tokenizers::whitespace::WhitespaceSplit,
};

use super::*;

#[test]
fn shifted_euler_uses_complementary_time_and_negative_velocity() -> Result<()> {
    // Shift 3 maps [1, 1/2, 0] to [1, 3/4, 0]. Predict x + t:
    // x1 = 2 + 1/4 * 2 = 2.5, x2 = 2.5 + 3/4 * 2.75 = 4.5625.
    let x = Tensor::new(&[2f32], &Device::Cpu)?;
    let result = denoise(x, 2, 3., |x, t| Ok((x + t)?.to_dtype(DType::BF16)?))?;
    assert_eq!(result.to_vec1::<f32>()?, [4.5625]);
    Ok(())
}

#[test]
fn vae_planes_are_clipped_and_interleaved_in_rgb_order() -> Result<()> {
    let planes = Tensor::from_vec(
        vec![-2f32, 1., 0., -0.5, 2., 0.5],
        (1, 3, 1, 2),
        &Device::Cpu,
    )?;
    let rgb = to_rgb(&planes, 2, 1)?;
    assert_eq!(rgb.as_raw(), &[0, 127, 255, 255, 63, 191]);
    // A transposed image has the same byte count but the wrong row stride.
    assert!(to_rgb(&planes, 1, 2).is_err());
    Ok(())
}

// Ask the real Candle modules for parameter names and shapes. Replace random
// initialization with reproducible, fan-in-scaled weights before saving.
fn weights<T>(path: &Path, build: impl FnOnce(VarBuilder) -> candle_core::Result<T>) -> Result<()> {
    let vars = VarMap::new();
    build(VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu))?;
    let mut rng = Noise::new(123);
    {
        let data = vars.data().lock().unwrap();
        let mut keys: Vec<_> = data.keys().collect();
        keys.sort();
        for name in keys {
            let var = &data[name];
            let values = if var.rank() == 1 {
                vec![if name.ends_with("bias") { 0. } else { 1. }; var.elem_count()]
            } else {
                let scale = (var.dims()[1..].iter().product::<usize>() as f32).sqrt();
                rng.latent(var.elem_count())
                    .into_iter()
                    .map(|v| v / scale)
                    .collect()
            };
            var.set(&Tensor::from_vec(values, var.shape(), &Device::Cpu)?)?;
        }
    }
    vars.save(path)?;
    Ok(())
}

fn checkpoint(root: &Path) -> Result<()> {
    for dir in [
        "text_encoder",
        "transformer",
        "vae",
        "scheduler",
        "tokenizer",
    ] {
        fs::create_dir(root.join(dir))?;
    }
    let text = json!({
        "vocab_size": 8, "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 8, "max_position_embeddings": 32
    });
    let dit = json!({
        "dim": 32, "cap_feat_dim": 16, "n_layers": 1, "n_refiner_layers": 1,
        "n_heads": 2, "n_kv_heads": 2, "axes_dims": [4, 6, 6], "axes_lens": [64, 8, 8]
    });
    let vae = json!({
        "block_out_channels": [8, 8, 8, 8], "layers_per_block": 1, "norm_num_groups": 4
    });
    let scheduler = json!({
        "_class_name": "FlowMatchEulerDiscreteScheduler", "shift": 3.0,
        "use_dynamic_shifting": false
    });
    fs::write(root.join("text_encoder/config.json"), text.to_string())?;
    fs::write(root.join("transformer/config.json"), dit.to_string())?;
    fs::write(root.join("vae/config.json"), vae.to_string())?;
    fs::write(
        root.join("scheduler/scheduler_config.json"),
        scheduler.to_string(),
    )?;

    let vocab = ["[UNK]", "user", "red", "blue", "assistant"]
        .into_iter()
        .enumerate()
        .map(|(i, token)| (token.to_owned(), i as u32))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .build()
        .map_err(anyhow::Error::from_boxed)?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer.add_special_tokens(&[
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
    ]);
    tokenizer
        .save(root.join("tokenizer/tokenizer.json"), false)
        .map_err(anyhow::Error::from_boxed)?;

    let text = serde_json::from_value(text)?;
    let dit = serde_json::from_value(dit)?;
    let vae = serde_json::from_value(vae)?;
    weights(&root.join("text_encoder/model.safetensors"), |vb| {
        ZImageTextEncoder::new(&text, vb)
    })?;
    weights(
        &root.join("transformer/diffusion_pytorch_model.safetensors"),
        |vb| ZImageTransformer2DModel::new(&dit, vb),
    )?;
    weights(
        &root.join("vae/diffusion_pytorch_model.safetensors"),
        |vb| AutoEncoderKL::new(&vae, vb),
    )?;
    Ok(())
}

#[test]
fn shared_compute_matches_candle_on_miniature_checkpoint() -> Result<()> {
    let dir = tempfile::tempdir()?;
    checkpoint(dir.path())?;
    let ckpt = Checkpoint::load(dir.path())?;
    let device = &Device::Cpu;
    let vb = ckpt.text_weights.builder(DType::F32, device)?;
    let ids = Tensor::new(&[[5u32, 1, 2, 6, 5, 4]], device)?;
    let expected = ZImageTextEncoder::new(&ckpt.text, vb.clone())?.forward(&ids)?;
    let cap = text::encode(&ckpt.text, vb, &ids)?;
    let check = |a: &Tensor, b: &Tensor| -> Result<()> {
        let error = (a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        ensure!(error < 1e-4, "maximum error {error}");
        Ok(())
    };
    check(&expected, &cap)?;

    let vb = ckpt.transformer_weights.builder(DType::F32, device)?;
    let shape = (1, 16, 1, 4, 4);
    let x = Tensor::from_vec(Noise::new(42).latent(256), shape, device)?;
    let t = Tensor::new(&[0.5f32], device)?;
    let mask = Tensor::ones((1, 6), DType::U8, device)?;
    let expected = ZImageTransformer2DModel::new(&ckpt.transformer, vb.clone())?
        .forward(&x, &t, &cap, &mask)?;
    let actual = packed::Transformer::new(&ckpt.transformer, vb)?.forward(&x, &t, &cap)?;
    check(&expected, &actual)
}

#[test]
fn miniature_checkpoint_produces_conditioned_rgb_png() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    checkpoint(root)?;
    assert_eq!(tokenize(root, "red", 32)?, [5, 1, 2, 6, 5, 4]);
    let render = |prompt, seed| {
        let opts = Options {
            width: 32,
            height: 16,
            steps: 2,
            seed,
        };
        generate(root, prompt, opts, &Device::Cpu, DType::F32)
    };
    let image = render("red", 42)?;
    let png = root.join("sample.png");
    image.save(&png)?;
    let decoded = image::open(png)?.into_rgb8();
    assert_eq!(decoded.dimensions(), (32, 16));
    assert_eq!(decoded, image);
    for channel in 0..3 {
        let mut values = image.pixels().map(|p| p[channel]).collect::<Vec<_>>();
        values.sort_unstable();
        values.dedup();
        assert!(values.len() > 32, "flat channel {channel}");
    }
    assert_eq!(image, render("red", 42)?);
    assert_ne!(image, render("red", 43)?);
    assert_ne!(image, render("blue", 42)?);
    Ok(())
}
