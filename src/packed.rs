//! Candle 0.9.2's Z-Image block has private, concrete Linear fields. Compose
//! its public components so only the main stack's three FFN matrices pack.
use candle_core::{DType, Result, Tensor};
use candle_nn::{VarBuilder, linear};
use candle_transformers::models::{with_tracing::RmsNorm, z_image::transformer::*};
use mage_inference::candle09::{Linear, linear_no_bias};

struct Block {
    attention: ZImageAttention,
    modulation: candle_nn::Linear,
    attention_norm1: RmsNorm,
    attention_norm2: RmsNorm,
    ffn_norm1: RmsNorm,
    ffn_norm2: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Block {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (d, h) = (cfg.dim, cfg.hidden_dim());
        let norm = |name: &str| RmsNorm::new(d, cfg.norm_eps, vb.pp(name));
        let ff = vb.pp("feed_forward");
        Ok(Self {
            attention: ZImageAttention::new(cfg, vb.pp("attention"))?,
            modulation: linear(d.min(ADALN_EMBED_DIM), 4 * d, vb.pp("adaLN_modulation.0"))?,
            attention_norm1: norm("attention_norm1")?,
            attention_norm2: norm("attention_norm2")?,
            ffn_norm1: norm("ffn_norm1")?,
            ffn_norm2: norm("ffn_norm2")?,
            gate: linear_no_bias(d, h, ff.pp("w1"))?,
            up: linear_no_bias(d, h, ff.pp("w3"))?,
            down: linear_no_bias(h, d, ff.pp("w2"))?,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor, rope: &(Tensor, Tensor), t: &Tensor) -> Result<Tensor> {
        let m = t.apply(&self.modulation)?.unsqueeze(1)?.chunk(4, 2)?;
        let y = x.apply(&self.attention_norm1)?.broadcast_mul(&(&m[0] + 1.)?)?;
        let y = self.attention.forward(&y, Some(mask), &rope.0, &rope.1)?;
        let x = (x + m[1].tanh()?.broadcast_mul(&y.apply(&self.attention_norm2)?)?)?;
        let y = x.apply(&self.ffn_norm1)?.broadcast_mul(&(&m[2] + 1.)?)?;
        let y = (y.apply(&self.gate)?.silu()? * y.apply(&self.up)?)?.apply(&self.down)?;
        x + m[3].tanh()?.broadcast_mul(&y.apply(&self.ffn_norm2)?)
    }
}

pub(super) struct Transformer<'a> {
    cfg: &'a Config,
    time: TimestepEmbedder,
    cap_norm: RmsNorm,
    cap: candle_nn::Linear,
    image: candle_nn::Linear,
    noise: Vec<ZImageTransformerBlock>,
    context: Vec<ZImageTransformerBlock>,
    layers: Vec<Block>,
    rope: RopeEmbedder,
    output: FinalLayer,
}

impl<'a> Transformer<'a> {
    pub(super) fn new(cfg: &'a Config, vb: VarBuilder) -> Result<Self> {
        let d = cfg.dim;
        let patch = cfg.all_patch_size[0].pow(2) * cfg.all_f_patch_size[0] * cfg.in_channels;
        let refiners = |name: &str, modulation| {
            (0..cfg.n_refiner_layers)
                .map(|i| ZImageTransformerBlock::new(cfg, modulation, vb.pp(name).pp(i)))
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            cfg,
            time: TimestepEmbedder::new(d.min(ADALN_EMBED_DIM), 1024, vb.pp("t_embedder"))?,
            cap_norm: RmsNorm::new(cfg.cap_feat_dim, cfg.norm_eps, vb.pp("cap_embedder.0"))?,
            cap: linear(cfg.cap_feat_dim, d, vb.pp("cap_embedder.1"))?,
            image: linear(patch, d, vb.pp("all_x_embedder.2-1"))?,
            noise: refiners("noise_refiner", true)?,
            context: refiners("context_refiner", false)?,
            layers: (0..cfg.n_layers)
                .map(|i| Block::new(cfg, vb.pp("layers").pp(i)))
                .collect::<Result<_>>()?,
            rope: RopeEmbedder::new(cfg.rope_theta, cfg.axes_dims.clone(), cfg.axes_lens.clone(), vb.device(), vb.dtype())?,
            output: FinalLayer::new(d, patch, vb.pp("all_final_layer.2-1"))?,
        })
    }

    pub(super) fn forward(&self, x: &Tensor, t: &Tensor, cap: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let device = x.device();
        let (b, _, f, h, w) = x.dims5()?;
        let (p, fp) = (self.cfg.all_patch_size[0], self.cfg.all_f_patch_size[0]);
        let t = self.time.forward(&(t * self.cfg.t_scale)?)?;
        let (patches, size) = patchify(x, p, fp)?;
        let mut image = patches.apply(&self.image)?;
        let n = image.dim(1)?;
        let mut cap = cap.apply(&self.cap_norm)?.apply(&self.cap)?;
        let len = cap.dim(1)?;
        let ids = create_coordinate_grid((f / fp, h / p, w / p), (len + 1, 0, 0), device)?;
        let cap_ids = create_coordinate_grid((len, 1, 1), (1, 0, 0), device)?;
        let image_mask = Tensor::ones((b, n), DType::U8, device)?;
        let mask = mask.to_dtype(DType::U8)?;
        let (cos, sin) = self.rope.forward(&ids)?;
        for layer in &self.noise {
            image = layer.forward(&image, Some(&image_mask), &cos, &sin, Some(&t))?;
        }
        let (cos, sin) = self.rope.forward(&cap_ids)?;
        for layer in &self.context {
            cap = layer.forward(&cap, Some(&mask), &cos, &sin, None)?;
        }
        let mut y = Tensor::cat(&[image, cap], 1)?;
        let mask = Tensor::cat(&[image_mask, mask], 1)?;
        let rope = self.rope.forward(&Tensor::cat(&[ids, cap_ids], 0)?)?;
        for layer in &self.layers {
            y = layer.forward(&y, &mask, &rope, &t)?;
        }
        let y = self.output.forward(&y.narrow(1, 0, n)?, &t)?;
        unpatchify(&y, size, p, fp, self.cfg.in_channels)
    }
}

#[test]
fn main_ffn_respects_q4_opt_in() -> Result<()> {
    use candle_core::Device;
    let cfg = Config { dim: 384, n_heads: 4, n_kv_heads: 4, ..Config::z_image_turbo() };
    let block = Block::new(&cfg, VarBuilder::zeros(DType::F32, &Device::Cpu))?;
    for op in [&block.gate, &block.up, &block.down] {
        assert_eq!(op.is_packed(), mage_inference::candle09::enabled());
    }
    let x = Tensor::ones((1, 2, cfg.dim), DType::F32, &Device::Cpu)?;
    let y = x.apply(&block.up)?.apply(&block.down)?;
    assert_eq!(y.dims(), x.dims());
    assert_eq!(y.abs()?.sum_all()?.to_scalar::<f32>()?, 0.);
    Ok(())
}
