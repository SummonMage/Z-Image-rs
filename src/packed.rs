//! Candle 0.9.2's Z-Image block has private, concrete Linear fields. Compose
//! its public components with shared projections and attention in both modes.
use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{with_tracing::RmsNorm, z_image::transformer::*};
use mage_inference::candle09::{Linear, attention, linear, linear_no_bias};

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm: Option<QkNorm>,
    heads: usize,
}

impl Attention {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let projection = |name: &str| linear_no_bias(cfg.dim, cfg.dim, vb.pp(name));
        Ok(Self {
            q: projection("to_q")?,
            k: projection("to_k")?,
            v: projection("to_v")?,
            out: projection("to_out.0")?,
            norm: cfg.qk_norm.then(|| QkNorm::new(cfg.head_dim(), cfg.norm_eps, vb.clone())).transpose()?,
            heads: cfg.n_heads,
        })
    }

    fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor)) -> Result<Tensor> {
        let (b, n, d) = x.dims3()?;
        let hd = d / self.heads;
        let project = |op: &Linear| x.apply(op)?.reshape((b, n, self.heads, hd));
        let (q, k) = (project(&self.q)?, project(&self.k)?);
        let (q, k) = match &self.norm {
            Some(norm) => norm.forward(&q, &k)?,
            None => (q, k),
        };
        let rotate = |x: &Tensor| apply_rotary_emb(x, &rope.0, &rope.1)?.transpose(1, 2)?.contiguous();
        let v = project(&self.v)?.transpose(1, 2)?.contiguous()?;
        // Single unpadded prompt: every image and caption token is valid.
        attention(&rotate(&q)?, &rotate(&k)?, &v, (hd as f64).sqrt().recip(), None, false)?
            .transpose(1, 2)?.reshape((b, n, d))?.apply(&self.out)
    }
}

struct Block {
    attention: Attention,
    modulation: Option<Linear>,
    attention_norm1: RmsNorm,
    attention_norm2: RmsNorm,
    ffn_norm1: RmsNorm,
    ffn_norm2: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Block {
    fn new(cfg: &Config, modulation: bool, vb: VarBuilder) -> Result<Self> {
        let (d, h) = (cfg.dim, cfg.hidden_dim());
        let norm = |name: &str| RmsNorm::new(d, cfg.norm_eps, vb.pp(name));
        let ff = vb.pp("feed_forward");
        Ok(Self {
            attention: Attention::new(cfg, vb.pp("attention"))?,
            modulation: modulation.then(|| linear(d.min(ADALN_EMBED_DIM), 4 * d, vb.pp("adaLN_modulation.0"))).transpose()?,
            attention_norm1: norm("attention_norm1")?,
            attention_norm2: norm("attention_norm2")?,
            ffn_norm1: norm("ffn_norm1")?,
            ffn_norm2: norm("ffn_norm2")?,
            gate: linear_no_bias(d, h, ff.pp("w1"))?,
            up: linear_no_bias(d, h, ff.pp("w3"))?,
            down: linear_no_bias(h, d, ff.pp("w2"))?,
        })
    }

    fn ffn(&self, y: &Tensor) -> Result<Tensor> {
        (y.apply(&self.gate)?.silu()? * y.apply(&self.up)?)?.apply(&self.down)
    }

    fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor), t: &Tensor) -> Result<Tensor> {
        let Some(modulation) = &self.modulation else {
            let y = self.attention.forward(&x.apply(&self.attention_norm1)?, rope)?;
            let x = (x + y.apply(&self.attention_norm2)?)?;
            let y = self.ffn(&x.apply(&self.ffn_norm1)?)?;
            return x + y.apply(&self.ffn_norm2)?;
        };
        let m = t.apply(modulation)?.unsqueeze(1)?.chunk(4, 2)?;
        let y = x.apply(&self.attention_norm1)?.broadcast_mul(&(&m[0] + 1.)?)?;
        let y = self.attention.forward(&y, rope)?;
        let x = (x + m[1].tanh()?.broadcast_mul(&y.apply(&self.attention_norm2)?)?)?;
        let y = x.apply(&self.ffn_norm1)?.broadcast_mul(&(&m[2] + 1.)?)?;
        let y = self.ffn(&y)?;
        x + m[3].tanh()?.broadcast_mul(&y.apply(&self.ffn_norm2)?)
    }
}

pub(super) struct Transformer<'a> {
    cfg: &'a Config,
    time: TimestepEmbedder,
    cap_norm: RmsNorm,
    cap: Linear,
    image: Linear,
    noise: Vec<Block>,
    context: Vec<Block>,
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
                .map(|i| Block::new(cfg, modulation, vb.pp(name).pp(i)))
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
                .map(|i| Block::new(cfg, true, vb.pp("layers").pp(i)))
                .collect::<Result<_>>()?,
            rope: RopeEmbedder::new(cfg.rope_theta, cfg.axes_dims.clone(), cfg.axes_lens.clone(), vb.device(), vb.dtype())?,
            output: FinalLayer::new(d, patch, vb.pp("all_final_layer.2-1"))?,
        })
    }

    pub(super) fn forward(&self, x: &Tensor, t: &Tensor, cap: &Tensor) -> Result<Tensor> {
        let device = x.device();
        let (_, _, f, h, w) = x.dims5()?;
        let (p, fp) = (self.cfg.all_patch_size[0], self.cfg.all_f_patch_size[0]);
        let t = self.time.forward(&(t * self.cfg.t_scale)?)?;
        let (patches, size) = patchify(x, p, fp)?;
        let mut image = patches.apply(&self.image)?;
        let n = image.dim(1)?;
        let mut cap = cap.apply(&self.cap_norm)?.apply(&self.cap)?;
        let len = cap.dim(1)?;
        let ids = create_coordinate_grid((f / fp, h / p, w / p), (len + 1, 0, 0), device)?;
        let cap_ids = create_coordinate_grid((len, 1, 1), (1, 0, 0), device)?;
        let rope = self.rope.forward(&ids)?;
        for layer in &self.noise {
            image = layer.forward(&image, &rope, &t)?;
        }
        let rope = self.rope.forward(&cap_ids)?;
        for layer in &self.context {
            cap = layer.forward(&cap, &rope, &t)?;
        }
        let mut y = Tensor::cat(&[image, cap], 1)?;
        let rope = self.rope.forward(&Tensor::cat(&[ids, cap_ids], 0)?)?;
        for layer in &self.layers {
            y = layer.forward(&y, &rope, &t)?;
        }
        let y = self.output.forward(&y.narrow(1, 0, n)?, &t)?;
        unpatchify(&y, size, p, fp, self.cfg.in_channels)
    }
}

#[test]
fn main_ffn_respects_q4_opt_in() -> Result<()> {
    use candle_core::{Device, DType};
    let cfg = Config { dim: 384, n_heads: 4, n_kv_heads: 4, ..Config::z_image_turbo() };
    let block = Block::new(&cfg, true, VarBuilder::zeros(DType::F32, &Device::Cpu))?;
    for op in [&block.gate, &block.up, &block.down] {
        assert_eq!(op.is_packed(), mage_inference::candle09::enabled());
    }
    let x = Tensor::ones((1, 2, cfg.dim), DType::F32, &Device::Cpu)?;
    let y = x.apply(&block.up)?.apply(&block.down)?;
    assert_eq!(y.dims(), x.dims());
    assert_eq!(y.abs()?.sum_all()?.to_scalar::<f32>()?, 0.);
    Ok(())
}
