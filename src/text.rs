//! Z-Image consumes the penultimate Qwen layer, without final normalization.
use candle_core::{DType, Result, Tensor};
use candle_nn::{VarBuilder, embedding, rms_norm, rotary_emb::rope};
use candle_transformers::{models::z_image::TextEncoderConfig, utils::repeat_kv};
use mage_inference::candle09::{attention, linear_b, linear_no_bias, matmul};

pub(super) fn encode(cfg: &TextEncoderConfig, vb: VarBuilder, ids: &Tensor) -> Result<Tensor> {
    let vb = vb.pp("model");
    let (b, n) = ids.dims2()?;
    let (h, kv, d) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
    let (width, inner) = (cfg.hidden_size, cfg.intermediate_size);
    let mut x = ids.apply(&embedding(cfg.vocab_size, width, vb.pp("embed_tokens"))?)?;
    let inv: Vec<_> = (0..d)
        .step_by(2)
        .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / d as f64) as f32)
        .collect();
    let freq = Tensor::from_vec(inv, (1, d / 2), vb.device())?;
    let positions = Tensor::arange(0u32, n as u32, vb.device())?
        .to_dtype(DType::F32)?
        .unsqueeze(1)?;
    let phase = matmul(&positions, &freq)?;
    let cos = phase.cos()?.to_dtype(vb.dtype())?;
    let sin = phase.sin()?.to_dtype(vb.dtype())?;

    // This is a single prompt pass: release each layer before loading the next.
    for i in 0..cfg.num_hidden_layers - 1 {
        let layer = vb.pp("layers").pp(i);
        let attn = layer.pp("self_attn");
        let norm = |name| rms_norm(width, cfg.rms_norm_eps, layer.pp(name));
        let y = x.apply(&norm("input_layernorm")?)?;
        let project = |name, heads| {
            let op = linear_b(width, heads * d, cfg.attention_bias, attn.pp(name))?;
            y.apply(&op)?.reshape((b, n, heads, d))?.transpose(1, 2)?.contiguous()
        };
        let rotate = |t: Tensor, name| {
            let t = t.apply(&rms_norm(d, cfg.rms_norm_eps, attn.pp(name))?)?;
            rope(&t, &cos, &sin)
        };
        let q = rotate(project("q_proj", h)?, "q_norm")?;
        let k = rotate(project("k_proj", kv)?, "k_norm")?;
        let k = repeat_kv(k, h / kv)?.contiguous()?;
        let v = repeat_kv(project("v_proj", kv)?, h / kv)?.contiguous()?;
        let y = attention(&q, &k, &v, (d as f64).sqrt().recip(), None, true)?
            .transpose(1, 2)?
            .reshape((b, n, h * d))?;
        let out = linear_b(h * d, width, cfg.attention_bias, attn.pp("o_proj"))?;
        x = (x + y.apply(&out)?)?;

        let mlp = layer.pp("mlp");
        let y = x.apply(&norm("post_attention_layernorm")?)?;
        let up = |name| y.apply(&linear_no_bias(width, inner, mlp.pp(name))?);
        let y = (up("gate_proj")?.apply(&cfg.hidden_act)? * up("up_proj")?)?;
        x = (x + y.apply(&linear_no_bias(inner, width, mlp.pp("down_proj"))?)?)?;
    }
    Ok(x)
}
