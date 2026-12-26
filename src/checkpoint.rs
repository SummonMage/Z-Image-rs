use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use candle_transformers::models::z_image::{Config, TextEncoderConfig, VaeConfig};
use serde::{Deserialize, de::DeserializeOwned};

fn json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    serde_json::from_reader(file).with_context(|| format!("parsing {}", path.display()))
}

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

pub(crate) struct Weights(Vec<PathBuf>);

impl Weights {
    fn open(dir: &Path, stem: &str) -> Result<Self> {
        let index = dir.join(format!("{stem}.safetensors.index.json"));
        let paths = if index.try_exists()? {
            let Index { weight_map } = json(&index)?;
            ensure!(!weight_map.is_empty(), "empty index: {}", index.display());
            let names = weight_map.into_values().collect::<BTreeSet<_>>();
            let mut files = Vec::with_capacity(names.len());
            for name in names {
                let mut parts = Path::new(&name).components();
                ensure!(
                    matches!(parts.next(), Some(Component::Normal(_)))
                        && parts.next().is_none()
                        && name.ends_with(".safetensors"),
                    "invalid shard name: {name}"
                );
                files.push(dir.join(name));
            }
            files
        } else {
            vec![dir.join(format!("{stem}.safetensors"))]
        };
        for path in &paths {
            ensure!(path.is_file(), "missing checkpoint: {}", path.display());
        }
        Ok(Self(paths))
    }

    pub(crate) fn builder(&self, dtype: DType, dev: &Device) -> Result<VarBuilder<'static>> {
        // SAFETY: The CLI requires an immutable checkpoint throughout inference;
        // the builder owns the mappings and all stages are synchronous.
        unsafe { VarBuilder::from_mmaped_safetensors(&self.0, dtype, dev) }
            .with_context(|| format!("loading {:?}", self.0))
    }
}

#[derive(Deserialize)]
struct Scheduler {
    #[serde(rename = "_class_name")]
    class: String,
    shift: f64,
    use_dynamic_shifting: bool,
}

pub(crate) struct Checkpoint {
    pub text: TextEncoderConfig,
    pub text_weights: Weights,
    pub transformer: Config,
    pub transformer_weights: Weights,
    pub vae: VaeConfig,
    pub vae_weights: Weights,
    pub shift: f64,
}

impl Checkpoint {
    pub fn load(root: &Path) -> Result<Self> {
        let text_dir = root.join("text_encoder");
        let dit_dir = root.join("transformer");
        let vae_dir = root.join("vae");
        let mut text: TextEncoderConfig = json(&text_dir.join("config.json"))?;
        let transformer: Config = json(&dit_dir.join("config.json"))?;
        let vae: VaeConfig = json(&vae_dir.join("config.json"))?;
        let scheduler: Scheduler = json(&root.join("scheduler/scheduler_config.json"))?;
        ensure!(
            scheduler.class == "FlowMatchEulerDiscreteScheduler"
                && !scheduler.use_dynamic_shifting
                && scheduler.shift > 0.0,
            "expected a static-shift FlowMatchEulerDiscreteScheduler"
        );
        // Qwen only needs a RoPE table covering the actual conditioning window.
        text.max_position_embeddings = text.max_position_embeddings.min(512);
        ensure!(
            text.num_hidden_layers >= 2
                && text.num_key_value_heads > 0
                && text.num_attention_heads > 0
                && text.num_attention_heads.is_multiple_of(text.num_key_value_heads)
                && text.head_dim > 0
                && text.head_dim.is_multiple_of(2)
                && text.hidden_size == transformer.cap_feat_dim
                && text.max_position_embeddings > 0,
            "unsupported Qwen3 encoder or mismatched caption dimensions"
        );
        ensure!(
            transformer.all_patch_size == [2]
                && transformer.all_f_patch_size == [1]
                && transformer.in_channels == 16
                && transformer.n_heads > 0
                && transformer.n_heads == transformer.n_kv_heads
                && transformer.dim.is_multiple_of(transformer.n_heads)
                && transformer.axes_lens.len() == 3
                && transformer.axes_dims.len() == 3
                && transformer.axes_dims.iter().all(|v| *v > 0 && v.is_multiple_of(2))
                && transformer.axes_dims.iter().sum::<usize>() == transformer.head_dim(),
            "expected Z-Image 2x2 patches and three compatible rotary axes"
        );
        ensure!(
            vae.latent_channels == transformer.in_channels
                && vae.out_channels == 3
                && vae.block_out_channels.len() == 4
                && vae.norm_num_groups > 0
                && vae.block_out_channels.iter().all(|c| *c > 0 && c.is_multiple_of(vae.norm_num_groups))
                && vae.scaling_factor > 0.0,
            "expected an 8x RGB Z-Image VAE"
        );
        Ok(Self {
            text,
            text_weights: Weights::open(&text_dir, "model")?,
            transformer,
            transformer_weights: Weights::open(&dit_dir, "diffusion_pytorch_model")?,
            vae,
            vae_weights: Weights::open(&vae_dir, "diffusion_pytorch_model")?,
            shift: scheduler.shift,
        })
    }
}
