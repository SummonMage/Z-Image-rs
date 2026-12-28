use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::DType;
use clap::{Parser, ValueEnum};
use image::ImageFormat;
use z_image::{Options, generate};

#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Cpu,
    #[cfg(feature = "vulkan")]
    Vulkan,
    Cuda,
    Metal,
}

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Local root of the Tongyi-MAI/Z-Image-Turbo Diffusers snapshot.
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long)]
    seed: u32,
    /// Destination PNG file.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 1024)]
    width: usize,
    #[arg(long, default_value_t = 1024)]
    height: usize,
    /// Number of transformer evaluations (not counting the terminal zero).
    #[arg(long, default_value_t = 8)]
    steps: usize,
    /// GPU backends require the matching build feature. Set ARCANA_VRAM_GIB for Vulkan.
    #[arg(long, value_enum, default_value = "cpu")]
    device: Backend,
    /// Use float32 instead of bfloat16 on the GPU.
    #[arg(long)]
    f32: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    let device = mage_inference::candle09::device_for(match args.device {
        Backend::Cpu => "cpu",
        #[cfg(feature = "vulkan")]
        Backend::Vulkan => "vulkan",
        Backend::Cuda => "cuda",
        Backend::Metal => "metal",
    })?;
    let dtype = if device.is_cpu() || args.f32 {
        DType::F32
    } else {
        DType::BF16
    };
    let opts = Options {
        width: args.width,
        height: args.height,
        steps: args.steps,
        seed: args.seed,
    };
    let image = generate(&args.weights, &args.prompt, opts, &device, dtype)?;
    image
        .save_with_format(&args.output, ImageFormat::Png)
        .with_context(|| format!("saving {}", args.output.display()))?;
    eprintln!("Saved {}", args.output.display());
    Ok(())
}
