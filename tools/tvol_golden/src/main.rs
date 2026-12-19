//! Write a full f32 reference frame from tvol-core for one .tvol asset.
//!
//! Usage: tvol-golden <asset.tvol> <time01> <out.f32> [channel]
//!
//! The output is little-endian f32, x-fastest then y, z, for the selected
//! channel. It is the exact CPU separable frame the GPU cache must match.

use std::env;
use std::fs;
use std::path::Path;

use tvol_core::deserialize_tvol;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        return Err("usage: tvol-golden <asset.tvol> <time01> <out.f32> [channel]".into());
    }
    let input = Path::new(&args[1]);
    let time01: f32 = args[2].parse()?;
    let output = Path::new(&args[3]);
    let channel: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0);

    let bytes = fs::read(input)?;
    let asset = deserialize_tvol(&bytes)?;
    let [nx, ny, nz] = asset.volume.dims();
    let channels = asset.volume.channels();
    if channel >= channels {
        return Err(format!("channel {channel} out of range (asset has {channels})").into());
    }

    let frames = asset.volume.frames();
    let t = time01.clamp(0.0, 1.0) * (frames.saturating_sub(1)) as f32;
    let mut all = vec![0.0f32; nx * ny * nz * channels];
    asset.volume.decompress_frame(t, &mut all);

    let mut out = Vec::with_capacity(nx * ny * nz * 4);
    for index in 0..nx * ny * nz {
        out.extend_from_slice(&all[index * channels + channel].to_le_bytes());
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(output, out)?;
    println!(
        "{} t={:.3} frame {} + {:.3}: {}x{}x{} channel {} -> {}",
        input.display(),
        time01,
        t.floor() as usize,
        t.fract(),
        nx,
        ny,
        nz,
        channel,
        output.display()
    );
    Ok(())
}
