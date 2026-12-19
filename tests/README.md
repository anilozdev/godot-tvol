# Test data

Everything here is generated from **bevy-tvol v0.5.0** (`9eedc76`) so the Godot implementation is checked against the original Rust implementation.

## Assets

The `.tvol` files were written by the `tvol` CLI from bevy-tvol:

```bash
TVOL=/path/to/bevy-tvol/target/release/tvol

# 3D SDF, Tucker and TT, f32 and f16
$TVOL compress --preset sdf --dims 24,20,16 --method tucker --ranks 4,3,3 --dtype f32 --exact --out sdf_tucker_f32.tvol
$TVOL compress --preset sdf --dims 24,20,16 --method tucker --ranks 4,3,3 --dtype f16 --exact --out sdf_tucker_f16.tvol
$TVOL compress --preset sdf --dims 24,20,16 --method tt     --ranks 4,3   --dtype f32 --exact --out sdf_tt_f32.tvol
$TVOL compress --preset sdf --dims 24,20,16 --method tt     --ranks 4,3   --dtype f16 --exact --out sdf_tt_f16.tvol

# 4D animated smoke, Tucker and TT, f32 and f16
$TVOL compress --preset smoke4d --dims 20,18,16 --frames 6 --method tucker --ranks 4,3,3,3 --dtype f32 --exact --out smoke4d_tucker_f32.tvol
$TVOL compress --preset smoke4d --dims 20,18,16 --frames 6 --method tucker --ranks 4,3,3,3 --dtype f16 --exact --out smoke4d_tucker_f16.tvol
$TVOL compress --preset smoke4d --dims 20,18,16 --frames 6 --method tt     --ranks 4,3,2   --dtype f32 --exact --out smoke4d_tt_f32.tvol
$TVOL compress --preset smoke4d --dims 20,18,16 --frames 6 --method tt     --ranks 4,3,2   --dtype f16 --exact --out smoke4d_tt_f16.tvol

# Multi-channel (4 channels), Tucker and TT
$TVOL compress --preset irradiance --dims 14,12,10 --method tucker --ranks 4,3,3 --dtype f16 --exact --out irradiance_tucker_f16.tvol
$TVOL compress --preset irradiance --dims 14,12,10 --method tt     --ranks 4,3   --dtype f32 --exact --out irradiance_tt_f32.tvol

# The actual bevy-tvol demo asset: 64^3 x 16, Tucker [8,8,8,6], f16
cp /path/to/bevy-tvol/crates/bevy_tvol/assets/animated_smoke_4d.tvol smoke64_tucker_f16.tvol
```

## Reference statistics

`reference/<asset>_t<time>.txt` holds the header fields and frame statistics produced by `tvol-core`'s separable `decompress_frame` at normalized times `0.0`, `0.37` and `0.8` (channel 0), plus probe values at fixed voxel indices.

A small Rust helper linked against `tvol-core` generated them:

```rust
use tvol_core::deserialize_tvol;

let asset = deserialize_tvol(&std::fs::read(path)?)?;
let frames = asset.volume.frames();
let t = time01 * (frames - 1) as f32;
let mut all = vec![0.0f32; nx * ny * nz * channels];
asset.volume.decompress_frame(t, &mut all);
// write channel 0 as little-endian f32, then print sum/sum_sq/min/max/probes
```

The Godot CPU test recreates the same statistics and compares them, which proves the GDScript decoder, payload splitting, `f16` conversion and separable contraction agree with the Rust reference.

The optional `--golden=<dir>` argument to `tests/gpu_test.gd` takes full `f32` frames written by the same helper; the GPU readback is then compared directly with Rust as well.
