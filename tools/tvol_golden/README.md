# tvol_golden

Small Rust helper that writes a full `f32` reference frame from **tvol-core**
(the Rust implementation in `bevy-tvol`) for one `.tvol` asset and time.

The Godot accuracy test compares the GPU cache readback against these files, so
the check is independent of the GDScript decoder.

```powershell
cd tools/tvol_golden
cargo build --release --target-dir ..\target
..\target\release\tvol-golden.exe <asset.tvol> <time01> <out.f32> [channel]
```

`Cargo.toml` points at `../../../bevy-tvol/crates/tvol-core` as a read-only path
dependency. Always pass `--target-dir` (as above) so Cargo never writes into the
reference repository.
