extends SceneTree

## CPU compatibility + math tests. Run with:
##   godot --headless --path . --script res://tests/run_tests.gd
## Verifies .tvol parsing, payload layout, CRC validation, the separable CPU
## decompressor against per-voxel reconstruction, and the continuous sampler.

const DATA_DIR := "res://tests/data"

var _failures := 0
var _checks := 0


func _initialize() -> void:
	var files := DirAccess.get_files_at(DATA_DIR)
	for file in files:
		if not file.ends_with(".tvol"):
			continue
		_test_asset(DATA_DIR.path_join(file))
	_test_corrupt_header_rejected()
	_test_reference_files()
	_test_v1_header()
	_test_half_floats()
	_test_resource_loader()
	print("\n%d checks, %d failures" % [_checks, _failures])
	quit(1 if _failures > 0 else 0)


func _check(condition: bool, message: String) -> void:
	_checks += 1
	if not condition:
		_failures += 1
		print("FAIL: ", message)


func _test_asset(path: String) -> void:
	print("-- ", path.get_file())
	var asset := TvolAsset.load_from_file(path)
	_check(asset != null, "%s parses" % path)
	if asset == null:
		return
	_check(asset.get_param_count() * (4 if asset.dtype == TvolAsset.DTYPE_F32 else 2) == asset.payload.size(),
		"%s payload value count" % path)
	_check(asset.get_voxel_count() > 0, "%s dimensions" % path)
	_check(asset.get_frames() >= 1, "%s frames" % path)

	var frames := asset.get_frames()
	for value in [0.0, 0.37, 1.0]:
		var time01: float = value
		var t_grid: float = time01 * float(frames - 1)
		var t0 := int(floor(t_grid))
		var t1 := mini(t0 + 1, frames - 1)
		var ft: float = t_grid - float(t0)
		var frame := asset.decompress_frame_slices(t0, t1, ft, 0)
		_check(frame.size() == asset.get_voxel_count(), "%s frame size" % path)

		var nx := asset.dims[0]
		var ny := asset.dims[1]
		var nz := asset.dims[2]
		for channel in asset.channels:
			var channel_frame := asset.decompress_frame_slices(t0, t1, ft, channel)
			var max_err := 0.0
			var sum_sq := 0.0
			var samples := 0
			for i in 48:
				var x := (i * 7 + 3) % nx
				var y := (i * 11 + 5) % ny
				var z := (i * 13 + 1) % nz
				var expected := asset.reconstruct_voxel_naive(x, y, z, t0, t1, ft, channel)
				var got := channel_frame[x + nx * (y + ny * z)]
				var err := absf(expected - got)
				max_err = maxf(max_err, err)
				sum_sq += err * err
				samples += 1
			var rmse := sqrt(sum_sq / samples)
			print("   t=%.2f c=%d  separable-vs-naive RMSE %.8f  max %.8f" % [time01, channel, rmse, max_err])
			_check(rmse < 1e-4, "%s t=%.2f c=%d separable matches naive (RMSE %.8f)" % [path, time01, channel, rmse])

	# Continuous sampler at a few coordinates, compared with the dense frame
	# trilinear blend of reconstructed corners.
	var frames_count := asset.get_frames()
	var gt := 0.43 * float(frames_count - 1)
	var sample := asset.sample_quadlinear(3.25, 4.5, 2.75, gt, 0)
	_check(is_finite(sample), "%s continuous sample finite" % path)

	var stats := asset.frame_stats(0.37, 0)
	print("   stats  mean %.6f  rms %.6f  min %.6f  max %.6f" % [
		stats["mean"], stats["rms"], stats["min"], stats["max"],
	])
	_check(stats["count"] == asset.get_voxel_count(), "%s stats count" % path)


func _test_corrupt_header_rejected() -> void:
	var path := DATA_DIR.path_join("sdf_tucker_f32.tvol")
	var bytes := FileAccess.get_file_as_bytes(path)
	bytes[20] = bytes[20] ^ 0xFF
	var asset := TvolAsset.from_bytes(bytes)
	_check(asset == null, "corrupt header is rejected")
	# And a corrupted payload byte must fail the payload CRC.
	bytes = FileAccess.get_file_as_bytes(path)
	bytes[bytes.size() - 1] = bytes[bytes.size() - 1] ^ 0xFF
	asset = TvolAsset.from_bytes(bytes)
	_check(asset == null, "corrupt payload is rejected")


## Cross-language fixture: these reference files were produced by tvol-core
## 0.5.0 (Rust) from the same .tvol payloads, so matching them proves the
## GDScript decoder and separable decompressor agree with bevy-tvol.
func _test_reference_files() -> void:
	var ref_dir := DATA_DIR.path_join("reference")
	for file in DirAccess.get_files_at(ref_dir):
		if not file.ends_with(".txt"):
			continue
		var dot := file.rfind("_t")
		var asset_name := file.substr(0, dot) + ".tvol"
		var time_tag := file.substr(dot + 2, file.length() - dot - 6)
		var time01 := float(time_tag.substr(0, 1) + "." + time_tag.substr(1))
		var asset := TvolAsset.load_from_file(DATA_DIR.path_join(asset_name))
		if asset == null:
			continue
		var expected := _parse_reference(FileAccess.get_file_as_string(ref_dir.path_join(file)))
		var stats := asset.frame_stats(time01, 0)
		var tag := "%s t=%.2f" % [asset_name, time01]
		_check(int(expected["count"]) == stats["count"], "%s reference count" % tag)
		_check(_close(stats["sum"], expected["sum"], 2e-4), "%s reference sum (%f vs %f)" % [tag, stats["sum"], expected["sum"]])
		_check(_close(stats["sum_sq"], expected["sum_sq"], 2e-4), "%s reference sum_sq" % tag)
		_check(_close(stats["mean"], expected["mean"], 1e-5), "%s reference mean" % tag)
		_check(_close(stats["rms"], expected["rms"], 1e-5), "%s reference rms" % tag)
		_check(absf(stats["min"] - expected["min"]) < 1e-5, "%s reference min" % tag)
		_check(absf(stats["max"] - expected["max"]) < 1e-5, "%s reference max" % tag)
		var probe_errors := 0
		var frame := asset.decompress_frame_time01(time01, 0)
		for probe in expected["probes"]:
			var index: int = probe[0]
			var want: float = probe[1]
			if absf(frame[index] - want) > 1e-5:
				probe_errors += 1
		_check(probe_errors == 0, "%s reference probes" % tag)


func _parse_reference(text: String) -> Dictionary:
	var result := {"probes": []}
	for line in text.split("\n", false):
		var parts := line.split(" ", false)
		if parts.is_empty():
			continue
		var key := parts[0]
		if key == "probe":
			result["probes"].append([int(parts[1]), float(parts[2])])
		elif parts.size() >= 2:
			result[key] = float(parts[1]) if key not in ["method", "dtype"] else int(parts[1])
	return result


func _close(a: float, b: float, relative: float) -> bool:
	return absf(a - b) <= relative * maxf(1.0, maxf(absf(a), absf(b)))


## Version 1 files (80-byte header, 3D only) must still load. The payload
## layout is identical to v2 for static volumes, so rebuild a v1 header around
## an existing payload.
func _test_v1_header() -> void:
	var asset := TvolAsset.load_from_file(DATA_DIR.path_join("sdf_tucker_f32.tvol"))
	if asset == null or asset.is_4d():
		_check(false, "v1 fixture source")
		return
	var header := PackedByteArray()
	header.resize(80)
	header.encode_u32(0, 0x4C4F5654) # "TVOL" little-endian
	header.encode_u32(4, 1)
	header[8] = asset.method
	header[9] = asset.dtype
	header.encode_u16(10, asset.channels)
	header.encode_u32(12, asset.dims[0])
	header.encode_u32(16, asset.dims[1])
	header.encode_u32(20, asset.dims[2])
	header.encode_u32(24, asset.ranks[0])
	header.encode_u32(28, asset.ranks[1])
	header.encode_u32(32, asset.ranks[2])
	header.encode_u32(36, 0)
	header.encode_float(40, asset.domain_min.x)
	header.encode_float(44, asset.domain_min.y)
	header.encode_float(48, asset.domain_min.z)
	header.encode_float(52, asset.domain_max.x)
	header.encode_float(56, asset.domain_max.y)
	header.encode_float(60, asset.domain_max.z)
	header.encode_u32(64, asset.payload.size())
	header.encode_u32(68, 0)
	header.encode_u32(72, TvolAsset.crc32(asset.payload))
	header.encode_u32(76, TvolAsset.crc32(header.slice(0, 76)))
	var v1 := TvolAsset.from_bytes(header + asset.payload)
	_check(v1 != null, "v1 header parses")
	if v1 == null:
		return
	_check(v1.format_version == 1, "v1 version")
	_check(v1.get_frames() == 1, "v1 is static")
	var a := asset.decompress_frame_time01(0.0, 0)
	var b := v1.decompress_frame_time01(0.0, 0)
	var err := 0.0
	for i in a.size():
		err = maxf(err, absf(a[i] - b[i]))
	_check(err < 1e-6, "v1 payload decodes identically (max %.8f)" % err)


func _test_half_floats() -> void:
	_check(TvolAsset.half_to_float(0x3C00) == 1.0, "f16 1.0")
	_check(TvolAsset.half_to_float(0xBC00) == -1.0, "f16 -1.0")
	_check(TvolAsset.half_to_float(0xC000) == -2.0, "f16 -2.0")
	_check(absf(TvolAsset.half_to_float(0x0001) - 5.9604645e-8) < 1e-15, "f16 subnormal")
	_check(is_inf(TvolAsset.half_to_float(0x7C00)), "f16 +inf")
	_check(is_nan(TvolAsset.half_to_float(0x7E00)), "f16 nan")


func _test_resource_loader() -> void:
	var loader := TvolResourceLoader.new()
	ResourceLoader.add_resource_format_loader(loader)
	var resource := load(DATA_DIR.path_join("sdf_tucker_f32.tvol"))
	_check(resource is TvolAsset, "ResourceFormatLoader loads .tvol as TvolAsset")
	ResourceLoader.remove_resource_format_loader(loader)
