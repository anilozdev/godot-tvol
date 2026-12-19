extends SceneTree

## GPU verification for the Streaming Texture3D Cache. Requires a real
## RenderingDevice (Vulkan/D3D12/Metal), so run it WITHOUT --headless:
##   godot --path . --script res://tests/gpu_test.gd -- --golden=<dir>
##
## For every test asset and time slice it dispatches the separable compute
## passes, reads the R32Float Texture3D back, and compares it with
##  - the GDScript CPU separable reference, and
##  - optionally, the tvol-core (Rust) golden frame in <dir>.

const DATA_DIR := "res://tests/data"

var _failures := 0
var _checks := 0
var _golden_dir := ""


func _initialize() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--golden="):
			_golden_dir = arg.substr("--golden=".length())
	print("GPU: ", RenderingServer.get_video_adapter_name(), " / ", RenderingServer.get_video_adapter_api_version())
	for file in DirAccess.get_files_at(DATA_DIR):
		if file.ends_with(".tvol"):
			_test_asset(DATA_DIR.path_join(file))
	print("\n%d checks, %d failures" % [_checks, _failures])
	quit(1 if _failures > 0 else 0)


func _check(condition: bool, message: String) -> void:
	_checks += 1
	if not condition:
		_failures += 1
		print("FAIL: ", message)


func _test_asset(path: String) -> void:
	var asset := TvolAsset.load_from_file(path)
	if asset == null:
		_check(false, "%s parses" % path)
		return
	var cache := TvolStreamingCache.new(asset, 0)
	_check(cache.is_valid(), "%s cache is valid" % path)
	if not cache.is_valid():
		return
	for time01 in [0.0, 0.37, 0.8]:
		var t: float = time01
		cache.decompress_and_wait(t)
		var gpu := cache.read_back_frame()
		var cpu := asset.decompress_frame_time01(t, 0)
		_check(gpu.size() == cpu.size(), "%s t=%.2f readback size" % [path, t])
		if gpu.size() != cpu.size():
			continue
		var sum_sq := 0.0
		var max_err := 0.0
		for i in gpu.size():
			var err := absf(gpu[i] - cpu[i])
			sum_sq += err * err
			max_err = maxf(max_err, err)
		var rmse := sqrt(sum_sq / gpu.size())
		var golden_note := ""
		if _golden_dir != "":
			var tag := "%s_t%s.f32" % [path.get_file().get_basename(), _tag(t)]
			var golden_path := _golden_dir.path_join(tag)
			if FileAccess.file_exists(golden_path):
				var golden := FileAccess.get_file_as_bytes(golden_path).to_float32_array()
				var gsum := 0.0
				var gmax := 0.0
				for i in mini(golden.size(), gpu.size()):
					var err := absf(gpu[i] - golden[i])
					gsum += err * err
					gmax = maxf(gmax, err)
				golden_note = "  vs Rust golden RMSE %.8f max %.8f" % [sqrt(gsum / golden.size()), gmax]
				_check(sqrt(gsum / golden.size()) < 1e-5, "%s t=%.2f GPU matches Rust golden" % [path, t])
		print("%s t=%.2f  GPU-vs-CPU RMSE %.8f max %.8f%s" % [path.get_file(), t, rmse, max_err, golden_note])
		_check(rmse < 1e-5, "%s t=%.2f GPU matches CPU separable (RMSE %.8f)" % [path, t, rmse])
		_check(max_err < 1e-4, "%s t=%.2f GPU max error (%.8f)" % [path, t, max_err])
	print("   vram %d B, dense 4D %d B, reduction %.2fx, payload reduction %.2fx" % [
		cache.get_vram_bytes(), cache.get_dense_bytes(),
		cache.get_vram_reduction(), cache.get_payload_reduction(),
	])
	if asset.channels > 1:
		var alt := TvolStreamingCache.new(asset, 1)
		_check(alt.is_valid(), "%s channel 1 cache is valid" % path)
		if alt.is_valid():
			alt.decompress_and_wait(0.37)
			var gpu1 := alt.read_back_frame()
			var cpu1 := asset.decompress_frame_time01(0.37, 1)
			var sum1 := 0.0
			for i in mini(gpu1.size(), cpu1.size()):
				var err := gpu1[i] - cpu1[i]
				sum1 += err * err
			var rmse1 := sqrt(sum1 / maxi(1, gpu1.size()))
			print("   channel 1 GPU-vs-CPU RMSE %.8f" % rmse1)
			_check(rmse1 < 1e-5, "%s channel 1 GPU matches CPU (RMSE %.8f)" % [path, rmse1])
			alt.free_cache()
	cache.free_cache()


func _tag(t: float) -> String:
	var s := ("%.2f" % t).replace(".", "")
	if s.length() > 1 and s.ends_with("0"):
		s = s.substr(0, s.length() - 1)
	return s
