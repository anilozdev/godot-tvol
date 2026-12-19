extends SceneTree

## Independent GPU accuracy test for the 8 Tucker/TT x 3D/4D x f32/f16
## variants. The golden frames are full f32 frames written by tvol-core
## (Rust) through tools/tvol_golden, not by this GDScript implementation.
##
##   godot --path . --script res://tests/test_decompress_accuracy.gd
##
## Requires a real RenderingDevice (do not pass --headless).

const DATA_DIR := "res://tests/data"
const GOLDEN_DIR := "res://tests/data/golden"
const TIMES := [0.0, 0.37, 0.8]
const RMSE_LIMIT := 1e-5
const MAX_ABS_LIMIT := 1e-4

const VARIANTS := [
	{"name": "Tucker 3D f32", "file": "sdf_tucker_f32.tvol"},
	{"name": "Tucker 3D f16", "file": "sdf_tucker_f16.tvol"},
	{"name": "TT 3D f32", "file": "sdf_tt_f32.tvol"},
	{"name": "TT 3D f16", "file": "sdf_tt_f16.tvol"},
	{"name": "Tucker 4D f32", "file": "smoke4d_tucker_f32.tvol"},
	{"name": "Tucker 4D f16", "file": "smoke4d_tucker_f16.tvol"},
	{"name": "TT 4D f32", "file": "smoke4d_tt_f32.tvol"},
	{"name": "TT 4D f16", "file": "smoke4d_tt_f16.tvol"},
]

var _failures := 0
var _checks := 0


func _initialize() -> void:
	print("GPU: ", RenderingServer.get_video_adapter_name(), " / ", RenderingServer.get_video_adapter_api_version())
	print("Golden frames: tvol-core (Rust), %s" % ProjectSettings.globalize_path(GOLDEN_DIR))
	print("")
	print("%-16s %-28s %-14s %12s %12s %s" % ["Variant", "File", "Dims", "RMSE", "Max abs", "Result"])
	for variant in VARIANTS:
		_test_variant(variant)
	print("")
	_probe_r16f_storage()
	print("\n%d checks, %d failures" % [_checks, _failures])
	quit(1 if _failures > 0 else 0)


func _check(condition: bool, message: String) -> void:
	_checks += 1
	if not condition:
		_failures += 1
		print("FAIL: ", message)


func _test_variant(variant: Dictionary) -> void:
	var file: String = variant["file"]
	var path := DATA_DIR.path_join(file)
	var asset := TvolAsset.load_from_file(path)
	if asset == null:
		_check(false, "%s parses" % file)
		print("%-16s %-28s %-14s %12s %12s %s" % [variant["name"], file, "-", "-", "-", "FAIL (parse)"])
		return
	var cache := TvolStreamingCache.new(asset, 0)
	if not cache.is_valid():
		_check(false, "%s cache is valid" % file)
		print("%-16s %-28s %-14s %12s %12s %s" % [variant["name"], file, _dims(asset), "-", "-", "FAIL (cache)"])
		return

	var base := file.get_basename()
	var sum_sq := 0.0
	var max_err := 0.0
	var values := 0
	var frames_ok := 0
	for time01 in TIMES:
		var t: float = time01
		var tag := _tag(t)
		var golden_path := GOLDEN_DIR.path_join("%s_t%s.f32" % [base, tag])
		if not FileAccess.file_exists(golden_path):
			_check(false, "%s t=%.2f golden exists" % [file, t])
			continue
		cache.decompress_and_wait(t)
		var gpu := cache.read_back_frame()
		var golden := FileAccess.get_file_as_bytes(golden_path).to_float32_array()
		if gpu.size() != golden.size() or gpu.is_empty():
			_check(false, "%s t=%.2f readback size %d == golden %d" % [file, t, gpu.size(), golden.size()])
			continue
		var frame_sum := 0.0
		var frame_max := 0.0
		for i in gpu.size():
			var err := absf(gpu[i] - golden[i])
			frame_sum += err * err
			frame_max = maxf(frame_max, err)
		var frame_rmse := sqrt(frame_sum / gpu.size())
		print("   %-14s t=%.2f  RMSE %s  max %s" % [variant["name"], t, _fmt(frame_rmse), _fmt(frame_max)])
		_check(frame_rmse < RMSE_LIMIT, "%s t=%.2f GPU vs Rust golden RMSE %s" % [file, t, _fmt(frame_rmse)])
		_check(frame_max < MAX_ABS_LIMIT, "%s t=%.2f GPU vs Rust golden max %s" % [file, t, _fmt(frame_max)])
		sum_sq += frame_sum
		max_err = maxf(max_err, frame_max)
		values += gpu.size()
		frames_ok += 1

	var rmse := sqrt(sum_sq / maxi(1, values))
	var result := "PASS" if frames_ok == TIMES.size() and rmse < RMSE_LIMIT else "FAIL"
	print("%-16s %-28s %-14s %12.10f %12.10f %s" % [variant["name"], file, _dims(asset), rmse, max_err, result])
	_check(result == "PASS", "%s all times match Rust golden" % file)
	cache.free_cache()


func _dims(asset: TvolAsset) -> String:
	var d := "%dx%dx%d" % [asset.dims[0], asset.dims[1], asset.dims[2]]
	if asset.get_frames() > 1:
		d += " x%d" % asset.get_frames()
	return d


func _tag(t: float) -> String:
	return "%03d" % int(round(t * 100.0))


func _fmt(value: float) -> String:
	# GDScript's % formatter has no %e; str() keeps the significant digits.
	return str(value)


## Probe whether R16F is accepted as a storage image on this device. This is
## informational: the cache deliberately uses R32F for hardware filtering.
func _probe_r16f_storage() -> void:
	var rd := RenderingServer.get_rendering_device()
	if rd == null:
		print("R16F storage image: NO (no RenderingDevice)")
		return
	var format := RDTextureFormat.new()
	format.width = 1
	format.height = 1
	format.depth = 1
	format.mipmaps = 1
	format.format = RenderingDevice.DATA_FORMAT_R16_SFLOAT
	format.texture_type = RenderingDevice.TEXTURE_TYPE_3D
	format.usage_bits = (
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	)
	var texture := rd.texture_create(format, RDTextureView.new())
	if not texture.is_valid():
		print("R16F storage image: NO (texture_create failed)")
		return

	var source := RDShaderSource.new()
	source.language = RenderingDevice.SHADER_LANGUAGE_GLSL
	source.source_compute = """#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, r16f) uniform image3D out_img;
void main() {
	imageStore(out_img, ivec3(0), vec4(0.5, 0.0, 0.0, 0.0));
}
"""
	var spirv := rd.shader_compile_spirv_from_source(source)
	if spirv.compile_error_compute != "":
		print("R16F storage image: NO (GLSL compile: %s)" % spirv.compile_error_compute.strip_edges())
		rd.free_rid(texture)
		return
	var shader := rd.shader_create_from_spirv(spirv)
	if not shader.is_valid():
		print("R16F storage image: NO (shader_create failed)")
		rd.free_rid(texture)
		return
	var pipeline := rd.compute_pipeline_create(shader)
	if not pipeline.is_valid():
		print("R16F storage image: NO (compute_pipeline_create failed)")
		rd.free_rid(shader)
		rd.free_rid(texture)
		return
	var uniform := RDUniform.new()
	uniform.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	uniform.binding = 0
	uniform.add_id(texture)
	var uniform_set := rd.uniform_set_create([uniform], shader, 0)
	if not uniform_set.is_valid():
		print("R16F storage image: NO (uniform_set_create failed)")
		rd.free_rid(pipeline)
		rd.free_rid(shader)
		rd.free_rid(texture)
		return
	var compute_list := rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(compute_list, pipeline)
	rd.compute_list_bind_uniform_set(compute_list, uniform_set, 0)
	rd.compute_list_dispatch(compute_list, 1, 1, 1)
	rd.compute_list_end()
	var bytes := rd.texture_get_data(texture, 0)
	var value := TvolAsset.half_to_float(bytes.decode_u16(0)) if bytes.size() >= 2 else NAN
	var supported := absf(value - 0.5) < 0.01
	print("R16F storage image: %s (read back %.4f)" % ["YES" if supported else "NO", value])
	rd.free_rid(uniform_set)
	rd.free_rid(pipeline)
	rd.free_rid(shader)
	rd.free_rid(texture)
