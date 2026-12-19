extends Control

## Dense vs Streaming Cache demo. The left panel is a dense R32Float Texture3D
## rebuilt on the CPU; the right panel is the GPU Streaming Texture3D cache
## (separable Vulkan compute passes). Both are raymarched with hardware
## trilinear filtering by the same shader.
##
## Run normally for an animated demo, or capture screenshots with:
##   godot --path . -- --capture

const ASSET_PATH := "res://demo/assets/smoke4d_tucker_f16_64.tvol"
const SHADER_PATH := "res://demo/volume.gdshader"
const CAPTURE_DIR := "res://screenshots"

var _asset: TvolAsset
var _cache: TvolStreamingCache
var _dense_texture: ImageTexture3D
var _dense_material: ShaderMaterial
var _cache_material: ShaderMaterial
var _dense_rect: ColorRect
var _cache_rect: ColorRect
var _stats_label: Label
var _time_label: Label

var _time01 := 0.3
var _capture := false
var _anim_accum := 0.0
var _last_gpu_frame := PackedFloat32Array()
var _last_cpu_frame := PackedFloat32Array()
var _last_rmse := 0.0
var _last_max := 0.0
var _cpu_usec := 0
var _gpu_usec := 0


func _ready() -> void:
	_capture = OS.get_cmdline_user_args().has("--capture")
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--time="):
			_time01 = clampf(float(arg.substr(7)), 0.0, 1.0)

	_asset = TvolAsset.load_from_file(ASSET_PATH)
	if _asset == null:
		push_error("TVOL demo: could not load %s" % ASSET_PATH)
		return
	_cache = TvolStreamingCache.new(_asset, 0)
	if not _cache.is_valid():
		push_error("TVOL demo: streaming cache is unavailable")
		return
	_build_ui()
	_dense_texture = _asset.create_dense_frame_texture(_time01, 0)
	_set_time(_time01)
	if _capture:
		await _capture_sequence()


func _process(delta: float) -> void:
	if _capture or _asset == null:
		return
	_update_aspects()
	_anim_accum += delta
	if _anim_accum < 0.1:
		return
	_anim_accum = 0.0
	_time01 = fmod(_time01 + 0.012, 1.0)
	_set_time(_time01)


func _build_ui() -> void:
	var background := ColorRect.new()
	background.color = Color(0.035, 0.042, 0.06, 1.0)
	background.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(background)

	var margin := MarginContainer.new()
	margin.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	margin.add_theme_constant_override("margin_left", 14)
	margin.add_theme_constant_override("margin_right", 14)
	margin.add_theme_constant_override("margin_top", 10)
	margin.add_theme_constant_override("margin_bottom", 10)
	add_child(margin)

	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 8)
	margin.add_child(column)

	var title := Label.new()
	title.text = "godot-tvol  ·  Dense Texture3D  vs  GPU Streaming Texture3D Cache"
	title.add_theme_font_size_override("font_size", 21)
	title.add_theme_color_override("font_color", Color(0.92, 0.95, 1.0))
	column.add_child(title)

	_time_label = Label.new()
	_time_label.add_theme_font_size_override("font_size", 14)
	_time_label.add_theme_color_override("font_color", Color(0.62, 0.70, 0.82))
	column.add_child(_time_label)

	var row := HBoxContainer.new()
	row.size_flags_vertical = Control.SIZE_EXPAND_FILL
	row.add_theme_constant_override("separation", 10)
	column.add_child(row)

	_dense_rect = ColorRect.new()
	_dense_material = _make_material()
	_dense_rect.material = _dense_material
	var dense_panel := _make_panel("DENSE  ·  CPU separable decompress + Texture3D upload", _dense_rect)
	dense_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(dense_panel)

	_cache_rect = ColorRect.new()
	_cache_material = _make_material()
	_cache_rect.material = _cache_material
	var cache_panel := _make_panel("STREAMING CACHE  ·  GPU compute -> Texture3DRD", _cache_rect)
	cache_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(cache_panel)

	_stats_label = Label.new()
	_stats_label.add_theme_font_size_override("font_size", 14)
	_stats_label.add_theme_color_override("font_color", Color(0.75, 0.82, 0.92))
	_stats_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	column.add_child(_stats_label)


func _make_material() -> ShaderMaterial:
	var material := ShaderMaterial.new()
	material.shader = load(SHADER_PATH)
	return material


func _make_panel(caption: String, viewport: ColorRect) -> VBoxContainer:
	var panel := VBoxContainer.new()
	panel.add_theme_constant_override("separation", 5)
	var label := Label.new()
	label.text = caption
	label.add_theme_font_size_override("font_size", 14)
	label.add_theme_color_override("font_color", Color(0.68, 0.78, 0.92))
	panel.add_child(label)
	viewport.size_flags_vertical = Control.SIZE_EXPAND_FILL
	viewport.custom_minimum_size = Vector2(0, 500)
	panel.add_child(viewport)
	return panel


func _set_time(time01: float) -> void:
	_time01 = time01
	var t0 := Time.get_ticks_usec()
	if _dense_texture == null:
		_dense_texture = _asset.create_dense_frame_texture(_time01, 0)
	else:
		_asset.update_dense_frame_texture(_dense_texture, _time01, 0)
	_cpu_usec = Time.get_ticks_usec() - t0

	_gpu_usec = _cache.decompress_and_wait(_time01)
	_last_gpu_frame = _cache.read_back_frame()
	_last_cpu_frame = _asset.decompress_frame_time01(_time01, 0)
	var sum_sq := 0.0
	var max_err := 0.0
	for i in mini(_last_gpu_frame.size(), _last_cpu_frame.size()):
		var err := absf(_last_gpu_frame[i] - _last_cpu_frame[i])
		sum_sq += err * err
		max_err = maxf(max_err, err)
	_last_rmse = sqrt(sum_sq / maxi(1, _last_gpu_frame.size()))
	_last_max = max_err

	_dense_material.set_shader_parameter("volume", _dense_texture)
	_cache_material.set_shader_parameter("volume", _cache.get_texture())
	_update_aspects()
	_update_labels()


func _update_aspects() -> void:
	for rect in [_dense_rect, _cache_rect]:
		if rect != null and rect.material is ShaderMaterial:
			var aspect: float = rect.size.x / maxf(rect.size.y, 1.0)
			(rect.material as ShaderMaterial).set_shader_parameter("aspect", aspect)


func _update_labels() -> void:
	var frames := _asset.get_frames()
	var slice := _time01 * float(frames - 1)
	var t0 := int(floor(slice))
	var ft := slice - float(t0)
	_time_label.text = "time %.3f   ·   frame %d + %.2f   ·   %s   ·   domain %s .. %s" % [
		_time01, t0, ft, _asset.describe(), str(_asset.domain_min), str(_asset.domain_max),
	]
	_stats_label.text = (
		"CPU dense frame: %0.3f ms     GPU cache (dispatch+sync): %0.3f ms     GPU/CPU speedup: %0.1fx\n"
		+ "Diff GPU vs CPU: RMSE %.8f   max %.8f\n"
		+ "Streaming cache VRAM: %s   (one frame + stages)     Dense 4D f32: %s     .tvol payload: %s     cache VRAM reduction: %0.1fx"
	) % [
		_cpu_usec / 1000.0, _gpu_usec / 1000.0, float(_cpu_usec) / maxf(1.0, float(_gpu_usec)),
		_last_rmse, _last_max,
		_human_bytes(_cache.get_vram_bytes()), _human_bytes(_cache.get_dense_bytes()),
		_human_bytes(_asset.payload.size()), _cache.get_vram_reduction(),
	]


func _human_bytes(bytes: int) -> String:
	if bytes >= 1024 * 1024:
		return "%.2f MB" % (bytes / (1024.0 * 1024.0))
	if bytes >= 1024:
		return "%.1f KB" % (bytes / 1024.0)
	return "%d B" % bytes


func _capture_sequence() -> void:
	var absolute := ProjectSettings.globalize_path(CAPTURE_DIR)
	DirAccess.make_dir_recursive_absolute(absolute)
	for value in [0.0, 0.3, 0.55, 0.8]:
		var time01: float = value
		_set_time(time01)
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		_update_aspects()
		await RenderingServer.frame_post_draw
		var tag := "%03d" % int(round(time01 * 100.0))
		var image := get_viewport().get_texture().get_image()
		image.save_png(absolute.path_join("dense_vs_streaming_t%s.png" % tag))
		_save_diff_image(absolute.path_join("cache_minus_cpu_diff_t%s.png" % tag))
		print("captured t=%.2f  RMSE %.8f  max %.8f" % [time01, _last_rmse, _last_max])
	if _cache != null:
		_cache.free_cache()
	get_tree().quit(0)


func _exit_tree() -> void:
	if _cache != null:
		_cache.free_cache()


func _save_diff_image(path: String) -> void:
	var nx := _asset.dims[0]
	var ny := _asset.dims[1]
	var nz := _asset.dims[2]
	var z := nz / 2
	var image := Image.create(nx, ny, false, Image.FORMAT_RGB8)
	for y in ny:
		for x in nx:
			var index := x + nx * (y + ny * z)
			var err := absf(_last_gpu_frame[index] - _last_cpu_frame[index]) if index < _last_gpu_frame.size() else 0.0
			var heat := clampf(err * 1.0e7, 0.0, 1.0)
			image.set_pixel(x, y, Color(heat, heat * heat, 1.0 - heat))
	image.resize(nx * 8, ny * 8, Image.INTERPOLATE_NEAREST)
	image.save_png(path)
