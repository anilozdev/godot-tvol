extends Node3D

## Live 3D volumetric demo for godot-tvol.
##
##   - 4D animated smoke raymarched inside a box volume.
##   - T toggles between the full dense 4D baseline and TvolStreamingCache.
##   - Mouse drag orbits, wheel zooms.
##
## Automated 1080p capture + benchmark:
##   godot --path . -- --capture-dir=C:\path\to\captures
## or set TVOL_CAPTURE_DIR. Optional: --time=0.30

const ASSET_PATH := "res://demo/assets/smoke4d_tucker_f16_64x32.tvol"
const SHADER_PATH := "res://demo/volume.gdshader"
const DEFAULT_CAPTURE_DIR := "res://captures"

const WARMUP_FRAMES := 24
const MEASURE_FRAMES := 120
const DECOMPRESS_SAMPLES := 15
const HUD_EXCLUDE_HEIGHT := 190

enum ViewMode { DENSE, STREAMING }

var _asset: TvolAsset
var _cache: TvolStreamingCache
var _dense_texture: ImageTexture3D
var _volume_material: ShaderMaterial
var _camera: Camera3D

var _mode := ViewMode.STREAMING
var _time01 := 0.30
var _last_cache_time := -1.0
var _time_accum := 0.0
var _yaw := 0.62
var _pitch := -0.12
var _distance := 4.4
var _target := Vector3(0.0, 0.05, 0.0)
var _dragging := false

var _capture_dir := ""
var _capture := false
var _hud_mode: Label
var _hud_stats: Label
var _hud_help: Label
var _hud_time: Label
var _hud_fps := 0.0


func _ready() -> void:
	_capture_dir = _find_capture_dir()
	_capture = not _capture_dir.is_empty()
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--time="):
			_time01 = clampf(float(arg.substr("--time=".length())), 0.0, 1.0)
	if _capture:
		_time01 = clampf(_time01, 0.0, 1.0)
		DisplayServer.window_set_size(Vector2i(1920, 1080))
		get_window().size = Vector2i(1920, 1080)
		DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
		Engine.max_fps = 0
		_yaw = 0.62
		_pitch = -0.12
		_distance = 4.4

	_asset = TvolAsset.load_from_file(ASSET_PATH)
	if _asset == null:
		push_error("TVOL demo: could not load %s" % ASSET_PATH)
		if _capture:
			get_tree().quit(1)
		return
	_cache = TvolStreamingCache.new(_asset, 0)
	if not _cache.is_valid():
		push_error("TVOL demo: streaming cache is unavailable")
		if _capture:
			get_tree().quit(1)
		return

	_build_scene()
	_dense_texture = _build_dense_4d_texture()
	if _dense_texture == null:
		push_error("TVOL demo: dense 4D baseline could not be created")
		if _capture:
			get_tree().quit(1)
		return
	_apply_mode(ViewMode.STREAMING)
	_set_time(_time01, true)
	if _capture:
		_run_capture.call_deferred()


func _process(delta: float) -> void:
	if _capture or _asset == null:
		return
	_hud_fps = lerpf(_hud_fps, 1.0 / maxf(delta, 1e-5), 0.08)
	_time_accum += delta
	if _time_accum >= 1.0 / 30.0:
		_time_accum = 0.0
		_time01 = fmod(_time01 + delta * 0.035, 1.0)
		_set_time(_time01)
	_update_hud()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey:
		var key := event as InputEventKey
		if key.pressed and not key.echo and key.keycode == KEY_T:
			_apply_mode(ViewMode.STREAMING if _mode == ViewMode.DENSE else ViewMode.DENSE)
	elif event is InputEventMouseButton:
		var button := event as InputEventMouseButton
		if button.button_index in [MOUSE_BUTTON_LEFT, MOUSE_BUTTON_MIDDLE, MOUSE_BUTTON_RIGHT]:
			_dragging = button.pressed
		elif button.pressed and button.button_index == MOUSE_BUTTON_WHEEL_UP:
			_distance = maxf(2.0, _distance * 0.92)
			_update_camera()
		elif button.pressed and button.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_distance = minf(9.0, _distance * 1.08)
			_update_camera()
	elif event is InputEventMouseMotion and _dragging:
		var motion := event as InputEventMouseMotion
		_yaw -= motion.relative.x * 0.006
		_pitch = clampf(_pitch - motion.relative.y * 0.006, -1.2, 0.6)
		_update_camera()


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

func _build_scene() -> void:
	var world := WorldEnvironment.new()
	var environment := Environment.new()
	environment.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var sky_material := ProceduralSkyMaterial.new()
	sky_material.sky_top_color = Color(0.035, 0.055, 0.11)
	sky_material.sky_horizon_color = Color(0.18, 0.22, 0.31)
	sky_material.ground_horizon_color = Color(0.10, 0.11, 0.15)
	sky_material.ground_bottom_color = Color(0.015, 0.018, 0.026)
	sky_material.sun_angle_max = 18.0
	sky.sky_material = sky_material
	environment.sky = sky
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	environment.ambient_light_energy = 0.55
	environment.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	environment.glow_enabled = true
	environment.glow_intensity = 0.28
	environment.glow_bloom = 0.06
	world.environment = environment
	add_child(world)

	var key_light := DirectionalLight3D.new()
	key_light.rotation_degrees = Vector3(-52.0, -38.0, 0.0)
	key_light.light_color = Color(1.0, 0.88, 0.72)
	key_light.light_energy = 1.25
	key_light.shadow_enabled = true
	add_child(key_light)

	var rim_light := DirectionalLight3D.new()
	rim_light.rotation_degrees = Vector3(-18.0, 145.0, 0.0)
	rim_light.light_color = Color(0.35, 0.55, 1.0)
	rim_light.light_energy = 0.55
	add_child(rim_light)

	var ground := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(26.0, 26.0)
	ground.mesh = plane
	var ground_material := StandardMaterial3D.new()
	ground_material.albedo_color = Color(0.045, 0.052, 0.068)
	ground_material.roughness = 0.82
	ground_material.metallic = 0.08
	ground.material_override = ground_material
	ground.position.y = -1.02
	add_child(ground)

	# A few dark plinths give the eye a sense of scale around the volume.
	for i in 9:
		var plinth := MeshInstance3D.new()
		var box := BoxMesh.new()
		box.size = Vector3(0.13, 0.42 + 0.20 * (i % 3), 0.13)
		plinth.mesh = box
		var material := StandardMaterial3D.new()
		material.albedo_color = Color(0.07, 0.08, 0.11)
		material.roughness = 0.55
		material.metallic = 0.35
		plinth.material_override = material
		var angle := TAU * float(i) / 9.0
		plinth.position = Vector3(cos(angle) * 5.2, -0.78, sin(angle) * 5.2)
		add_child(plinth)

	var volume := MeshInstance3D.new()
	var box_mesh := BoxMesh.new()
	box_mesh.size = Vector3(2.0, 2.0, 2.0)
	volume.mesh = box_mesh
	volume.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_volume_material = ShaderMaterial.new()
	_volume_material.shader = load(SHADER_PATH)
	_volume_material.set_shader_parameter("nz", _asset.dims[2])
	_volume_material.set_shader_parameter("frames", _asset.get_frames())
	volume.material_override = _volume_material
	add_child(volume)

	_camera = Camera3D.new()
	_camera.fov = 48.0
	_camera.near = 0.05
	_camera.far = 100.0
	add_child(_camera)
	_update_camera()

	_build_hud()


func _build_hud() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)

	var panel := PanelContainer.new()
	panel.position = Vector2(24, 24)
	panel.custom_minimum_size = Vector2(610, 0)
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.015, 0.022, 0.035, 0.78)
	style.border_color = Color(0.25, 0.38, 0.58, 0.45)
	style.set_border_width_all(1)
	style.set_corner_radius_all(10)
	style.content_margin_left = 16
	style.content_margin_right = 16
	style.content_margin_top = 12
	style.content_margin_bottom = 12
	panel.add_theme_stylebox_override("panel", style)
	layer.add_child(panel)

	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 4)
	panel.add_child(column)

	var title := Label.new()
	title.text = "godot-tvol  ·  4D volumetric smoke"
	title.add_theme_font_size_override("font_size", 22)
	title.add_theme_color_override("font_color", Color(0.92, 0.95, 1.0))
	column.add_child(title)

	_hud_mode = Label.new()
	_hud_mode.add_theme_font_size_override("font_size", 17)
	column.add_child(_hud_mode)

	_hud_time = Label.new()
	_hud_time.add_theme_font_size_override("font_size", 14)
	_hud_time.add_theme_color_override("font_color", Color(0.62, 0.72, 0.86))
	column.add_child(_hud_time)

	_hud_stats = Label.new()
	_hud_stats.add_theme_font_size_override("font_size", 14)
	_hud_stats.add_theme_color_override("font_color", Color(0.75, 0.82, 0.92))
	column.add_child(_hud_stats)

	_hud_help = Label.new()
	_hud_help.text = "T  toggle dense / streaming cache     drag  orbit     wheel  zoom"
	_hud_help.add_theme_font_size_override("font_size", 13)
	_hud_help.add_theme_color_override("font_color", Color(0.52, 0.62, 0.76))
	column.add_child(_hud_help)
	_update_hud()


func _update_camera() -> void:
	if _camera == null:
		return
	var direction := Vector3(
		cos(_pitch) * sin(_yaw),
		sin(_pitch),
		cos(_pitch) * cos(_yaw)
	)
	_camera.position = _target + direction * _distance
	_camera.look_at(_target, Vector3.UP)


# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

## Build the full dense 4D baseline by stacking every frame along z in one
## hardware-filtered ImageTexture3D. The shader interpolates between the two
## neighbouring frames, so dense and streaming show the exact same 4D frame.
func _build_dense_4d_texture() -> ImageTexture3D:
	var nx := _asset.dims[0]
	var ny := _asset.dims[1]
	var nz := _asset.dims[2]
	var frames := _asset.get_frames()
	var images: Array[Image] = []
	var slice_bytes := nx * ny * 4
	for frame_index in frames:
		var frame := _asset.decompress_frame_grid(float(frame_index), 0)
		var bytes := frame.to_byte_array()
		for z in nz:
			var slice := bytes.slice(z * slice_bytes, (z + 1) * slice_bytes)
			images.append(Image.create_from_data(nx, ny, false, Image.FORMAT_RF, slice))
	var texture := ImageTexture3D.new()
	var err := texture.create(Image.FORMAT_RF, nx, ny, nz * frames, false, images)
	if err != OK:
		push_error("TVOL demo: dense ImageTexture3D.create failed (%d) for depth %d" % [err, nz * frames])
		return null
	return texture


func _apply_mode(mode: ViewMode) -> void:
	_mode = mode
	if _volume_material == null:
		return
	if _mode == ViewMode.DENSE:
		_volume_material.set_shader_parameter("dense_stacked", true)
		_volume_material.set_shader_parameter("volume", _dense_texture)
	else:
		_volume_material.set_shader_parameter("dense_stacked", false)
		_volume_material.set_shader_parameter("volume", _cache.get_texture())
		_last_cache_time = -1.0
		_set_time(_time01, true)
	_update_hud()


func _set_time(value: float, force := false) -> void:
	_time01 = clampf(value, 0.0, 1.0)
	if _volume_material != null:
		_volume_material.set_shader_parameter("frame_time", _time01 * float(_asset.get_frames() - 1))
	if _mode == ViewMode.STREAMING and _cache != null:
		if force or absf(_time01 - _last_cache_time) > 1e-4:
			_cache.set_time01(_time01)
			_last_cache_time = _time01
	_update_hud()


func _update_hud() -> void:
	if _hud_mode == null or _asset == null:
		return
	if _mode == ViewMode.DENSE:
		_hud_mode.text = "DENSE 4D  ·  full ImageTexture3D baseline"
		_hud_mode.add_theme_color_override("font_color", Color(1.0, 0.72, 0.42))
	else:
		_hud_mode.text = "STREAMING CACHE  ·  GPU compute → Texture3DRD"
		_hud_mode.add_theme_color_override("font_color", Color(0.45, 0.92, 0.72))
	var t_grid := _time01 * float(_asset.get_frames() - 1)
	_hud_time.text = "time %.3f   frame %d + %.2f   ·   %s" % [
		_time01, int(floor(t_grid)), t_grid - floor(t_grid), _asset.describe(),
	]
	var vram := _cache.get_vram_bytes() if _mode == ViewMode.STREAMING else _asset.get_dense_bytes(true)
	_hud_stats.text = "FPS %5.1f   frame %6.2f ms   ·   VRAM %s   ·   .tvol %s" % [
		_hud_fps,
		1000.0 / maxf(_hud_fps, 1e-4),
		_human_bytes(vram),
		_human_bytes(_asset.payload.size()),
	]


# ---------------------------------------------------------------------------
# Capture + benchmark
# ---------------------------------------------------------------------------

func _find_capture_dir() -> String:
	var value := OS.get_environment("TVOL_CAPTURE_DIR")
	var args := OS.get_cmdline_user_args()
	for i in args.size():
		var arg := args[i]
		if arg.begins_with("--capture-dir="):
			value = arg.substr("--capture-dir=".length())
		elif arg == "--capture-dir" and i + 1 < args.size():
			value = args[i + 1]
	return value.strip_edges()


func _absolute_dir(path: String) -> String:
	if path.begins_with("res://") or path.begins_with("user://"):
		return ProjectSettings.globalize_path(path)
	if path.is_absolute_path():
		return path
	return ProjectSettings.globalize_path("res://").path_join(path)


func _run_capture() -> void:
	var directory := _absolute_dir(_capture_dir if not _capture_dir.is_empty() else DEFAULT_CAPTURE_DIR)
	DirAccess.make_dir_recursive_absolute(directory)
	# Let the window reach 1920x1080 before measuring or capturing.
	for _i in 4:
		await get_tree().process_frame

	var dense := await _capture_mode(ViewMode.DENSE, directory.path_join("dense.png"))
	var streaming := await _capture_mode(ViewMode.STREAMING, directory.path_join("streaming_cache.png"))
	var comparison := _compare_captures(
		directory.path_join("dense.png"),
		directory.path_join("streaming_cache.png"),
		directory.path_join("comparison_side_by_side.png")
	)
	_write_results(directory.path_join("benchmark_results.txt"), dense, streaming, comparison)
	print("\nCapture complete: %s" % directory)
	print("  dense.png, streaming_cache.png, comparison_side_by_side.png, benchmark_results.txt")
	get_tree().quit(0)


func _capture_mode(mode: ViewMode, path: String) -> Dictionary:
	_apply_mode(mode)
	_set_time(_time01, true)
	for _i in WARMUP_FRAMES:
		await get_tree().process_frame

	var start := Time.get_ticks_usec()
	for _i in MEASURE_FRAMES:
		await get_tree().process_frame
	var elapsed_usec := Time.get_ticks_usec() - start
	var fps := float(MEASURE_FRAMES) * 1.0e6 / float(maxi(1, elapsed_usec))
	var frame_ms := float(elapsed_usec) / float(MEASURE_FRAMES) / 1000.0

	var decompress_ms := 0.0
	var decompress_min := 0.0
	var decompress_max := 0.0
	if mode == ViewMode.STREAMING:
		var samples: Array[float] = []
		for _i in DECOMPRESS_SAMPLES:
			samples.append(float(_cache.decompress_and_wait(_time01)) / 1000.0)
		samples.sort()
		decompress_ms = samples[samples.size() / 2]
		decompress_min = samples[0]
		decompress_max = samples[samples.size() - 1]

	# Two post-draw waits make sure the frame we just measured is on screen.
	_hud_fps = fps
	_update_hud()
	await RenderingServer.frame_post_draw
	await RenderingServer.frame_post_draw
	var image := get_viewport().get_texture().get_image()
	image.save_png(path)
	var vram := _cache.get_vram_bytes() if mode == ViewMode.STREAMING else _asset.get_dense_bytes(true)
	return {
		"mode": "Dense 4D" if mode == ViewMode.DENSE else "Streaming cache",
		"fps": fps,
		"frame_ms": frame_ms,
		"decompress_ms": decompress_ms,
		"decompress_min": decompress_min,
		"decompress_max": decompress_max,
		"vram": vram,
		"payload": _asset.payload.size(),
		"image": path,
	}


func _compare_captures(dense_path: String, streaming_path: String, output_path: String) -> Dictionary:
	var a := Image.load_from_file(dense_path)
	var b := Image.load_from_file(streaming_path)
	if a == null or b == null:
		return {"valid": false}
	a.convert(Image.FORMAT_RGB8)
	b.convert(Image.FORMAT_RGB8)
	var width := mini(a.get_width(), b.get_width())
	var height := mini(a.get_height(), b.get_height())
	var full := _image_stats(a, b, Rect2i(0, 0, width, height))
	var no_hud := _image_stats(a, b, Rect2i(0, HUD_EXCLUDE_HEIGHT, width, height - HUD_EXCLUDE_HEIGHT))

	var side := Image.create(width * 2, height, false, Image.FORMAT_RGB8)
	side.blit_rect(a, Rect2i(0, 0, width, height), Vector2i(0, 0))
	side.blit_rect(b, Rect2i(0, 0, width, height), Vector2i(width, 0))
	side.save_png(output_path)
	return {
		"valid": true,
		"width": width,
		"height": height,
		"full_psnr": full["psnr"],
		"full_mae": full["mae"],
		"nohud_psnr": no_hud["psnr"],
		"nohud_mae": no_hud["mae"],
	}


func _image_stats(a: Image, b: Image, region: Rect2i) -> Dictionary:
	var da := a.get_data()
	var db := b.get_data()
	var width := a.get_width()
	var total := 0.0
	var absolute := 0.0
	var count := 0
	for y in range(region.position.y, region.position.y + region.size.y):
		var row := y * width
		for x in range(region.position.x, region.position.x + region.size.x):
			var i := (row + x) * 3
			var dr := float(da[i]) - float(db[i])
			var dg := float(da[i + 1]) - float(db[i + 1])
			var dbl := float(da[i + 2]) - float(db[i + 2])
			total += dr * dr + dg * dg + dbl * dbl
			absolute += absf(dr) + absf(dg) + absf(dbl)
			count += 3
	var mse := total / float(maxi(1, count)) / (255.0 * 255.0)
	var mae := absolute / float(maxi(1, count)) / 255.0
	var psnr := 99.0
	if mse > 1e-20:
		psnr = 10.0 * log(1.0 / mse) / log(10.0)
	return {"psnr": psnr, "mae": mae}


func _write_results(path: String, dense: Dictionary, streaming: Dictionary, comparison: Dictionary) -> void:
	var file := FileAccess.open(path, FileAccess.WRITE)
	if file == null:
		push_error("TVOL demo: could not write %s" % path)
		return
	file.store_line("godot-tvol 1920x1080 capture benchmark")
	file.store_line("Godot %s  ·  %s  ·  %s" % [
		Engine.get_version_info()["string"],
		RenderingServer.get_video_adapter_name(),
		RenderingServer.get_video_adapter_api_version(),
	])
	file.store_line("Asset: %s  (%d bytes, %s)" % [ASSET_PATH, _asset.payload.size(), _asset.describe()])
	file.store_line("Time: %.3f (frozen)  ·  camera fixed  ·  vsync disabled" % _time01)
	file.store_line("Frame timing: wall clock around %d warmed-up frames; decompress: dispatch + readback sync, median of %d." % [MEASURE_FRAMES, DECOMPRESS_SAMPLES])
	file.store_line("")
	file.store_line("%-16s %8s %10s %12s %14s %12s" % ["Mode", "FPS", "Frame ms", "Decompress", "Resident VRAM", ".tvol"])
	for row in [dense, streaming]:
		var decompress := "-"
		if row["decompress_ms"] > 0.0:
			decompress = "%.4f ms" % row["decompress_ms"]
		file.store_line("%-16s %8.1f %10.3f %12s %14s %12s" % [
			row["mode"], row["fps"], row["frame_ms"], decompress,
			_human_bytes(row["vram"]), _human_bytes(row["payload"]),
		])
	if streaming["decompress_ms"] > 0.0:
		file.store_line("Decompress range: %.4f .. %.4f ms" % [streaming["decompress_min"], streaming["decompress_max"]])
	file.store_line("")
	if comparison.get("valid", false):
		file.store_line("Pixel comparison (dense.png vs streaming_cache.png):")
		file.store_line("  Full image:     PSNR %.3f dB   MAE %.6f" % [comparison["full_psnr"], comparison["full_mae"]])
		file.store_line("  Excluding HUD:  PSNR %.3f dB   MAE %.6f" % [comparison["nohud_psnr"], comparison["nohud_mae"]])
		file.store_line("  Size: %dx%d   ·   HUD excluded above y=%d" % [comparison["width"], comparison["height"], HUD_EXCLUDE_HEIGHT])
	else:
		file.store_line("Pixel comparison failed.")
	file.close()


func _human_bytes(bytes: int) -> String:
	if bytes >= 1024 * 1024:
		return "%.2f MB" % (bytes / (1024.0 * 1024.0))
	if bytes >= 1024:
		return "%.1f KB" % (bytes / 1024.0)
	return "%d B" % bytes


func _exit_tree() -> void:
	if _cache != null:
		_cache.free_cache()
