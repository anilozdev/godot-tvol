class_name TvolStreamingCache
extends RefCounted

## GPU Streaming Texture3D Cache for a TvolAsset.
##
## The compressed payload stays resident. One reusable R32Float Texture3D holds
## only the active frame, rebuilt by separable compute passes:
##   Tucker: prepare (blend time into the core) -> stage_z -> stage_y -> write_out
##   TT:     prepare (blend G4 into M2) -> stage_z -> write_out
## Total work is O(N^3 * rank) instead of O(N^3 * rank^3).
##
## Usage:
##   var cache := TvolStreamingCache.new(asset)
##   cache.set_time01(0.3)
##   material.set_shader_parameter("volume", cache.get_texture())
##
## The texture is a Texture3DRD created on the main RenderingDevice, so it can
## be bound to any Godot 3D texture uniform. Only one channel is cached.

const SHADER_PATH := "res://addons/tvol/shaders/tvol_decompress.glsl"
const HEADER_SIZE := 64
const PASS_PREPARE := 0
const PASS_STAGE_Z := 1
const PASS_STAGE_Y := 2
const PASS_WRITE_OUT := 3

var asset: TvolAsset
var channel: int = 0

var _rd: RenderingDevice
var _valid := false
var _shaders: Array[RID] = []
var _pipelines: Array[RID] = []
var _uniform_sets: Array[RID] = []
var _header_buffer: RID
var _data_buffer: RID
var _stage_buffers: Array[RID] = []
var _texture_rid: RID
var _texture: Texture3DRD
var _header_bytes := PackedByteArray()
var _stage_sizes: Array[int] = []
var _data_size := 0
var _time01 := -1.0
var _has_decompressed := false
var _t0 := 0
var _t1 := 0
var _ft := 0.0
var _last_decompress_usec := 0
var _freed := false


func _init(tvol_asset: TvolAsset, cache_channel := 0) -> void:
	asset = tvol_asset
	channel = clampi(cache_channel, 0, maxi(0, asset.channels - 1))
	_rd = RenderingServer.get_rendering_device()
	if _rd == null:
		push_error("TVOL: no RenderingDevice (headless or OpenGL renderer)")
		return
	_header_bytes.resize(HEADER_SIZE)
	_compute_layout()
	if not _create_shaders():
		return
	if not _create_buffers():
		return
	if not _create_texture():
		return
	if not _create_uniform_sets():
		return
	_valid = true


func is_valid() -> bool:
	return _valid


func _notification(what: int) -> void:
	# During NOTIFICATION_PREDELETE the instance can no longer be the target of
	# a method call, so the cleanup is inlined here instead of calling
	# free_cache(). free_cache() remains the explicit public API.
	if what != NOTIFICATION_PREDELETE or _freed:
		return
	_freed = true
	_valid = false
	if _rd == null:
		return
	for uniform_set in _uniform_sets:
		if uniform_set.is_valid():
			_rd.free_rid(uniform_set)
	_uniform_sets.clear()
	for pipeline in _pipelines:
		if pipeline.is_valid():
			_rd.free_rid(pipeline)
	_pipelines.clear()
	for shader in _shaders:
		if shader.is_valid():
			_rd.free_rid(shader)
	_shaders.clear()
	if _header_buffer.is_valid():
		_rd.free_rid(_header_buffer)
		_header_buffer = RID()
	if _data_buffer.is_valid():
		_rd.free_rid(_data_buffer)
		_data_buffer = RID()
	for stage in _stage_buffers:
		if stage.is_valid():
			_rd.free_rid(stage)
	_stage_buffers.clear()
	if _texture != null:
		_texture.set_texture_rd_rid(RID())
		_texture = null
	if _texture_rid.is_valid():
		_rd.free_rid(_texture_rid)
		_texture_rid = RID()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

## Normalized time in [0, 1]. Static 3D volumes decompress exactly once.
func set_time01(value: float) -> void:
	if not _valid:
		return
	value = clampf(value, 0.0, 1.0)
	if asset.get_frames() <= 1 and _has_decompressed:
		return
	if _has_decompressed and is_equal_approx(value, _time01):
		return
	_time01 = value
	_update_header()
	_dispatch()
	_has_decompressed = true


func get_time01() -> float:
	return _time01


## The single-frame R32Float Texture3D, ready to bind to a sampler3D uniform.
func get_texture() -> Texture3D:
	return _texture


func get_texture_rd() -> Texture3DRD:
	return _texture


## Dispatch the requested frame and wait for the GPU to finish. Returns the
## measured wall time in microseconds (dispatch + sync, useful for benchmarks).
func decompress_and_wait(time01 := -1.0) -> int:
	if not _valid:
		return 0
	if time01 >= 0.0:
		_has_decompressed = false
		set_time01(time01)
	var start := Time.get_ticks_usec()
	# Reading back a word forces the pending compute list to complete.
	_rd.buffer_get_data(_stage_buffers[0], 0, 4)
	_last_decompress_usec = Time.get_ticks_usec() - start
	return _last_decompress_usec


## Read the whole cached frame back as f32 values (x-fastest, then y, z).
## This synchronizes with the GPU.
func read_back_frame() -> PackedFloat32Array:
	if not _valid or not _texture_rid.is_valid():
		return PackedFloat32Array()
	var bytes := _rd.texture_get_data(_texture_rid, 0)
	return bytes.to_float32_array()


func get_vram_bytes() -> int:
	if not _valid:
		return 0
	var total := HEADER_SIZE + _data_size + asset.dims[0] * asset.dims[1] * asset.dims[2] * 4
	for size in _stage_sizes:
		total += size
	return total


func get_dense_bytes() -> int:
	return asset.get_dense_bytes(true)


func get_vram_reduction() -> float:
	return float(get_dense_bytes()) / maxf(1.0, float(get_vram_bytes()))


func get_payload_reduction() -> float:
	return float(get_dense_bytes()) / maxf(1.0, float(asset.payload.size()))


func get_last_decompress_usec() -> int:
	return _last_decompress_usec


func get_time_slices() -> Dictionary:
	return {"t0": _t0, "t1": _t1, "ft": _ft}


func free_cache() -> void:
	if _freed:
		return
	_freed = true
	_valid = false
	if _rd == null:
		return
	for uniform_set in _uniform_sets:
		if uniform_set.is_valid():
			_rd.free_rid(uniform_set)
	_uniform_sets.clear()
	for pipeline in _pipelines:
		if pipeline.is_valid():
			_rd.free_rid(pipeline)
	_pipelines.clear()
	for shader in _shaders:
		if shader.is_valid():
			_rd.free_rid(shader)
	_shaders.clear()
	if _header_buffer.is_valid():
		_rd.free_rid(_header_buffer)
		_header_buffer = RID()
	if _data_buffer.is_valid():
		_rd.free_rid(_data_buffer)
		_data_buffer = RID()
	for stage in _stage_buffers:
		if stage.is_valid():
			_rd.free_rid(stage)
	_stage_buffers.clear()
	if _texture != null:
		_texture.set_texture_rd_rid(RID())
		_texture = null
	if _texture_rid.is_valid():
		_rd.free_rid(_texture_rid)
		_texture_rid = RID()


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

func _compute_layout() -> void:
	var nx := asset.dims[0]
	var ny := asset.dims[1]
	var nz := asset.dims[2]
	var r0 := asset.ranks[0]
	var r1 := asset.ranks[1]
	var r2 := asset.ranks[2]
	if asset.method == TvolAsset.METHOD_TUCKER:
		_stage_sizes = [r0 * r1 * r2, r0 * r1 * nz, r0 * ny * nz]
	else:
		_stage_sizes = [r1 * nz, r0 * ny * nz, nx * ny * nz]


func _compile_pipeline(entry: String) -> bool:
	var common := FileAccess.get_file_as_string(SHADER_PATH)
	if common.is_empty():
		push_error("TVOL: could not read compute shader source '%s'" % SHADER_PATH)
		return false
	var source := RDShaderSource.new()
	source.language = RenderingDevice.SHADER_LANGUAGE_GLSL
	source.source_compute = common + "\nvoid main() { %s_main(); }\n" % entry
	var spirv := _rd.shader_compile_spirv_from_source(source)
	if spirv.compile_error_compute != "":
		push_error("TVOL: GLSL compile error in %s: %s" % [entry, spirv.compile_error_compute])
		return false
	var shader := _rd.shader_create_from_spirv(spirv)
	if not shader.is_valid():
		push_error("TVOL: shader_create_from_spirv failed for %s" % entry)
		return false
	var pipeline := _rd.compute_pipeline_create(shader)
	if not pipeline.is_valid():
		push_error("TVOL: compute_pipeline_create failed for %s" % entry)
		return false
	_shaders.append(shader)
	_pipelines.append(pipeline)
	return true


func _create_shaders() -> bool:
	for entry in ["prepare", "stage_z", "stage_y", "write_out"]:
		if not _compile_pipeline(entry):
			return false
	return true


func _create_buffers() -> bool:
	_header_buffer = _rd.uniform_buffer_create(HEADER_SIZE, _header_bytes)
	var data := asset.payload.duplicate()
	var padded := (data.size() + 3) & ~3
	if padded != data.size():
		data.resize(padded)
	_data_size = data.size()
	_data_buffer = _rd.storage_buffer_create(data.size(), data)
	for count in _stage_sizes:
		var size := maxi(4, count * 4)
		_stage_buffers.append(_rd.storage_buffer_create(size))
	return _header_buffer.is_valid() and _data_buffer.is_valid()


func _create_texture() -> bool:
	var format := RDTextureFormat.new()
	format.width = asset.dims[0]
	format.height = asset.dims[1]
	format.depth = asset.dims[2]
	format.mipmaps = 1
	format.format = RenderingDevice.DATA_FORMAT_R32_SFLOAT
	format.texture_type = RenderingDevice.TEXTURE_TYPE_3D
	format.usage_bits = (
		RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
		| RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	)
	var view := RDTextureView.new()
	_texture_rid = _rd.texture_create(format, view)
	if not _texture_rid.is_valid():
		push_error("TVOL: texture_create failed")
		return false
	_texture = Texture3DRD.new()
	_texture.set_texture_rd_rid(_texture_rid)
	return true


func _create_uniform_sets() -> bool:
	for shader in _shaders:
		var uniforms: Array[RDUniform] = []
		var u0 := RDUniform.new()
		u0.uniform_type = RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER
		u0.binding = 0
		u0.add_id(_header_buffer)
		uniforms.append(u0)
		var u1 := RDUniform.new()
		u1.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
		u1.binding = 1
		u1.add_id(_data_buffer)
		uniforms.append(u1)
		for i in 3:
			var u := RDUniform.new()
			u.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
			u.binding = 2 + i
			u.add_id(_stage_buffers[i])
			uniforms.append(u)
		var u5 := RDUniform.new()
		u5.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
		u5.binding = 5
		u5.add_id(_texture_rid)
		uniforms.append(u5)
		var uniform_set := _rd.uniform_set_create(uniforms, shader, 0)
		if not uniform_set.is_valid():
			push_error("TVOL: uniform_set_create failed")
			return false
		_uniform_sets.append(uniform_set)
	return true


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

func _update_header() -> void:
	var frames := asset.get_frames()
	var t := clampf(_time01, 0.0, 1.0) * float(frames - 1)
	_t0 = int(floor(t))
	_t1 = mini(_t0 + 1, frames - 1)
	_ft = t - float(_t0)

	_header_bytes.encode_u32(0, asset.method)
	_header_bytes.encode_u32(4, asset.dtype)
	_header_bytes.encode_u32(8, asset.channels)
	_header_bytes.encode_u32(12, asset.dims[0])
	_header_bytes.encode_u32(16, asset.dims[1])
	_header_bytes.encode_u32(20, asset.dims[2])
	_header_bytes.encode_u32(24, asset.ranks[0])
	_header_bytes.encode_u32(28, asset.ranks[1])
	_header_bytes.encode_u32(32, asset.ranks[2])
	_header_bytes.encode_u32(36, asset.ranks[3])
	_header_bytes.encode_u32(40, frames)
	_header_bytes.encode_u32(44, channel)
	_header_bytes.encode_u32(48, _t0)
	_header_bytes.encode_u32(52, _t1)
	_header_bytes.encode_float(56, _ft)
	_header_bytes.encode_u32(60, 0)


func _workgroups(pass_index: int) -> int:
	var nx := asset.dims[0]
	var ny := asset.dims[1]
	var nz := asset.dims[2]
	var r0 := asset.ranks[0]
	var r1 := asset.ranks[1]
	var r2 := asset.ranks[2]
	var count := 0
	match pass_index:
		PASS_PREPARE:
			count = r0 * r1 * r2 if asset.method == TvolAsset.METHOD_TUCKER else r1 * nz
		PASS_STAGE_Z:
			count = r0 * r1 * nz if asset.method == TvolAsset.METHOD_TUCKER else r0 * ny * nz
		PASS_STAGE_Y:
			count = r0 * ny * nz
		PASS_WRITE_OUT:
			count = nx * ny * nz
	return (count + 63) >> 6


func _dispatch() -> void:
	if not _valid:
		return
	_rd.buffer_update(_header_buffer, 0, HEADER_SIZE, _header_bytes)
	var passes: Array[int] = [PASS_PREPARE, PASS_STAGE_Z]
	if asset.method == TvolAsset.METHOD_TUCKER:
		passes.append(PASS_STAGE_Y)
	passes.append(PASS_WRITE_OUT)
	var compute_list := _rd.compute_list_begin()
	for i in passes.size():
		var pass_index: int = passes[i]
		_rd.compute_list_bind_compute_pipeline(compute_list, _pipelines[pass_index])
		_rd.compute_list_bind_uniform_set(compute_list, _uniform_sets[pass_index], 0)
		_rd.compute_list_dispatch(compute_list, _workgroups(pass_index), 1, 1)
		if i + 1 < passes.size():
			_rd.compute_list_add_barrier(compute_list)
	_rd.compute_list_end()
