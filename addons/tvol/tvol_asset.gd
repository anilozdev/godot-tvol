@tool
class_name TvolAsset
extends Resource

## A `.tvol` volumetric tensor asset, 100% binary-compatible with the format
## written by bevy-tvol 0.5.0 (format version 2; version 1 is also read).
##
## Supports Tucker/HOSVD and Tensor-Train payloads, f32 and packed f16 storage,
## multi-channel volumes, and 3D or animated 4D volumes. The compressed factors
## can be sampled directly on the CPU or decompressed into a dense frame.

const TVOL_MAGIC := "TVOL"
const HEADER_LEN_V1 := 80
const HEADER_LEN_V2 := 96

const METHOD_TUCKER := 1
const METHOD_TENSOR_TRAIN := 2

const DTYPE_F32 := 1
const DTYPE_F16 := 2

## Format version of the file that produced this asset (1 or 2).
var format_version := 2
## 1 = Tucker/HOSVD, 2 = Tensor-Train.
var method := METHOD_TUCKER
## 1 = f32 payload, 2 = packed f16 payload.
var dtype := DTYPE_F32
var channels := 1
## `[nx, ny, nz, nt]`. `nt` is 1 for static volumes.
var dims := PackedInt32Array([1, 1, 1, 1])
## Header rank slots. Tucker: `[r0, r1, r2, r3]` (r3 is temporal).
## TT: `[bond0, bond1, bond2, 0]`.
var ranks := PackedInt32Array([0, 0, 0, 0])
var domain_min := Vector3.ZERO
var domain_max := Vector3.ONE

## Raw payload bytes exactly as stored in the file (f32 words or packed f16
## pairs). This is what the GPU cache uploads.
var payload := PackedByteArray()

# Decoded payload values, split into the same arrays as tvol-core.
var ux := PackedFloat32Array()
var uy := PackedFloat32Array()
var uz := PackedFloat32Array()
var ut := PackedFloat32Array()
var core := PackedFloat32Array()
var g1 := PackedFloat32Array()
var g2 := PackedFloat32Array()
var g3 := PackedFloat32Array()
var g4 := PackedFloat32Array()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

static func load_from_file(path: String) -> TvolAsset:
	var bytes := FileAccess.get_file_as_bytes(path)
	if bytes.is_empty():
		push_error("TVOL: could not read '%s'" % path)
		return null
	return from_bytes(bytes)


static func from_bytes(bytes: PackedByteArray) -> TvolAsset:
	if bytes.size() < HEADER_LEN_V1:
		push_error("TVOL: truncated header")
		return null
	if bytes.slice(0, 4).get_string_from_ascii() != TVOL_MAGIC:
		push_error("TVOL: bad magic")
		return null
	var version := bytes.decode_u32(4)
	if version != 1 and version != 2:
		push_error("TVOL: unsupported format version %d" % version)
		return null
	var header_len := HEADER_LEN_V2 if version == 2 else HEADER_LEN_V1
	if bytes.size() < header_len:
		push_error("TVOL: truncated v%d header" % version)
		return null

	var crc_offset := 92 if version == 2 else 76
	var stored_header_crc := bytes.decode_u32(crc_offset)
	if crc32(bytes.slice(0, crc_offset)) != stored_header_crc:
		push_error("TVOL: header CRC mismatch")
		return null

	var asset := TvolAsset.new()
	asset.format_version = version
	asset.method = bytes[8]
	asset.dtype = bytes[9]
	asset.channels = bytes.decode_u16(10)
	if asset.method != METHOD_TUCKER and asset.method != METHOD_TENSOR_TRAIN:
		push_error("TVOL: unsupported method %d" % asset.method)
		return null
	if asset.dtype != DTYPE_F32 and asset.dtype != DTYPE_F16:
		push_error("TVOL: unsupported dtype %d" % asset.dtype)
		return null

	if version == 1:
		asset.dims = PackedInt32Array([
			bytes.decode_u32(12), bytes.decode_u32(16), bytes.decode_u32(20), 1,
		])
		asset.ranks = PackedInt32Array([
			bytes.decode_u32(24), bytes.decode_u32(28), bytes.decode_u32(32), 0,
		])
		asset.domain_min = Vector3(
			bytes.decode_float(40), bytes.decode_float(44), bytes.decode_float(48)
		)
		asset.domain_max = Vector3(
			bytes.decode_float(52), bytes.decode_float(56), bytes.decode_float(60)
		)
	else:
		asset.dims = PackedInt32Array([
			bytes.decode_u32(12), bytes.decode_u32(16),
			bytes.decode_u32(20), bytes.decode_u32(24),
		])
		asset.ranks = PackedInt32Array([
			bytes.decode_u32(28), bytes.decode_u32(32),
			bytes.decode_u32(36), bytes.decode_u32(40),
		])
		asset.domain_min = Vector3(
			bytes.decode_float(48), bytes.decode_float(52), bytes.decode_float(56)
		)
		asset.domain_max = Vector3(
			bytes.decode_float(64), bytes.decode_float(68), bytes.decode_float(72)
		)

	var payload_len := bytes.decode_u64(80 if version == 2 else 64)
	var payload_crc := bytes.decode_u32(88 if version == 2 else 72)
	if payload_len != bytes.size() - header_len:
		push_error(
			"TVOL: payload length mismatch (header %d, file %d)"
			% [payload_len, bytes.size() - header_len]
		)
		return null
	var payload := bytes.slice(header_len)
	if crc32(payload) != payload_crc:
		push_error("TVOL: payload CRC mismatch")
		return null
	asset.payload = payload

	var values := asset._decode_payload(payload)
	if values.is_empty() and payload.size() > 0:
		return null
	if not asset._split_payload(values):
		return null
	return asset


func _decode_payload(bytes: PackedByteArray) -> PackedFloat32Array:
	var stride := 4 if dtype == DTYPE_F32 else 2
	if bytes.size() % stride != 0:
		push_error("TVOL: payload is not a multiple of the storage element size")
		return PackedFloat32Array()
	var count := bytes.size() / stride
	var values := PackedFloat32Array()
	values.resize(count)
	if dtype == DTYPE_F32:
		for i in count:
			values[i] = bytes.decode_float(i * 4)
	else:
		for i in count:
			values[i] = half_to_float(bytes.decode_u16(i * 2))
	return values


func _split_payload(values: PackedFloat32Array) -> bool:
	var nx := dims[0]
	var ny := dims[1]
	var nz := dims[2]
	var nt := dims[3]
	var r0 := ranks[0]
	var r1 := ranks[1]
	var r2 := ranks[2]
	var r3 := ranks[3]
	if nx <= 0 or ny <= 0 or nz <= 0 or nt <= 0 or channels <= 0:
		push_error("TVOL: invalid dimensions")
		return false
	var offset := 0
	if method == METHOD_TUCKER:
		if r0 <= 0 or r1 <= 0 or r2 <= 0 or r0 > nx or r1 > ny or r2 > nz:
			push_error("TVOL: invalid Tucker ranks")
			return false
		var n_ux := nx * r0
		var n_uy := ny * r1
		var n_uz := nz * r2
		if r3 == 0:
			var n_core := r0 * r1 * r2 * channels
			if values.size() != n_ux + n_uy + n_uz + n_core:
				push_error("TVOL: Tucker payload size mismatch")
				return false
			ux = values.slice(offset, offset + n_ux); offset += n_ux
			uy = values.slice(offset, offset + n_uy); offset += n_uy
			uz = values.slice(offset, offset + n_uz); offset += n_uz
			core = values.slice(offset, offset + n_core)
		else:
			if r3 > nt:
				push_error("TVOL: temporal rank exceeds frame count")
				return false
			var n_ut := nt * r3
			var n_core4 := r0 * r1 * r2 * r3 * channels
			if values.size() != n_ux + n_uy + n_uz + n_ut + n_core4:
				push_error("TVOL: Tucker4 payload size mismatch")
				return false
			ux = values.slice(offset, offset + n_ux); offset += n_ux
			uy = values.slice(offset, offset + n_uy); offset += n_uy
			uz = values.slice(offset, offset + n_uz); offset += n_uz
			ut = values.slice(offset, offset + n_ut); offset += n_ut
			core = values.slice(offset, offset + n_core4)
	else:
		if r0 <= 0 or r1 <= 0:
			push_error("TVOL: invalid Tensor-Train ranks")
			return false
		var n_g1 := nx * r0
		var n_g2 := r0 * ny * r1
		if r2 == 0:
			var n_g3 := r1 * nz * channels
			if values.size() != n_g1 + n_g2 + n_g3:
				push_error("TVOL: Tensor-Train payload size mismatch")
				return false
			g1 = values.slice(offset, offset + n_g1); offset += n_g1
			g2 = values.slice(offset, offset + n_g2); offset += n_g2
			g3 = values.slice(offset, offset + n_g3)
		else:
			if r2 > nt * channels:
				push_error("TVOL: Tensor-Train temporal rank exceeds frame*channel count")
				return false
			var n_g3_4 := r1 * nz * r2
			var n_g4 := r2 * nt * channels
			if values.size() != n_g1 + n_g2 + n_g3_4 + n_g4:
				push_error("TVOL: Tensor-Train4 payload size mismatch")
				return false
			g1 = values.slice(offset, offset + n_g1); offset += n_g1
			g2 = values.slice(offset, offset + n_g2); offset += n_g2
			g3 = values.slice(offset, offset + n_g3_4); offset += n_g3_4
			g4 = values.slice(offset, offset + n_g4)
	return true


# ---------------------------------------------------------------------------
# Header helpers
# ---------------------------------------------------------------------------

func is_4d() -> bool:
	if method == METHOD_TUCKER:
		return ranks[3] > 0
	return ranks[2] > 0


func get_frames() -> int:
	return maxi(1, dims[3])


func get_dims3() -> Vector3i:
	return Vector3i(dims[0], dims[1], dims[2])


func get_voxel_count() -> int:
	return dims[0] * dims[1] * dims[2]


func get_param_count() -> int:
	return ux.size() + uy.size() + uz.size() + ut.size() + core.size() \
		+ g1.size() + g2.size() + g3.size() + g4.size()


func get_payload_bytes() -> int:
	return payload.size()


func get_dense_bytes(include_frames := true) -> int:
	var frames := get_frames() if include_frames else 1
	return get_voxel_count() * frames * channels * 4


func get_compression_ratio(include_frames := true) -> float:
	return float(get_dense_bytes(include_frames)) / maxf(1.0, float(payload.size()))


func get_method_name() -> String:
	return "Tucker" if method == METHOD_TUCKER else "Tensor-Train"


func get_dtype_name() -> String:
	return "f32" if dtype == DTYPE_F32 else "f16"


func describe() -> String:
	return "%s %s %dx%dx%d x %d frames, channels %d, ranks %s, %d payload bytes" % [
		get_method_name(), get_dtype_name(), dims[0], dims[1], dims[2],
		get_frames(), channels, str(ranks), payload.size(),
	]


func world_to_grid(position: Vector3) -> Vector3:
	var span := Vector3(
		maxf(domain_max.x - domain_min.x, 1e-20),
		maxf(domain_max.y - domain_min.y, 1e-20),
		maxf(domain_max.z - domain_min.z, 1e-20)
	)
	var u := (position - domain_min) / span
	u = Vector3(clampf(u.x, 0.0, 1.0), clampf(u.y, 0.0, 1.0), clampf(u.z, 0.0, 1.0))
	return Vector3(
		u.x * (dims[0] - 1), u.y * (dims[1] - 1), u.z * (dims[2] - 1)
	)


# ---------------------------------------------------------------------------
# CPU sampling (per-voxel reference path)
# ---------------------------------------------------------------------------

## Reconstruct one voxel/channel from the factors, interpolating the temporal
## axis between slices `t0` and `t1` with fraction `ft`.
func reconstruct_voxel_naive(
	x: int, y: int, z: int, t0: int, t1: int, ft: float, channel: int = 0
) -> float:
	channel = clampi(channel, 0, channels - 1)
	var r0 := ranks[0]
	var r1 := ranks[1]
	var r2 := ranks[2]
	var ny := dims[1]
	var nz := dims[2]
	var nt := dims[3]
	if method == METHOD_TUCKER:
		var r3 := ranks[3]
		var acc := 0.0
		if r3 == 0:
			for d in r2:
				var uzv := uz[z * r2 + d]
				for b in r1:
					var uyv := uy[y * r1 + b]
					for a in r0:
						acc += core[a + r0 * (b + r1 * (d + r2 * channel))] \
							* ux[x * r0 + a] * uyv * uzv
		else:
			for e in r3:
				var utv := lerpf(ut[t0 * r3 + e], ut[t1 * r3 + e], ft)
				for d in r2:
					var uzv := uz[z * r2 + d]
					for b in r1:
						var w := uy[y * r1 + b] * uzv * utv
						for a in r0:
							acc += core[a + r0 * (b + r1 * (d + r2 * (e + r3 * channel)))] \
								* ux[x * r0 + a] * w
		return acc
	var v1 := PackedFloat32Array()
	v1.resize(r0)
	for a in r0:
		v1[a] = g1[x * r0 + a]
	var v2 := PackedFloat32Array()
	v2.resize(r1)
	for b in r1:
		var acc := 0.0
		for a in r0:
			acc += v1[a] * g2[a + r0 * (y + ny * b)]
		v2[b] = acc
	if ranks[2] == 0:
		var acc := 0.0
		for b in r1:
			acc += v2[b] * g3[b + r1 * (z + nz * channel)]
		return acc
	var v3 := PackedFloat32Array()
	v3.resize(ranks[2])
	for d in ranks[2]:
		var acc := 0.0
		for b in r1:
			acc += v2[b] * g3[b + r1 * (z + nz * d)]
		v3[d] = acc
	var out := 0.0
	for d in ranks[2]:
		out += v3[d] * lerpf(
			g4[d + ranks[2] * (t0 + nt * channel)],
			g4[d + ranks[2] * (t1 + nt * channel)],
			ft
		)
	return out


## Trilinear (3D) / quadrilinear (4D) sample in continuous grid coordinates.
func sample_quadlinear(gx: float, gy: float, gz: float, gt: float, channel := 0) -> float:
	var ax := _axis_lerp(gx, dims[0])
	var ay := _axis_lerp(gy, dims[1])
	var az := _axis_lerp(gz, dims[2])
	var at := _axis_lerp(gt, get_frames())
	var x0: int = ax["i0"]
	var x1: int = ax["i1"]
	var tx: float = ax["t"]
	var y0: int = ay["i0"]
	var y1: int = ay["i1"]
	var ty: float = ay["t"]
	var z0: int = az["i0"]
	var z1: int = az["i1"]
	var tz: float = az["t"]
	var t0: int = at["i0"]
	var t1: int = at["i1"]
	var tt: float = at["t"]
	var c000 := reconstruct_voxel_naive(x0, y0, z0, t0, t1, tt, channel)
	var c100 := reconstruct_voxel_naive(x1, y0, z0, t0, t1, tt, channel)
	var c010 := reconstruct_voxel_naive(x0, y1, z0, t0, t1, tt, channel)
	var c110 := reconstruct_voxel_naive(x1, y1, z0, t0, t1, tt, channel)
	var c001 := reconstruct_voxel_naive(x0, y0, z1, t0, t1, tt, channel)
	var c101 := reconstruct_voxel_naive(x1, y0, z1, t0, t1, tt, channel)
	var c011 := reconstruct_voxel_naive(x0, y1, z1, t0, t1, tt, channel)
	var c111 := reconstruct_voxel_naive(x1, y1, z1, t0, t1, tt, channel)
	var c00 := lerpf(c000, c100, tx)
	var c10 := lerpf(c010, c110, tx)
	var c01 := lerpf(c001, c101, tx)
	var c11 := lerpf(c011, c111, tx)
	var c0 := lerpf(c00, c10, ty)
	var c1 := lerpf(c01, c11, ty)
	return lerpf(c0, c1, tz)


func sample_trilinear(gx: float, gy: float, gz: float, channel := 0) -> float:
	return sample_quadlinear(gx, gy, gz, 0.0, channel)


static func _axis_lerp(g: float, n: int) -> Dictionary:
	if n <= 1:
		return {"i0": 0, "i1": 0, "t": 0.0}
	var maximum := float(n - 1)
	var clamped := clampf(g, 0.0, maximum)
	var i0 := int(floor(clamped))
	var i1 := mini(i0 + 1, n - 1)
	return {"i0": i0, "i1": i1, "t": clamped - float(i0)}


# ---------------------------------------------------------------------------
# Separable single-frame decompression (CPU reference for the GPU passes)
# ---------------------------------------------------------------------------

## Decompress one 3D frame at continuous grid time `t_grid` (0 .. frames-1)
## for one channel. Layout is x-fastest, then y, then z. O(N^3 * rank).
func decompress_frame_grid(t_grid: float, channel := 0) -> PackedFloat32Array:
	channel = clampi(channel, 0, channels - 1)
	var at := _axis_lerp(t_grid, get_frames())
	return decompress_frame_slices(at["i0"], at["i1"], at["t"], channel)


## Same, with normalized time in [0, 1].
func decompress_frame_time01(time01: float, channel := 0) -> PackedFloat32Array:
	var frames := get_frames()
	var t_grid := clampf(time01, 0.0, 1.0) * float(frames - 1)
	return decompress_frame_grid(t_grid, channel)


## Separable decompression for explicit temporal slices (the exact values the
## GPU cache header uses).
func decompress_frame_slices(t0: int, t1: int, ft: float, channel := 0) -> PackedFloat32Array:
	channel = clampi(channel, 0, channels - 1)
	var nx := dims[0]
	var ny := dims[1]
	var nz := dims[2]
	var nt := dims[3]
	var r0 := ranks[0]
	var r1 := ranks[1]
	var r2 := ranks[2]
	var out := PackedFloat32Array()
	out.resize(nx * ny * nz)
	if method == METHOD_TUCKER:
		var gt := PackedFloat32Array()
		gt.resize(r0 * r1 * r2)
		if ranks[3] == 0:
			var base := r0 * r1 * r2 * channel
			for i in gt.size():
				gt[i] = core[base + i]
		else:
			var r3 := ranks[3]
			for e in r3:
				var utv := lerpf(ut[t0 * r3 + e], ut[t1 * r3 + e], ft)
				for d in r2:
					for b in r1:
						for a in r0:
							gt[a + r0 * (b + r1 * d)] += \
								core[a + r0 * (b + r1 * (d + r2 * (e + r3 * channel)))] * utv
		var stage1 := PackedFloat32Array()
		stage1.resize(r0 * r1 * nz)
		for z in nz:
			for d in r2:
				var uzv := uz[z * r2 + d]
				for b in r1:
					for a in r0:
						stage1[a + r0 * (b + r1 * z)] += gt[a + r0 * (b + r1 * d)] * uzv
		var stage2 := PackedFloat32Array()
		stage2.resize(r0 * ny * nz)
		for z in nz:
			for y in ny:
				for b in r1:
					var uyv := uy[y * r1 + b]
					for a in r0:
						stage2[a + r0 * (y + ny * z)] += stage1[a + r0 * (b + r1 * z)] * uyv
		for z in nz:
			for y in ny:
				for x in nx:
					var acc := 0.0
					for a in r0:
						acc += stage2[a + r0 * (y + ny * z)] * ux[x * r0 + a]
					out[x + nx * (y + ny * z)] = acc
	else:
		var m2 := PackedFloat32Array()
		m2.resize(r1 * nz)
		if r2 == 0:
			for z in nz:
				for b in r1:
					m2[b + r1 * z] = g3[b + r1 * (z + nz * channel)]
		else:
			for z in nz:
				for b in r1:
					var acc := 0.0
					for d in r2:
						var g4v := lerpf(
							g4[d + r2 * (t0 + nt * channel)],
							g4[d + r2 * (t1 + nt * channel)],
							ft
						)
						acc += g3[b + r1 * (z + nz * d)] * g4v
					m2[b + r1 * z] = acc
		var stage1 := PackedFloat32Array()
		stage1.resize(r0 * ny * nz)
		for z in nz:
			for y in ny:
				for b in r1:
					var m := m2[b + r1 * z]
					for a in r0:
						stage1[a + r0 * (y + ny * z)] += g2[a + r0 * (y + ny * b)] * m
		for z in nz:
			for y in ny:
				for x in nx:
					var acc := 0.0
					for a in r0:
						acc += g1[x * r0 + a] * stage1[a + r0 * (y + ny * z)]
					out[x + nx * (y + ny * z)] = acc
	return out


## Build a hardware-filtered dense `Texture3D` for one frame (the baseline the
## streaming cache replaces).
func create_dense_frame_texture(time01: float, channel := 0) -> ImageTexture3D:
	var images := _frame_slice_images(decompress_frame_time01(time01, channel))
	var texture := ImageTexture3D.new()
	var err := texture.create(Image.FORMAT_RF, dims[0], dims[1], dims[2], false, images)
	if err != OK:
		push_error("TVOL: ImageTexture3D.create failed with error %d" % err)
		return null
	return texture


## Re-upload one frame into an existing dense texture (same dimensions).
func update_dense_frame_texture(texture: ImageTexture3D, time01: float, channel := 0) -> bool:
	if texture == null:
		return false
	var images := _frame_slice_images(decompress_frame_time01(time01, channel))
	texture.update(images)
	return true


func _frame_slice_images(frame: PackedFloat32Array) -> Array[Image]:
	var nx := dims[0]
	var ny := dims[1]
	var nz := dims[2]
	var bytes := frame.to_byte_array()
	var slice_bytes := nx * ny * 4
	var images: Array[Image] = []
	for z in nz:
		var slice := bytes.slice(z * slice_bytes, (z + 1) * slice_bytes)
		images.append(Image.create_from_data(nx, ny, false, Image.FORMAT_RF, slice))
	return images


## Summary statistics of a decompressed frame, used by the compatibility tests.
func frame_stats(time01: float, channel := 0) -> Dictionary:
	var frame := decompress_frame_time01(time01, channel)
	var total := 0.0
	var total_sq := 0.0
	var minimum := INF
	var maximum := -INF
	for v in frame:
		total += v
		total_sq += v * v
		minimum = minf(minimum, v)
		maximum = maxf(maximum, v)
	var n := maxi(1, frame.size())
	return {
		"count": frame.size(),
		"sum": total,
		"sum_sq": total_sq,
		"mean": total / n,
		"rms": sqrt(total_sq / n),
		"min": minimum,
		"max": maximum,
	}


# ---------------------------------------------------------------------------
# f16 + CRC helpers
# ---------------------------------------------------------------------------

static func half_to_float(bits: int) -> float:
	var sign := (bits >> 15) & 1
	var exponent := (bits >> 10) & 0x1F
	var mantissa := bits & 0x3FF
	var value := 0.0
	if exponent == 0:
		if mantissa != 0:
			value = (float(mantissa) / 1024.0) * pow(2.0, -14.0)
	elif exponent == 31:
		value = INF if mantissa == 0 else NAN
	else:
		value = (1.0 + float(mantissa) / 1024.0) * pow(2.0, float(exponent - 15))
	return -value if sign == 1 else value


## IEEE CRC-32 (ISO 3309 / ITU-T V.42), matching tvol-core.
static func crc32(data: PackedByteArray) -> int:
	var table := _get_crc_table()
	var crc := 0xFFFFFFFF
	for byte in data:
		crc = (crc >> 8) ^ table[(crc ^ byte) & 0xFF]
	return (~crc) & 0xFFFFFFFF


static var _crc_table_cache: PackedInt64Array


static func _get_crc_table() -> PackedInt64Array:
	if not _crc_table_cache.is_empty():
		return _crc_table_cache
	var table := PackedInt64Array()
	table.resize(256)
	for i in 256:
		var c := i
		for _j in 8:
			if (c & 1) != 0:
				c = 0xEDB88320 ^ (c >> 1)
			else:
				c = c >> 1
		table[i] = c & 0xFFFFFFFF
	_crc_table_cache = table
	return table
