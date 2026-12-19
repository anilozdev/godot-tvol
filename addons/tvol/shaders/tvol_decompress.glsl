#version 450
// Separable GPU decompression of Tucker / Tensor-Train .tvol volumes into ONE
// R32Float Texture3D frame. This mirrors bevy-tvol v0.5.0's tvol_decompress.wgsl
// pass by pass, with the same buffer layouts and the same rank contractions.
//
// The host appends exactly one entry point (prepare_main, stage_z_main,
// stage_y_main or write_out_main) to this common source and compiles it as a
// separate Godot RenderingDevice compute pipeline.
//
// Bindings (identical for every entry point):
//   0  uniform  DecompressHeader
//   1  storage  packed payload (f32 words or packed f16 pairs)
//   2  storage  stage0 (Tucker: Gt, TT: M2)
//   3  storage  stage1 (Tucker: T1[a,b,z], TT: T1[a,y,z])
//   4  storage  stage2 (Tucker: T2[a,y,z])
//   5  image    out_tex (r32f, written with imageStore)

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std140) uniform DecompressHeader {
	uint method;   // 1 = Tucker, 2 = Tensor-Train
	uint dtype;    // 1 = f32, 2 = packed f16
	uint channels;
	uint nx;
	uint ny;
	uint nz;
	uint r0;
	uint r1;
	uint r2;
	uint r3;       // temporal rank (0 for static 3D)
	uint nt;       // time slices (1 for static 3D)
	uint channel;  // channel cached in the texture
	uint t0;
	uint t1;
	float ft;
	uint pad;
} h;

layout(set = 0, binding = 1, std430) readonly buffer TvolData {
	uint data[];
} tvol;

layout(set = 0, binding = 2, std430) buffer Stage0 { float v[]; } stage0;
layout(set = 0, binding = 3, std430) buffer Stage1 { float v[]; } stage1;
layout(set = 0, binding = 4, std430) buffer Stage2 { float v[]; } stage2;

layout(set = 0, binding = 5, r32f) uniform image3D out_tex;

float tvol_load(uint index) {
	if (h.dtype == 1u) {
		return uintBitsToFloat(tvol.data[index]);
	}
	uint word = tvol.data[index >> 1u];
	vec2 pair = unpackHalf2x16(word);
	return ((index & 1u) == 0u) ? pair.x : pair.y;
}

// Tucker payload offsets: Ux, Uy, Uz, then Ut (4D only) and the core.
uvec4 tucker_offsets() {
	uint n_ux = h.nx * h.r0;
	uint n_uy = h.ny * h.r1;
	uint n_uz = h.nz * h.r2;
	return uvec4(0u, n_ux, n_ux + n_uy, n_ux + n_uy + n_uz);
}

// TT payload offsets: G1, G2, G3, G4 (4D only).
uvec4 tt_offsets() {
	uint n_g1 = h.nx * h.r0;
	uint n_g2 = h.r0 * h.ny * h.r1;
	uint n_g3 = h.r1 * h.nz * h.r2;
	if (h.nt <= 1u) {
		n_g3 = h.r1 * h.nz * h.channels;
	}
	uint g3_start = n_g1 + n_g2;
	return uvec4(n_g1, n_g2, g3_start, g3_start + n_g3);
}

// ---------------------------------------------------------------------------
// prepare
// ---------------------------------------------------------------------------

void prepare_main() {
	uint gid = gl_GlobalInvocationID.x;
	if (h.method == 1u) {
		uint count = h.r0 * h.r1 * h.r2;
		if (gid >= count) {
			return;
		}
		uint a = gid % h.r0;
		uint b = (gid / h.r0) % h.r1;
		uint d = gid / (h.r0 * h.r1);
		uvec4 off = tucker_offsets();
		float acc = 0.0;
		if (h.nt <= 1u) {
			acc = tvol_load(off.w + a + h.r0 * (b + h.r1 * (d + h.r2 * h.channel)));
		} else {
			for (uint e = 0u; e < h.r3; ++e) {
				float ut = mix(
					tvol_load(off.w + h.t0 * h.r3 + e),
					tvol_load(off.w + h.t1 * h.r3 + e),
					h.ft
				);
				float g = tvol_load(
					off.w + h.nt * h.r3
					+ a + h.r0 * (b + h.r1 * (d + h.r2 * (e + h.r3 * h.channel)))
				);
				acc = fma(g, ut, acc);
			}
		}
		stage0.v[gid] = acc;
		return;
	}

	// TT: M2[b, z]
	uint count = h.r1 * h.nz;
	if (gid >= count) {
		return;
	}
	uint b = gid % h.r1;
	uint z = gid / h.r1;
	uvec4 off = tt_offsets();
	float acc = 0.0;
	if (h.nt <= 1u) {
		acc = tvol_load(off.z + b + h.r1 * (z + h.nz * h.channel));
	} else {
		for (uint d = 0u; d < h.r2; ++d) {
			float vt = mix(
				tvol_load(off.w + d + h.r2 * (h.t0 + h.nt * h.channel)),
				tvol_load(off.w + d + h.r2 * (h.t1 + h.nt * h.channel)),
				h.ft
			);
			acc = fma(tvol_load(off.z + b + h.r1 * (z + h.nz * d)), vt, acc);
		}
	}
	stage0.v[gid] = acc;
}

// ---------------------------------------------------------------------------
// stage_z
// ---------------------------------------------------------------------------

void stage_z_main() {
	uint gid = gl_GlobalInvocationID.x;
	if (h.method == 1u) {
		// T1[a, b, z] = sum_d Gt[a, b, d] * Uz[z, d]
		uint count = h.r0 * h.r1 * h.nz;
		if (gid >= count) {
			return;
		}
		uint a = gid % h.r0;
		uint b = (gid / h.r0) % h.r1;
		uint z = gid / (h.r0 * h.r1);
		uvec4 off = tucker_offsets();
		float acc = 0.0;
		for (uint d = 0u; d < h.r2; ++d) {
			acc = fma(
				stage0.v[a + h.r0 * (b + h.r1 * d)],
				tvol_load(off.z + z * h.r2 + d),
				acc
			);
		}
		stage1.v[gid] = acc;
		return;
	}

	// T1[a, y, z] = sum_b G2[a, y, b] * M2[b, z]
	uint count = h.r0 * h.ny * h.nz;
	if (gid >= count) {
		return;
	}
	uint a = gid % h.r0;
	uint y = (gid / h.r0) % h.ny;
	uint z = gid / (h.r0 * h.ny);
	uvec4 off = tt_offsets();
	float acc = 0.0;
	for (uint b = 0u; b < h.r1; ++b) {
		acc = fma(
			tvol_load(off.x + a + h.r0 * (y + h.ny * b)),
			stage0.v[b + h.r1 * z],
			acc
		);
	}
	stage1.v[gid] = acc;
}

// ---------------------------------------------------------------------------
// stage_y (Tucker only)
// ---------------------------------------------------------------------------

void stage_y_main() {
	// T2[a, y, z] = sum_b T1[a, b, z] * Uy[y, b]
	uint gid = gl_GlobalInvocationID.x;
	uint count = h.r0 * h.ny * h.nz;
	if (gid >= count) {
		return;
	}
	uint a = gid % h.r0;
	uint y = (gid / h.r0) % h.ny;
	uint z = gid / (h.r0 * h.ny);
	uvec4 off = tucker_offsets();
	float acc = 0.0;
	for (uint b = 0u; b < h.r1; ++b) {
		acc = fma(
			stage1.v[a + h.r0 * (b + h.r1 * z)],
			tvol_load(off.y + y * h.r1 + b),
			acc
		);
	}
	stage2.v[gid] = acc;
}

// ---------------------------------------------------------------------------
// write_out
// ---------------------------------------------------------------------------

void write_out_main() {
	uint gid = gl_GlobalInvocationID.x;
	uint count = h.nx * h.ny * h.nz;
	if (gid >= count) {
		return;
	}
	uint x = gid % h.nx;
	uint y = (gid / h.nx) % h.ny;
	uint z = gid / (h.nx * h.ny);
	float acc = 0.0;
	if (h.method == 1u) {
		uvec4 off = tucker_offsets();
		for (uint a = 0u; a < h.r0; ++a) {
			acc = fma(
				stage2.v[a + h.r0 * (y + h.ny * z)],
				tvol_load(off.x + x * h.r0 + a),
				acc
			);
		}
	} else {
		for (uint a = 0u; a < h.r0; ++a) {
			acc = fma(
				stage1.v[a + h.r0 * (y + h.ny * z)],
				tvol_load(x * h.r0 + a),
				acc
			);
		}
	}
	imageStore(out_tex, ivec3(x, y, z), vec4(acc, 0.0, 0.0, 0.0));
}
