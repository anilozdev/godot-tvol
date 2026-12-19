shader_type spatial;
render_mode unshaded, cull_front, depth_draw_never, blend_mix;

// Volumetric raymarcher for the 3D demo. The same shader samples either:
//  - the single-frame Texture3DRD produced by TvolStreamingCache, or
//  - a dense 4D baseline stored as frames stacked along z in one ImageTexture3D.
// Both paths use hardware trilinear filtering.

uniform sampler3D volume : filter_linear, repeat_disable;
uniform bool dense_stacked = false;
uniform int nz = 1;
uniform int frames = 1;
uniform float frame_time = 0.0;
uniform int steps = 112;
uniform float density_scale = 0.85;
uniform vec3 box_min = vec3(-1.0);
uniform vec3 box_max = vec3(1.0);
uniform vec3 light_dir = vec3(-0.45, 0.75, 0.35);
uniform vec4 smoke_color : source_color = vec4(1.0, 0.38, 0.11, 1.0);
uniform vec4 highlight_color : source_color = vec4(0.48, 0.66, 1.0, 1.0);

varying vec3 v_world_pos;

vec2 intersect_box(vec3 ro, vec3 rd) {
	vec3 inv = 1.0 / rd;
	vec3 t0 = (box_min - ro) * inv;
	vec3 t1 = (box_max - ro) * inv;
	vec3 tmin = min(t0, t1);
	vec3 tmax = max(t0, t1);
	return vec2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

float sample_density(vec3 uvw) {
	uvw = clamp(uvw, vec3(0.0), vec3(1.0));
	if (!dense_stacked) {
		return max(texture(volume, uvw).r, 0.0);
	}
	float t = clamp(frame_time, 0.0, float(frames - 1));
	float t0 = floor(t);
	float t1 = min(t0 + 1.0, float(frames - 1));
	float ft = t - t0;
	// Stay half a texel inside each frame so hardware trilinear filtering never
	// blends the last slice of one frame with the first slice of the next.
	float z = clamp(uvw.z, 0.5 / float(nz), 1.0 - 0.5 / float(nz));
	float a = max(texture(volume, vec3(uvw.xy, (t0 + z) / float(frames))).r, 0.0);
	float b = max(texture(volume, vec3(uvw.xy, (t1 + z) / float(frames))).r, 0.0);
	return mix(a, b, ft);
}

void vertex() {
	v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec3 ro = INV_VIEW_MATRIX[3].xyz;
	vec3 rd = normalize(v_world_pos - ro);
	vec2 hit = intersect_box(ro, rd);
	if (hit.x >= hit.y) {
		discard;
	}

	float t = max(hit.x, 0.0);
	float dt = (hit.y - t) / float(steps);
	float transmittance = 1.0;
	vec3 radiance = vec3(0.0);
	vec3 to_light = normalize(light_dir);

	for (int i = 0; i < steps; ++i) {
		vec3 p = ro + rd * (t + dt * 0.5);
		vec3 uvw = (p - box_min) / (box_max - box_min);
		float d = sample_density(uvw);
		if (d > 0.0005) {
			// Cheap directional shadowing and a gradient-ish normal from two
			// extra samples. This is enough to reveal the plume's inner folds.
			float ahead = sample_density(uvw + to_light * 0.045);
			float behind = sample_density(uvw - to_light * 0.035);
			float lit = clamp(exp(-max(ahead - d, 0.0) * 5.5) + (d - behind) * 1.5, 0.16, 1.0);
			float shaped = smoothstep(0.025, 0.48, d);

			vec3 color = mix(vec3(0.20, 0.035, 0.006), smoke_color.rgb, smoothstep(0.0, 0.42, shaped));
			color = mix(color, highlight_color.rgb, smoothstep(0.58, 1.0, shaped));
			color *= 0.26 + 0.74 * lit;
			// Warm ember near the bottom, cool haze near the top.
			color += vec3(0.16, 0.035, 0.0) * (1.0 - uvw.z);
			color += vec3(0.006, 0.024, 0.055) * uvw.z;

			float alpha = clamp(1.0 - exp(-shaped * density_scale * dt), 0.0, 1.0);
			radiance += color * alpha * transmittance;
			transmittance *= 1.0 - alpha;
			if (transmittance < 0.01) {
				break;
			}
		}
		t += dt;
	}

	float alpha = 1.0 - transmittance;
	if (alpha < 0.002) {
		discard;
	}
	ALBEDO = radiance / max(alpha, 0.002);
	ALPHA = alpha;
}
