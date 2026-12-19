shader_type canvas_item;
render_mode unshaded;

// Volume raymarcher used by the Dense vs Streaming Cache demo. The texture is
// either a dense ImageTexture3D (CPU decompressed) or the R32Float Texture3D
// produced by the GPU compute cache. Both are sampled with hardware trilinear
// filtering, so the two panels differ only in how the frame got into VRAM.

uniform sampler3D volume : filter_linear, repeat_disable;
uniform vec3 box_min = vec3(-1.0);
uniform vec3 box_max = vec3(1.0);
uniform int steps = 96;
uniform float density_scale = 2.4;
uniform float aspect = 1.0;
uniform vec4 smoke_color : source_color = vec4(1.0, 0.72, 0.42, 1.0);
uniform vec4 highlight_color : source_color = vec4(0.80, 0.90, 1.0, 1.0);

vec2 intersect_box(vec3 ro, vec3 rd) {
	vec3 inv = 1.0 / rd;
	vec3 t0 = (box_min - ro) * inv;
	vec3 t1 = (box_max - ro) * inv;
	vec3 tmin = min(t0, t1);
	vec3 tmax = max(t0, t1);
	float enter = max(max(tmin.x, tmin.y), tmin.z);
	float exit = min(min(tmax.x, tmax.y), tmax.z);
	return vec2(enter, exit);
}

float density(vec3 p) {
	vec3 uvw = (p - box_min) / (box_max - box_min);
	if (any(lessThan(uvw, vec3(0.0))) || any(greaterThan(uvw, vec3(1.0)))) {
		return 0.0;
	}
	return max(texture(volume, uvw).r, 0.0);
}

void fragment() {
	vec2 uv = UV * 2.0 - 1.0;
	vec3 ro = vec3(0.0, 0.0, -2.45);
	vec3 rd = normalize(vec3(uv.x * aspect, -uv.y, 1.45));

	vec3 background = mix(vec3(0.025, 0.032, 0.045), vec3(0.055, 0.065, 0.09), UV.y);
	vec2 hit = intersect_box(ro, rd);
	vec3 color = background;
	if (hit.x < hit.y) {
		float t = max(hit.x, 0.0);
		float dt = (hit.y - t) / float(steps);
		float transmittance = 1.0;
		vec3 radiance = vec3(0.0);
		for (int i = 0; i < steps; ++i) {
			vec3 p = ro + rd * (t + dt * 0.5);
			float d = density(p);
			float alpha = clamp(d * density_scale * dt, 0.0, 1.0);
			vec3 c = mix(smoke_color.rgb, highlight_color.rgb, clamp(d * 1.8, 0.0, 1.0));
			radiance += c * alpha * transmittance;
			transmittance *= 1.0 - alpha;
			if (transmittance < 0.01) {
				break;
			}
			t += dt;
		}
		color = background * transmittance + radiance;
	}
	// Soft vignette.
	float vignette = 1.0 - 0.35 * length(UV - vec2(0.5));
	COLOR = vec4(color * vignette, 1.0);
}
