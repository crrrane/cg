#version 450

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform Scene {
	mat4 view_projection;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
} scene;

layout(set = 0, binding = 1) uniform Object {
	mat4 model;
	vec4 specular;
} object;

layout(set = 0, binding = 2) uniform sampler2D albedo_texture;

void main() {
	const vec3 normal = normalize(in_world_normal);
	const vec3 to_light = normalize(-scene.light_direction.xyz);
	const vec3 to_camera = normalize(scene.camera_position.xyz - in_world_position);
	const vec3 half_vector = normalize(to_light + to_camera);

	const vec3 albedo = texture(albedo_texture, in_uv).rgb;

	const float diffuse = max(dot(normal, to_light), 0.0);
	float specular = 0.0;
	if (diffuse > 0.0) {
		specular = pow(max(dot(normal, half_vector), 0.0), object.specular.w);
	}

	const vec3 radiance = scene.light_color.rgb * scene.light_color.w;

	const vec3 color = albedo * scene.ambient.rgb +
	                   (albedo * diffuse + object.specular.rgb * specular) * radiance;

	out_color = vec4(color, 1.0);
}