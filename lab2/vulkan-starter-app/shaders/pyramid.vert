#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_world_normal;

layout(set = 0, binding = 0) uniform Scene {
	mat4 model;
	mat4 view_projection;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	vec4 albedo;
	vec4 specular;
} scene;

void main() {
	const vec4 world_position = scene.model * vec4(in_position, 1.0);

	out_world_position = world_position.xyz;
	out_world_normal = mat3(transpose(inverse(scene.model))) * in_normal;

	gl_Position = scene.view_projection * world_position;
}