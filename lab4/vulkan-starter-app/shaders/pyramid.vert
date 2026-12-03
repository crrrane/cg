#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec2 out_uv;

layout(set = 0, binding = 0) uniform Scene {
	mat4 view_projection;
	mat4 light_view_projection;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	vec4 shadow;
} scene;

layout(set = 0, binding = 1) uniform Object {
	mat4 model;
	vec4 specular;
} object;

void main() {
	const vec4 world_position = object.model * vec4(in_position, 1.0);

	out_world_position = world_position.xyz;
	out_world_normal = mat3(transpose(inverse(object.model))) * in_normal;
	out_uv = in_uv;

	gl_Position = scene.view_projection * world_position;
}