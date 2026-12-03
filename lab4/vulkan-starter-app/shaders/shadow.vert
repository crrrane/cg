#version 450

layout(location = 0) in vec3 in_position;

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
	gl_Position = scene.light_view_projection * object.model * vec4(in_position, 1.0);
}