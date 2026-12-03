#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {

namespace {

constexpr float pi = 3.14159265358979323846f;

float radians(float degrees) {
	return degrees * pi / 180.0f;
}

struct Vec2 {
	float x, y;
};

struct Vec3 {
	float x, y, z;
};

struct Vec4 {
	float x, y, z, w;
};

Vec3 operator-(const Vec3& a, const Vec3& b) {
	return {a.x - b.x, a.y - b.y, a.z - b.z};
}

float dot(const Vec3& a, const Vec3& b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3& a, const Vec3& b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

Vec3 normalize(const Vec3& v) {
	const float length = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
	if (length < 1e-6f) {
		return {0.0f, 0.0f, 0.0f};
	}
	return {v.x / length, v.y / length, v.z / length};
}

struct Mat4 {
	float m[16];

	static Mat4 identity() {
		Mat4 r = {};
		r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
		return r;
	}

	float& at(int row, int col) { return m[col * 4 + row]; }
	float at(int row, int col) const { return m[col * 4 + row]; }
};

Mat4 operator*(const Mat4& a, const Mat4& b) {
	Mat4 r = {};
	for (int col = 0; col < 4; ++col) {
		for (int row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.at(row, k) * b.at(k, col);
			}
			r.at(row, col) = sum;
		}
	}
	return r;
}

Mat4 translate(float x, float y, float z) {
	Mat4 r = Mat4::identity();
	r.at(0, 3) = x;
	r.at(1, 3) = y;
	r.at(2, 3) = z;
	return r;
}

Mat4 rotateX(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 r = Mat4::identity();
	r.at(1, 1) = c; r.at(1, 2) = -s;
	r.at(2, 1) = s; r.at(2, 2) = c;
	return r;
}

Mat4 rotateY(float angle) {
	const float c = std::cos(angle), s = std::sin(angle);
	Mat4 r = Mat4::identity();
	r.at(0, 0) = c;  r.at(0, 2) = s;
	r.at(2, 0) = -s; r.at(2, 2) = c;
	return r;
}

Mat4 perspective(float fovy, float aspect, float near_plane, float far_plane) {
	const float f = 1.0f / std::tan(fovy * 0.5f);
	Mat4 r = {};
	r.at(0, 0) = f / aspect;
	r.at(1, 1) = -f;
	r.at(2, 2) = far_plane / (near_plane - far_plane);
	r.at(2, 3) = near_plane * far_plane / (near_plane - far_plane);
	r.at(3, 2) = -1.0f;
	return r;
}

Mat4 lookAt(const Vec3& eye, const Vec3& center, const Vec3& up) {
	const Vec3 f = normalize(center - eye);
	const Vec3 s = normalize(cross(f, up));
	const Vec3 u = cross(s, f);

	Mat4 r = Mat4::identity();
	r.at(0, 0) = s.x;  r.at(0, 1) = s.y;  r.at(0, 2) = s.z;  r.at(0, 3) = -dot(s, eye);
	r.at(1, 0) = u.x;  r.at(1, 1) = u.y;  r.at(1, 2) = u.z;  r.at(1, 3) = -dot(u, eye);
	r.at(2, 0) = -f.x; r.at(2, 1) = -f.y; r.at(2, 2) = -f.z; r.at(2, 3) = dot(f, eye);
	return r;
}

Mat4 orthographic(float half_extent, float near_plane, float far_plane) {
	Mat4 r = {};
	r.at(0, 0) = 1.0f / half_extent;
	r.at(1, 1) = 1.0f / half_extent;
	r.at(2, 2) = -1.0f / (far_plane - near_plane);
	r.at(2, 3) = -near_plane / (far_plane - near_plane);
	r.at(3, 3) = 1.0f;
	return r;
}

struct Vertex {
	Vec3 position;
	Vec3 normal;
	Vec2 uv;
};

struct Mesh {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
};

Mesh buildPyramid() {
	const float h = 0.5f;
	const float base_y = -0.5f;
	const float apex_y = 0.7f;

	const Vec3 apex = {0.0f, apex_y, 0.0f};
	const Vec3 b0 = {-h, base_y,  h};
	const Vec3 b1 = { h, base_y,  h};
	const Vec3 b2 = { h, base_y, -h};
	const Vec3 b3 = {-h, base_y, -h};

	const Vec3 side_triangles[][3] = {
		{b0, b1, apex},
		{b1, b2, apex},
		{b2, b3, apex},
		{b3, b0, apex},
	};

	const Vec2 side_uvs[3] = {{0.0f, 1.0f}, {1.0f, 1.0f}, {0.5f, 0.0f}};

	Mesh mesh;

	for (const auto& triangle : side_triangles) {
		const Vec3 normal = normalize(cross(triangle[1] - triangle[0],
		                                    triangle[2] - triangle[0]));
		const uint32_t first = static_cast<uint32_t>(mesh.vertices.size());
		for (int i = 0; i < 3; ++i) {
			mesh.vertices.push_back({triangle[i], normal, side_uvs[i]});
		}
		mesh.indices.push_back(first);
		mesh.indices.push_back(first + 1);
		mesh.indices.push_back(first + 2);
	}

	const Vec3 base_normal = {0.0f, -1.0f, 0.0f};
	const uint32_t base_first = static_cast<uint32_t>(mesh.vertices.size());
	mesh.vertices.push_back({b0, base_normal, {0.0f, 0.0f}});
	mesh.vertices.push_back({b3, base_normal, {0.0f, 1.0f}});
	mesh.vertices.push_back({b2, base_normal, {1.0f, 1.0f}});
	mesh.vertices.push_back({b1, base_normal, {1.0f, 0.0f}});

	const uint32_t base_indices[] = {0, 1, 2, 0, 2, 3};
	for (const uint32_t index : base_indices) {
		mesh.indices.push_back(base_first + index);
	}

	return mesh;
}

Mesh buildFloor() {
	const float h = 6.0f;
	const float y = -1.0f;
	const float tiles = 6.0f;

	const Vec3 normal = {0.0f, 1.0f, 0.0f};

	Mesh mesh;
	mesh.vertices.push_back({{-h, y, -h}, normal, {0.0f, 0.0f}});
	mesh.vertices.push_back({{-h, y,  h}, normal, {0.0f, tiles}});
	mesh.vertices.push_back({{ h, y,  h}, normal, {tiles, tiles}});
	mesh.vertices.push_back({{ h, y, -h}, normal, {tiles, 0.0f}});

	const uint32_t indices[] = {0, 1, 2, 0, 2, 3};
	for (const uint32_t index : indices) {
		mesh.indices.push_back(index);
	}

	return mesh;
}

constexpr uint32_t pyramid_count = 3;
constexpr uint32_t object_count = pyramid_count + 1;
constexpr uint32_t shadow_map_size = 2048;
constexpr VkFormat shadow_format = VK_FORMAT_D32_SFLOAT;
constexpr float shadow_distance = 12.0f;
constexpr float shadow_near = 0.1f;
constexpr float shadow_far = 30.0f;
constexpr VkDeviceSize object_stride = 256;
constexpr const char* texture_path = TEXTURES_DIR "/pyramid.jpg";

struct SceneUniforms {
	Mat4 view_projection;
	Mat4 light_view_projection;
	Vec4 camera_position;
	Vec4 light_direction;
	Vec4 light_color;
	Vec4 ambient;
	Vec4 shadow;
};

struct ObjectUniforms {
	Mat4 model;
	Vec4 specular;
};

static_assert(sizeof(ObjectUniforms) <= object_stride);

VkShaderModule vertex_shader = VK_NULL_HANDLE;
VkShaderModule fragment_shader = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkShaderModule shadow_vertex_shader = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;

VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_allocation = VK_NULL_HANDLE;
VkImageView shadow_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_buffer_allocation = VK_NULL_HANDLE;
VkDeviceSize vertex_buffer_size = 0;
uint32_t vertex_count = 0;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_buffer_allocation = VK_NULL_HANDLE;
VkDeviceSize index_buffer_size = 0;
uint32_t index_count = 0;
uint32_t pyramid_index_count = 0;
uint32_t floor_index_count = 0;

VkBuffer vertex_staging_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_staging_allocation = VK_NULL_HANDLE;
VkBuffer index_staging_buffer = VK_NULL_HANDLE;
VmaAllocation index_staging_allocation = VK_NULL_HANDLE;
VkBuffer texture_staging_buffer = VK_NULL_HANDLE;
VmaAllocation texture_staging_allocation = VK_NULL_HANDLE;

VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_allocation = VK_NULL_HANDLE;
VkImageView texture_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
uint32_t texture_width = 0;
uint32_t texture_height = 0;

bool uploads_pending = true;

VkBuffer scene_buffer = VK_NULL_HANDLE;
VmaAllocation scene_buffer_allocation = VK_NULL_HANDLE;
void* scene_buffer_mapped = nullptr;

VkBuffer object_buffer = VK_NULL_HANDLE;
VmaAllocation object_buffer_allocation = VK_NULL_HANDLE;
void* object_buffer_mapped = nullptr;

SceneUniforms scene_uniforms;
ObjectUniforms object_uniforms[object_count];

bool rotating = true;
float rotation_angle = 0.0f;
double previous_time = 0.0;

float camera_position[3] = {0.0f, 0.0f, 4.0f};
float camera_yaw = 0.0f;
float camera_pitch = 0.0f;
float camera_fov = 60.0f;

float light_direction[3] = {-0.4f, -0.7f, -0.6f};
float light_color[3] = {1.0f, 1.0f, 1.0f};
float light_intensity = 1.0f;
float ambient_color[3] = {0.1f, 0.1f, 0.12f};

float shadow_extent = 6.0f;
float shadow_bias = 0.003f;

float material_specular[3] = {0.5f, 0.5f, 0.5f};
float material_shininess = 32.0f;

VkShaderModule loadShaderModule(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const size_t size = static_cast<size_t>(file.tellg());
	if (size == 0 || size % 4 != 0) {
		std::cerr << "Invalid SPIR-V file size: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	std::vector<uint32_t> code(size / 4);
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr,
	                         &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	return module;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible,
                  VkBuffer& buffer, VmaAllocation& allocation, void** mapped = nullptr) {
	auto& context = graphics::internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (host_visible) {
		allocation_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		                        VMA_ALLOCATION_CREATE_MAPPED_BIT;
	}

	VmaAllocationInfo allocation_result = {};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, &allocation_result) != VK_SUCCESS) {
		return false;
	}

	if (mapped) {
		*mapped = allocation_result.pMappedData;
	}

	return true;
}

bool createStagingBuffer(const void* data, VkDeviceSize size, VkBuffer& buffer,
                         VmaAllocation& allocation) {
	void* mapped = nullptr;
	if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, buffer, allocation,
	                  &mapped)) {
		return false;
	}

	std::memcpy(mapped, data, size);
	vmaFlushAllocation(graphics::internal::context.allocator, allocation, 0, VK_WHOLE_SIZE);

	return true;
}

bool createMeshBuffers() {
	Mesh mesh = buildPyramid();
	pyramid_index_count = static_cast<uint32_t>(mesh.indices.size());

	const Mesh floor = buildFloor();
	const uint32_t floor_base_vertex = static_cast<uint32_t>(mesh.vertices.size());
	mesh.vertices.insert(mesh.vertices.end(), floor.vertices.begin(), floor.vertices.end());
	for (const uint32_t index : floor.indices) {
		mesh.indices.push_back(floor_base_vertex + index);
	}
	floor_index_count = static_cast<uint32_t>(floor.indices.size());

	vertex_count = static_cast<uint32_t>(mesh.vertices.size());
	index_count = static_cast<uint32_t>(mesh.indices.size());
	vertex_buffer_size = sizeof(Vertex) * mesh.vertices.size();
	index_buffer_size = sizeof(uint32_t) * mesh.indices.size();

	if (!createStagingBuffer(mesh.vertices.data(), vertex_buffer_size,
	                         vertex_staging_buffer, vertex_staging_allocation) ||
	    !createStagingBuffer(mesh.indices.data(), index_buffer_size,
	                         index_staging_buffer, index_staging_allocation)) {
		std::cerr << "Failed to create mesh staging buffers\n";
		return false;
	}

	if (!createBuffer(vertex_buffer_size,
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                  false, vertex_buffer, vertex_buffer_allocation)) {
		std::cerr << "Failed to create vertex buffer\n";
		return false;
	}

	if (!createBuffer(index_buffer_size,
	                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                  false, index_buffer, index_buffer_allocation)) {
		std::cerr << "Failed to create index buffer\n";
		return false;
	}

	return true;
}

bool createTexture() {
	auto& context = graphics::internal::context;

	int width = 0, height = 0, channels = 0;
	stbi_uc* pixels = stbi_load(texture_path, &width, &height, &channels, STBI_rgb_alpha);
	if (!pixels) {
		std::cerr << "Failed to load texture: " << texture_path << " ("
		          << stbi_failure_reason() << ")\n";
		return false;
	}

	texture_width = static_cast<uint32_t>(width);
	texture_height = static_cast<uint32_t>(height);
	const VkDeviceSize size = static_cast<VkDeviceSize>(width) * height * 4;

	const bool staged = createStagingBuffer(pixels, size, texture_staging_buffer,
	                                        texture_staging_allocation);
	stbi_image_free(pixels);
	if (!staged) {
		std::cerr << "Failed to create texture staging buffer\n";
		return false;
	}

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = {texture_width, texture_height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info, &texture_image,
	                   &texture_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create texture image\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	if (vkCreateImageView(context.device, &view_info, nullptr, &texture_view) != VK_SUCCESS) {
		std::cerr << "Failed to create texture image view\n";
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_FALSE,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
		.unnormalizedCoordinates = VK_FALSE,
	};

	if (vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create texture sampler\n";
		return false;
	}

	return true;
}

bool createShadowMap() {
	auto& context = graphics::internal::context;

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = {shadow_map_size, shadow_map_size, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info, &shadow_image,
	                   &shadow_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image view\n";
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
		.unnormalizedCoordinates = VK_FALSE,
	};

	if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map sampler\n";
		return false;
	}

	return true;
}

void drawObjects(VkCommandBuffer cmd) {
	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(cmd, index_buffer, 0, VK_INDEX_TYPE_UINT32);

	for (uint32_t i = 0; i < object_count; ++i) {
		const uint32_t dynamic_offset = static_cast<uint32_t>(i * object_stride);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &descriptor_set, 1, &dynamic_offset);
		if (i < pyramid_count) {
			vkCmdDrawIndexed(cmd, pyramid_index_count, 1, 0, 0, 0);
		} else {
			vkCmdDrawIndexed(cmd, floor_index_count, 1, pyramid_index_count, 0, 0);
		}
	}
}

void recordUploads(VkCommandBuffer cmd) {
	const VkBufferCopy vertex_region = {.srcOffset = 0, .dstOffset = 0, .size = vertex_buffer_size};
	vkCmdCopyBuffer(cmd, vertex_staging_buffer, vertex_buffer, 1, &vertex_region);

	const VkBufferCopy index_region = {.srcOffset = 0, .dstOffset = 0, .size = index_buffer_size};
	vkCmdCopyBuffer(cmd, index_staging_buffer, index_buffer, 1, &index_region);

	const VkMemoryBarrier buffer_barrier = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
	};

	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
	                     0, 1, &buffer_barrier, 0, nullptr, 0, nullptr);

	const VkImageSubresourceRange range = {
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.baseMipLevel = 0,
		.levelCount = 1,
		.baseArrayLayer = 0,
		.layerCount = 1,
	};

	const VkImageMemoryBarrier to_transfer = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture_image,
		.subresourceRange = range,
	};

	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &to_transfer);

	const VkBufferImageCopy image_region = {
		.bufferOffset = 0,
		.bufferRowLength = 0,
		.bufferImageHeight = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageOffset = {0, 0, 0},
		.imageExtent = {texture_width, texture_height, 1},
	};

	vkCmdCopyBufferToImage(cmd, texture_staging_buffer, texture_image,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &image_region);

	const VkImageMemoryBarrier to_shader = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture_image,
		.subresourceRange = range,
	};

	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &to_shader);

	uploads_pending = false;
}

bool createUniformBuffers() {
	if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true,
	                  scene_buffer, scene_buffer_allocation, &scene_buffer_mapped)) {
		std::cerr << "Failed to create scene uniform buffer\n";
		return false;
	}

	if (!createBuffer(object_stride * object_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true,
	                  object_buffer, object_buffer_allocation, &object_buffer_mapped)) {
		std::cerr << "Failed to create object uniform buffer\n";
		return false;
	}

	return true;
}

bool createDescriptors() {
	auto& context = graphics::internal::context;

	const VkDescriptorSetLayoutBinding layout_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(layout_bindings) / sizeof(layout_bindings[0]),
		.pBindings = layout_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1},
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1},
		{.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 2},
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = sizeof(pool_sizes) / sizeof(pool_sizes[0]),
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate_info,
	                             &descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo scene_info = {
		.buffer = scene_buffer,
		.offset = 0,
		.range = sizeof(SceneUniforms),
	};

	const VkDescriptorBufferInfo object_info = {
		.buffer = object_buffer,
		.offset = 0,
		.range = sizeof(ObjectUniforms),
	};

	const VkDescriptorImageInfo image_info = {
		.sampler = texture_sampler,
		.imageView = texture_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};

	const VkDescriptorImageInfo shadow_info = {
		.sampler = shadow_sampler,
		.imageView = shadow_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	};

	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &scene_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &object_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 2,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &image_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 3,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &shadow_info,
		},
	};

	vkUpdateDescriptorSets(context.device, sizeof(writes) / sizeof(writes[0]), writes, 0, nullptr);

	return true;
}

bool createPipeline() {
	auto& context = graphics::internal::context;

	vertex_shader = loadShaderModule(SHADERS_DIR "/pyramid.vert.spv");
	fragment_shader = loadShaderModule(SHADERS_DIR "/pyramid.frag.spv");
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};

	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = sizeof(attributes) / sizeof(attributes[0]),
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = sizeof(stages) / sizeof(stages[0]),
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
	                              nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline\n";
		return false;
	}

	return true;
}

bool createShadowPipeline() {
	auto& context = graphics::internal::context;

	shadow_vertex_shader = loadShaderModule(SHADERS_DIR "/shadow.vert.spv");
	if (shadow_vertex_shader == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = shadow_vertex_shader,
		.pName = "main",
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attribute = {
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, position),
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &attribute,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 0,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineRenderingCreateInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering_info,
		.stageCount = 1,
		.pStages = &stage,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = VK_NULL_HANDLE,
	};

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
	                              nullptr, &shadow_pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline\n";
		return false;
	}

	return true;
}

}

bool initialize() {
	if (!createMeshBuffers()) {
		return false;
	}

	if (!createTexture()) {
		return false;
	}

	if (!createShadowMap()) {
		return false;
	}

	if (!createUniformBuffers()) {
		return false;
	}

	if (!createDescriptors()) {
		return false;
	}

	if (!createPipeline()) {
		return false;
	}

	if (!createShadowPipeline()) {
		return false;
	}

	scene_uniforms = {};
	scene_uniforms.view_projection = Mat4::identity();

	for (ObjectUniforms& object : object_uniforms) {
		object = {};
		object.model = Mat4::identity();
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, shadow_vertex_shader, nullptr);

	vkDestroySampler(context.device, shadow_sampler, nullptr);
	vkDestroyImageView(context.device, shadow_view, nullptr);
	vmaDestroyImage(context.allocator, shadow_image, shadow_allocation);

	vkDestroySampler(context.device, texture_sampler, nullptr);
	vkDestroyImageView(context.device, texture_view, nullptr);
	vmaDestroyImage(context.allocator, texture_image, texture_allocation);

	vmaDestroyBuffer(context.allocator, texture_staging_buffer, texture_staging_allocation);
	vmaDestroyBuffer(context.allocator, index_staging_buffer, index_staging_allocation);
	vmaDestroyBuffer(context.allocator, vertex_staging_buffer, vertex_staging_allocation);

	vmaDestroyBuffer(context.allocator, object_buffer, object_buffer_allocation);
	vmaDestroyBuffer(context.allocator, scene_buffer, scene_buffer_allocation);
	vmaDestroyBuffer(context.allocator, index_buffer, index_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_buffer_allocation);
}

void update(double time) {
	auto& context = graphics::internal::context;

	const float dt = static_cast<float>(time - previous_time);
	previous_time = time;

	if (rotating) {
		rotation_angle += dt * 0.8f;
	}

	ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 4: Shadow mapping");
	ImGui::Text("Variant 6: square pyramid");
	ImGui::Text("Vertices: %u, indices: %u (%u triangles)", vertex_count, index_count,
	            index_count / 3);
	ImGui::Text("Objects: %u", object_count);
	ImGui::Text("Texture: %s (%ux%u)", texture_path, texture_width, texture_height);
	ImGui::Checkbox("Rotate", &rotating);
	ImGui::Text("%.1f FPS", ImGui::GetIO().Framerate);

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", camera_position, 0.05f);
		ImGui::SliderFloat("Yaw", &camera_yaw, -180.0f, 180.0f, "%.1f deg");
		ImGui::SliderFloat("Pitch", &camera_pitch, -89.0f, 89.0f, "%.1f deg");
		ImGui::SliderFloat("FOV", &camera_fov, 20.0f, 120.0f, "%.1f deg");
	}

	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Direction", light_direction, 0.01f, -1.0f, 1.0f);
		ImGui::ColorEdit3("Light color", light_color);
		ImGui::SliderFloat("Intensity", &light_intensity, 0.0f, 5.0f);
		ImGui::ColorEdit3("Ambient", ambient_color);
	}

	if (ImGui::CollapsingHeader("Shadow", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Ortho half-size", &shadow_extent, 1.0f, 20.0f);
		ImGui::Text("Covered area: %.1f x %.1f", shadow_extent * 2.0f, shadow_extent * 2.0f);
		ImGui::SliderFloat("Depth bias", &shadow_bias, 0.0f, 0.02f, "%.4f");
	}

	if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Specular color", material_specular);
		ImGui::SliderFloat("Shininess", &material_shininess, 1.0f, 256.0f);
	}

	ImGui::End();

	const float aspect = static_cast<float>(context.swapchain_extent.width) /
	                     static_cast<float>(context.swapchain_extent.height);

	const Mat4 view = rotateX(-radians(camera_pitch)) * rotateY(-radians(camera_yaw)) *
	                  translate(-camera_position[0], -camera_position[1], -camera_position[2]);
	const Mat4 projection = perspective(radians(camera_fov), aspect, 0.1f, 100.0f);

	Vec3 direction = normalize({light_direction[0], light_direction[1], light_direction[2]});
	if (direction.x == 0.0f && direction.y == 0.0f && direction.z == 0.0f) {
		direction = {0.0f, -1.0f, 0.0f};
	}

	const Vec3 light_eye = {-direction.x * shadow_distance, -direction.y * shadow_distance,
	                        -direction.z * shadow_distance};
	const Vec3 light_up = std::fabs(direction.y) > 0.99f ? Vec3{0.0f, 0.0f, 1.0f}
	                                                     : Vec3{0.0f, 1.0f, 0.0f};
	const Mat4 light_view = lookAt(light_eye, {0.0f, 0.0f, 0.0f}, light_up);
	const Mat4 light_projection = orthographic(shadow_extent, shadow_near, shadow_far);

	scene_uniforms.view_projection = projection * view;
	scene_uniforms.light_view_projection = light_projection * light_view;
	scene_uniforms.shadow = {shadow_bias, 0.0f, 0.0f, 0.0f};
	scene_uniforms.camera_position = {camera_position[0], camera_position[1], camera_position[2], 1.0f};
	scene_uniforms.light_direction = {direction.x, direction.y, direction.z, 0.0f};
	scene_uniforms.light_color = {light_color[0], light_color[1], light_color[2], light_intensity};
	scene_uniforms.ambient = {ambient_color[0], ambient_color[1], ambient_color[2], 1.0f};

	for (uint32_t i = 0; i < pyramid_count; ++i) {
		const float x = (static_cast<float>(i) - 1.0f) * 1.4f;
		const float phase = static_cast<float>(i) * 1.0f;

		object_uniforms[i].model = translate(x, 0.0f, 0.0f) * rotateX(0.35f) *
		                           rotateY(rotation_angle + phase);
		object_uniforms[i].specular = {material_specular[0], material_specular[1],
		                               material_specular[2], material_shininess};
	}

	object_uniforms[pyramid_count].model = Mat4::identity();
	object_uniforms[pyramid_count].specular = {0.1f, 0.1f, 0.1f, 8.0f};
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	const VkCommandBuffer cmd = fd.command_buffer;

	std::memcpy(scene_buffer_mapped, &scene_uniforms, sizeof(SceneUniforms));
	vmaFlushAllocation(context.allocator, scene_buffer_allocation, 0, VK_WHOLE_SIZE);

	for (uint32_t i = 0; i < object_count; ++i) {
		std::memcpy(static_cast<uint8_t*>(object_buffer_mapped) + i * object_stride,
		            &object_uniforms[i], sizeof(ObjectUniforms));
	}
	vmaFlushAllocation(context.allocator, object_buffer_allocation, 0, VK_WHOLE_SIZE);

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(cmd, &begin_info);

	if (uploads_pending) {
		recordUploads(cmd);
	}

	const VkImageSubresourceRange shadow_range = {
		.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
		.baseMipLevel = 0,
		.levelCount = 1,
		.baseArrayLayer = 0,
		.layerCount = 1,
	};

	const VkImageMemoryBarrier shadow_to_attachment = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = shadow_range,
	};

	vkCmdPipelineBarrier(cmd,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
	                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &shadow_to_attachment);

	const VkRenderingAttachmentInfo shadow_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = { .depthStencil = { .depth = 1.0f, .stencil = 0 } },
	};

	const VkRenderingInfo shadow_rendering_info = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { .offset = {0, 0}, .extent = {shadow_map_size, shadow_map_size} },
		.layerCount = 1,
		.pDepthAttachment = &shadow_attachment,
	};

	vkCmdBeginRendering(cmd, &shadow_rendering_info);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

	const VkViewport shadow_viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(shadow_map_size),
		.height = static_cast<float>(shadow_map_size),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(cmd, 0, 1, &shadow_viewport);

	const VkRect2D shadow_scissor = { .offset = {0, 0}, .extent = {shadow_map_size, shadow_map_size} };
	vkCmdSetScissor(cmd, 0, 1, &shadow_scissor);

	drawObjects(cmd);

	vkCmdEndRendering(cmd);

	const VkImageMemoryBarrier shadow_to_shader = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = shadow_range,
	};

	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &shadow_to_shader);

	const VkClearValue clear_values[] = {
		{ .color = { .float32 = {0.08f, 0.08f, 0.10f, 1.0f} } },
		{ .depthStencil = { .depth = 1.0f, .stencil = 0 } },
	};

	const VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = {0, 0}, .extent = context.swapchain_extent },
		.clearValueCount = sizeof(clear_values) / sizeof(clear_values[0]),
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(cmd, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(cmd, 0, 1, &viewport);

	const VkRect2D scissor = { .offset = {0, 0}, .extent = context.swapchain_extent };
	vkCmdSetScissor(cmd, 0, 1, &scissor);

	drawObjects(cmd);

	vkCmdEndRenderPass(cmd);

	vkEndCommandBuffer(cmd);
}

} // namespace application