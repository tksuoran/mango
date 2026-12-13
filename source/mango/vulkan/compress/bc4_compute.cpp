/*
    BC4, BC5 and BC3. One idea, three widths.

    BC3 is DXT5: an S3 color block sitting next to an 8-byte alpha block.
    BC4 and BC5 arrived with Direct3D 10. BC5 is what ATI had already been
    selling as 3Dc for normal maps, two channels that do not know about
    each other. Each channel is the BC4 trick. Two endpoints, six 3-bit
    indices, and a flip in the endpoint order that means either six
    interpolated steps or four steps plus the explicit values 0 and 1.
    That second mode is how a channel with a real 0 and a real 1 survives.

    These shaders are original, same family as the BC1 kernel. Not stb_dxt,
    not Betsy. BC4 is a min/max fit with a small bias refine. BC5 runs it
    on R and then on G. BC3 is the BC1 color fit plus a BC4 alpha.

    Rewritten as Vulkan compute for the mango compressor.
*/

#include "bc4_compute.hpp"
#include "block_image.hpp"

#include <algorithm>
#include <cstring>
#include <functional>

#include <mango/core/core.hpp>
#include <mango/image/block_kernels.hpp>
#include <mango/image/compression.hpp>
#include <mango/vulkan/compiler.hpp>

using namespace mango;
using namespace mango::image;
using namespace mango::vulkan;

namespace mango::vulkan
{
namespace
{

    static std::string makeKernelSource(const BlockKernel& kernel)
    {
        return std::string(kernel.interface_glsl) + std::string(kernel.body_glsl);
    }

    struct PushConstants
    {
        u32 width;
        u32 height;
        u32 blocksX;
        u32 channel;
        u32 refinements;
        u32 _pad0;
        u32 _pad1;
        u32 _pad2;
    };

} // namespace

    Bc4ComputeAvailability queryBc4Compute(VkPhysicalDevice)
    {
        return { true, "BC4/BC5/BC3 compute available" };
    }

    Bc4Compute::~Bc4Compute()
    {
        destroy();
    }

    void Bc4Compute::destroy()
    {
        if (m_device == VK_NULL_HANDLE)
            return;
        if (m_desc_pool) vkDestroyDescriptorPool(m_device, m_desc_pool, nullptr);
        if (m_sampler) vkDestroySampler(m_device, m_sampler, nullptr);
        if (m_pipeline_bc4) vkDestroyPipeline(m_device, m_pipeline_bc4, nullptr);
        if (m_pipeline_bc5) vkDestroyPipeline(m_device, m_pipeline_bc5, nullptr);
        if (m_pipeline_bc3) vkDestroyPipeline(m_device, m_pipeline_bc3, nullptr);
        if (m_pipeline_layout) vkDestroyPipelineLayout(m_device, m_pipeline_layout, nullptr);
        if (m_set_layout) vkDestroyDescriptorSetLayout(m_device, m_set_layout, nullptr);
        if (m_shader_bc4) vkDestroyShaderModule(m_device, m_shader_bc4, nullptr);
        if (m_shader_bc5) vkDestroyShaderModule(m_device, m_shader_bc5, nullptr);
        if (m_shader_bc3) vkDestroyShaderModule(m_device, m_shader_bc3, nullptr);
        m_desc_pool = VK_NULL_HANDLE;
        m_sampler = VK_NULL_HANDLE;
        m_pipeline_bc4 = m_pipeline_bc5 = m_pipeline_bc3 = VK_NULL_HANDLE;
        m_pipeline_layout = VK_NULL_HANDLE;
        m_set_layout = VK_NULL_HANDLE;
        m_shader_bc4 = m_shader_bc5 = m_shader_bc3 = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
        m_physical = VK_NULL_HANDLE;
    }

    bool Bc4Compute::create(VkPhysicalDevice physical, VkDevice device,
                            std::string& error)
    {
        destroy();
        m_physical = physical;
        m_device = device;

        VkDescriptorSetLayoutBinding bindings[2] = {
            { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        };
        VkDescriptorSetLayoutCreateInfo setInfo { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
        if (vkCreateDescriptorSetLayout(m_device, &setInfo, nullptr, &m_set_layout) != VK_SUCCESS)
        {
            error = "BC4 compute: set layout failed";
            destroy();
            return false;
        }

        VkPushConstantRange push { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConstants) };
        VkPipelineLayoutCreateInfo plInfo { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &m_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push };
        if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipeline_layout) != VK_SUCCESS)
        {
            error = "BC4 compute: pipeline layout failed";
            destroy();
            return false;
        }

        Compiler compiler;
        auto makePipe = [&](const std::string& src, VkShaderModule& mod, VkPipeline& pipe, const char* name) -> bool
        {
            Shader shader = compiler.compile(src, ShaderStage::Compute);
            if (!shader)
            {
                error = std::string(name) + " compile failed:\n" + shader.log;
                return false;
            }
            mod = Compiler::createShaderModule(m_device, shader);
            VkComputePipelineCreateInfo info {
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main" },
                .layout = m_pipeline_layout,
            };
            if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &info, nullptr, &pipe) != VK_SUCCESS)
            {
                error = std::string(name) + " pipeline failed";
                return false;
            }
            return true;
        };

        if (!makePipe(makeKernelSource(getBc4Kernel()), m_shader_bc4, m_pipeline_bc4, "BC4") ||
            !makePipe(makeKernelSource(getBc5Kernel()), m_shader_bc5, m_pipeline_bc5, "BC5") ||
            !makePipe(makeKernelSource(getBc3Kernel()), m_shader_bc3, m_pipeline_bc3, "BC3"))
        {
            destroy();
            return false;
        }

        VkDescriptorPoolSize poolSizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32 },
        };
        VkDescriptorPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 32, .poolSizeCount = 2, .pPoolSizes = poolSizes,
        };
        if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_desc_pool) != VK_SUCCESS)
        {
            error = "BC4 compute: descriptor pool failed";
            destroy();
            return false;
        }

        VkSamplerCreateInfo samplerInfo {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .maxLod = 1.0f,
        };
        if (vkCreateSampler(m_device, &samplerInfo, nullptr, &m_sampler) != VK_SUCCESS)
        {
            error = "BC4 compute: sampler failed";
            destroy();
            return false;
        }

        return true;
    }

    Bc4ComputeEncodeResult Bc4Compute::record(
        Bc4Mode mode,
        VkImageView src_view,
        u32 width, u32 height,
        int channel, int effort,
        BlockBatch& batch)
    {
        Bc4ComputeEncodeResult result;
        if (!ready())
        {
            result.error = "BC4 family compute not initialized";
            return result;
        }

        VkPipeline pipeline = m_pipeline_bc4;
        if (mode == Bc4Mode::BC5)
        {
            pipeline = m_pipeline_bc5;
        }
        else if (mode == Bc4Mode::BC3)
        {
            pipeline = m_pipeline_bc3;
        }

        const u32 blocksX = (width + 3u) / 4u;
        const u32 blocksY = (height + 3u) / 4u;

        VkCommandBuffer cmd = batch.cmd;
        VkDescriptorSet descSet = batch.allocate(m_desc_pool, m_set_layout);
        if (!descSet)
        {
            result.error = "compress: descriptor allocation failed";
            return result;
        }

        VkDescriptorImageInfo imageInfo { .sampler = m_sampler, .imageView = src_view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const VkDescriptorBufferInfo& bufferInfo = batch.output;
        VkWriteDescriptorSet writes[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &imageInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bufferInfo },
        };
        vkUpdateDescriptorSets(m_device, 2, writes, 0, nullptr);

        PushConstants push {
            .width = width, .height = height, .blocksX = blocksX,
            .channel = u32(std::clamp(channel, 0, 3)),
            .refinements = u32(std::max(0, effort)),
        };

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline_layout, 0, 1, &descSet, 0, nullptr);
        vkCmdPushConstants(cmd, m_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (blocksX + 7u) / 8u, (blocksY + 7u) / 8u, 1);

        result.success = true;
        return result;
    }

} // namespace mango::vulkan
