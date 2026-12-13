/*
    BC7 mode 6. The mode you ship when you cannot ship all eight.

    BC7 is Direct3D 11's "pick a mode" format: partitions, rotation bits,
    index widths that change per mode. Mode 6 is the plain one. One subset,
    two RGBA endpoints at 7 bits plus a p-bit, and 4-bit indices. On an
    ordinary photograph it is annoyingly close to the best the other modes
    can do, which is why every fast encoder starts here.

    The fit is Richard Geldreich, Jr.'s bc7enc, 31 March 2020:

        https://github.com/richgel999/bc7enc
        Copyright (c) 2020 Richard Geldreich, Jr.
        SPDX-License-Identifier: MIT OR Unlicense

    MIT or public domain, his choice and therefore ours. ArmorPaint carried
    the mode-6 path onto the GPU (gpu_bc7.shader, zlib-style: do not pretend
    you wrote the original). This file is that path, rewritten as a Vulkan
    compute shader for the mango compressor.

    High effort uses all eight modes: Basis Universal bc7f (Apache-2.0,
    Binomial LLC) by way of Shader.jp's HLSL port (MIT),
    https://github.com/shaderjp/BC7AnalyticalEncoder
*/

#include "bc7_compute.hpp"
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
        u32 levels;
        u32 alignment;
        u32 uniformMetric;
    };

} // namespace

    Bc7ComputeAvailability queryBc7Compute(VkPhysicalDevice)
    {
        return { true, "BC7 UF compute available (mode 6)" };
    }

    Bc7Compute::~Bc7Compute()
    {
        destroy();
    }

    void Bc7Compute::destroy()
    {
        if (m_device == VK_NULL_HANDLE)
            return;
        if (m_desc_pool) vkDestroyDescriptorPool(m_device, m_desc_pool, nullptr);
        if (m_sampler) vkDestroySampler(m_device, m_sampler, nullptr);
        if (m_pipeline) vkDestroyPipeline(m_device, m_pipeline, nullptr);
        if (m_pipeline_high) vkDestroyPipeline(m_device, m_pipeline_high, nullptr);
        if (m_pipeline_layout) vkDestroyPipelineLayout(m_device, m_pipeline_layout, nullptr);
        if (m_set_layout) vkDestroyDescriptorSetLayout(m_device, m_set_layout, nullptr);
        if (m_shader) vkDestroyShaderModule(m_device, m_shader, nullptr);
        if (m_shader_high) vkDestroyShaderModule(m_device, m_shader_high, nullptr);
        m_desc_pool = VK_NULL_HANDLE;
        m_sampler = VK_NULL_HANDLE;
        m_pipeline = VK_NULL_HANDLE;
        m_pipeline_high = VK_NULL_HANDLE;
        m_pipeline_layout = VK_NULL_HANDLE;
        m_set_layout = VK_NULL_HANDLE;
        m_shader = VK_NULL_HANDLE;
        m_shader_high = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
        m_physical = VK_NULL_HANDLE;
    }

    bool Bc7Compute::create(VkPhysicalDevice physical, VkDevice device,
                             std::string& error)
    {
        destroy();
        m_physical = physical;
        m_device = device;

        Compiler compiler;
        Shader shader = compiler.compile(makeKernelSource(getBc7Kernel()), ShaderStage::Compute);
        if (!shader)
        {
            error = "BC7 compute shader compile failed:\n" + shader.log;
            destroy();
            return false;
        }
        m_shader = Compiler::createShaderModule(m_device, shader);

        Shader shaderHigh = compiler.compile(makeKernelSource(getBc7HighKernel()), ShaderStage::Compute);
        if (!shaderHigh)
        {
            error = "BC7 bc7f compute shader compile failed:\n" + shaderHigh.log;
            destroy();
            return false;
        }
        m_shader_high = Compiler::createShaderModule(m_device, shaderHigh);

        VkDescriptorSetLayoutBinding bindings[3] = {
            { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        };
        VkDescriptorSetLayoutCreateInfo setInfo { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = bindings };
        if (vkCreateDescriptorSetLayout(m_device, &setInfo, nullptr, &m_set_layout) != VK_SUCCESS)
        {
            error = "BC7: set layout failed";
            destroy();
            return false;
        }

        VkPushConstantRange push { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(PushConstants) };
        VkPipelineLayoutCreateInfo plInfo { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &m_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push };
        if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipeline_layout) != VK_SUCCESS)
        {
            error = "BC7: pipeline layout failed";
            destroy();
            return false;
        }

        VkComputePipelineCreateInfo pipeInfo {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m_shader, .pName = "main" },
            .layout = m_pipeline_layout,
        };
        VkComputePipelineCreateInfo pipeInfoHigh = pipeInfo;
        pipeInfoHigh.stage.module = m_shader_high;
        if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &m_pipeline) != VK_SUCCESS ||
            vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &pipeInfoHigh, nullptr, &m_pipeline_high) != VK_SUCCESS)
        {
            error = "BC7: pipeline failed";
            destroy();
            return false;
        }

        VkDescriptorPoolSize poolSizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32 },
        };
        VkDescriptorPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 32, .poolSizeCount = 2, .pPoolSizes = poolSizes,
        };
        if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_desc_pool) != VK_SUCCESS)
        {
            error = "BC7: descriptor pool failed";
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
            .maxLod = VK_LOD_CLAMP_NONE,
        };
        if (vkCreateSampler(m_device, &samplerInfo, nullptr, &m_sampler) != VK_SUCCESS)
        {
            error = "BC7: sampler failed";
            destroy();
            return false;
        }
        return true;
    }

    Bc7ComputeEncodeResult Bc7Compute::record(
        VkImageView src_view,
        u32 width, u32 height,
        bool high, bool uniform_metric,
        BlockBatch& batch, VkImageView mipView, u32 levels, u32 alignment)
    {
        Bc7ComputeEncodeResult result;
        if (!ready())
        {
            result.error = "BC7 compute not initialized";
            return result;
        }

        const u32 columns = (width + 31u) / 32u;
        u32 groups = 0;
        for (u32 level = 0; level < levels; ++level)
        {
            const u32 w = std::max(1u, width >> level);
            const u32 h = std::max(1u, height >> level);
            groups += ((w + 31) / 32) * ((h + 31) / 32);
        }

        VkCommandBuffer cmd = batch.cmd;
        VkDescriptorSet descSet = batch.allocate(m_desc_pool, m_set_layout);
        if (!descSet)
        {
            result.error = "compress: descriptor allocation failed";
            return result;
        }

        VkDescriptorImageInfo imageInfo { .sampler = m_sampler, .imageView = src_view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const VkDescriptorBufferInfo& bufferInfo = batch.output;
        VkDescriptorImageInfo mipInfo = imageInfo;
        if (mipView)
            mipInfo.imageView = mipView;
        VkWriteDescriptorSet writes[3] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &mipInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &imageInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bufferInfo },
        };
        vkUpdateDescriptorSets(m_device, 3, writes, 0, nullptr);

        PushConstants push { .width = width, .height = height, .levels = levels, .alignment = alignment, .uniformMetric = uniform_metric ? 1u : 0u };

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, high ? m_pipeline_high : m_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline_layout, 0, 1, &descSet, 0, nullptr);
        vkCmdPushConstants(cmd, m_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, columns, (groups + columns - 1) / columns, 1);

        result.success = true;
        return result;
    }

} // namespace mango::vulkan
