/*
    ASTC, the long way. Every legal 2D block mode.

    The format is the 2012 ARM and AMD paper: Jörn Nystad, Anders Lassen,
    Andy Pomianowski, Sean Ellis, Tom Olson and others, High Performance
    Graphics. The search is ARM's astc-encoder, the reference compressor
    that taught everyone else which candidates are worth scoring.

        https://github.com/ARM-software/astc-encoder
        Copyright Arm Limited and contributors
        SPDX-License-Identifier: Apache-2.0

    Fourteen footprints, 4x4 through 12x12. Every legal weight grid and
    weight quant, one plane and two. One partition and two, the second
    from k-means with seeds ranked by how badly a single plane failed.
    Endpoint formats CEM 8 and CEM 9, blue contraction included. The weight
    tables, the integer sequence and the partition patterns are generated
    from astcenc's own sources by src/gen_astc_arm_tables.py, so this
    shader and a real decoder agree on the bits.

    Not a line-by-line transplant of the C++. That search, rewritten as
    Vulkan compute for the mango compressor: records laid out so a warp
    loads them together, one exact refine of the winner. Effort 0 is the
    one mango calls High. The CPU oracle in mango is still the vendored
    astc-encoder, and it remains the judge.

    The GLSL, the tables, the buffer sizes and the dispatches are in mango-image
    (mango/image/astc_kernels.hpp), this file runs them on Vulkan.
*/

#include "astc_arm_compute.hpp"
#include "block_image.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#include <mango/core/core.hpp>
#include <mango/image/astc_kernels.hpp>
#include <mango/vulkan/compiler.hpp>

using namespace mango;
using namespace mango::image;
using namespace mango::vulkan;

namespace mango::vulkan
{
namespace
{

    std::string makeAstcHighSource()
    {
        const AstcHighKernel kernel = getAstcHighKernel();
        std::string source;
        for (std::string_view part : { kernel.header_glsl, kernel.defines_glsl, kernel.source_glsl,
                                       kernel.buffers_glsl, kernel.parameters_glsl, kernel.body_glsl })
            source += part;
        return source;
    }

    // Tuning from the environment: ASTC_ARM_NTOP, ASTC_ARM_GROUPS, ASTC_ARM_DEBUG, ASTC_ARM_DEFINES.
    AstcHighConfig makeConfig(int block_w, int block_h, int effort)
    {
        AstcHighConfig config;
        config.block_width = block_w;
        config.block_height = block_h;
        config.effort = effort;
        if (const char* env = std::getenv("ASTC_ARM_NTOP"))
            config.candidates = u32(std::clamp(std::atoi(env), 1, 16));
        // One group per grid width by default; ASTC_ARM_GROUPS=1 walks every width in one thread.
        if (const char* env = std::getenv("ASTC_ARM_GROUPS"))
            config.groups = u32(std::atoi(env));
        config.debug = std::getenv("ASTC_ARM_DEBUG") != nullptr;
        if (const char* env = std::getenv("ASTC_ARM_DEFINES"))
        {
            // "A=1;B" -> "#define A 1\n#define B\n"
            std::string list = env;
            size_t start = 0;
            while (start < list.size())
            {
                size_t end = list.find(';', start);
                std::string item = list.substr(start, end == std::string::npos ? std::string::npos : end - start);
                size_t eq = item.find('=');
                if (!item.empty())
                    config.defines += "#define " + (eq == std::string::npos ? item : item.substr(0, eq) + " " + item.substr(eq + 1)) + "\n";
                if (end == std::string::npos) break;
                start = end + 1;
            }
        }
        return config;
    }

} // namespace

    int AstcArmCompute::sizeIndex(int block_w, int block_h)
    {
        for (int i = 0; i < kSizeCount; ++i)
            if (AstcHighFootprints[i][0] == block_w && AstcHighFootprints[i][1] == block_h)
                return i;
        return -1;
    }

    void AstcArmCompute::sizeDims(int index, int& block_w, int& block_h)
    {
        index = std::clamp(index, 0, kSizeCount - 1);
        block_w = AstcHighFootprints[index][0];
        block_h = AstcHighFootprints[index][1];
    }

    AstcArmComputeAvailability queryAstcArmCompute(VkPhysicalDevice)
    {
        return { true, "ASTC arm compute available (all 2D LDR footprints)" };
    }

    bool AstcArmCompute::buildSize(int si, const AstcHighConfig& config, u32 ntop, std::string& error)
    {
        SizePipe& pipe = m_sizes[si];
        if (pipe.pipeline[0] && pipe.maxTop == ntop && pipe.defineKey == config.defines)
            return true;
        // Effort / ntop / defines changed: drop the previous specialization for this footprint.
        if (pipe.pipeline[0])
        {
            for (int p = 0; p < kPassCount; ++p)
            {
                if (pipe.pipeline[p]) vkDestroyPipeline(m_device, pipe.pipeline[p], nullptr);
                if (pipe.shader[p]) vkDestroyShaderModule(m_device, pipe.shader[p], nullptr);
                pipe.pipeline[p] = VK_NULL_HANDLE;
                pipe.shader[p] = VK_NULL_HANDLE;
            }
            pipe.maxTop = 0;
            pipe.defineKey.clear();
        }

        Compiler compiler;
        const std::string source = makeAstcHighSource();
        const std::string name = std::to_string(AstcHighFootprints[si][0]) + "x" + std::to_string(AstcHighFootprints[si][1]);
        for (int pass = 0; pass < kPassCount; ++pass)
        {
            Shader shader = compiler.compile(source, ShaderStage::Compute, getAstcHighPreamble(config, pass));
            if (!shader)
            {
                error = "ASTC arm shader compile failed for " + name + ":\n" + shader.log;
                return false;
            }
            pipe.shader[pass] = Compiler::createShaderModule(m_device, shader);

            VkComputePipelineCreateInfo pipeInfo {
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = pipe.shader[pass], .pName = "main" },
                .layout = m_pipeline_layout,
            };
            if (vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pipe.pipeline[pass]) != VK_SUCCESS)
            {
                error = "ASTC arm: pipeline failed for " + name;
                return false;
            }
        }
        pipe.maxTop = ntop;
        pipe.defineKey = config.defines;
        return true;
    }

    AstcArmCompute::~AstcArmCompute()
    {
        destroy();
    }

    void AstcArmCompute::destroy()
    {
        if (m_device == VK_NULL_HANDLE)
            return;
        if (m_desc_pool) vkDestroyDescriptorPool(m_device, m_desc_pool, nullptr);
        if (m_tables)
            m_allocator->destroyBuffer(m_tables);
        m_tables = {};
        if (m_sampler) vkDestroySampler(m_device, m_sampler, nullptr);
        for (auto& s : m_sizes)
        {
            for (int p = 0; p < kPassCount; ++p)
            {
                if (s.pipeline[p]) vkDestroyPipeline(m_device, s.pipeline[p], nullptr);
                if (s.shader[p]) vkDestroyShaderModule(m_device, s.shader[p], nullptr);
            }
            s = {};
        }
        if (m_pipeline_layout) vkDestroyPipelineLayout(m_device, m_pipeline_layout, nullptr);
        if (m_set_layout) vkDestroyDescriptorSetLayout(m_device, m_set_layout, nullptr);
        m_desc_pool = VK_NULL_HANDLE;
        m_sampler = VK_NULL_HANDLE;
        m_pipeline_layout = VK_NULL_HANDLE;
        m_set_layout = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
        m_physical = VK_NULL_HANDLE;
        m_submitter = nullptr;
        m_pool = VK_NULL_HANDLE;
        m_ready = false;
    }

    VkResult AstcArmCompute::submitOneTime(const std::function<void(VkCommandBuffer)>& record) const
    {
        VkCommandBufferAllocateInfo alloc { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = m_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(m_device, &alloc, &cmd);
        VkCommandBufferBeginInfo begin { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        vkBeginCommandBuffer(cmd, &begin);
        record(cmd);
        vkEndCommandBuffer(cmd);
        const VkResult submitted = m_submitter->submitAndWait(cmd);
        vkFreeCommandBuffers(m_device, m_pool, 1, &cmd);
        return submitted;
    }

    bool AstcArmCompute::create(VkPhysicalDevice physical, VkDevice device,
                             QueueSubmitter& submitter, VkCommandPool pool, Allocator& allocator, std::string& error)
    {
        destroy();
        m_physical = physical;
        m_device = device;
        m_submitter = &submitter;
        m_pool = pool;
        m_allocator = &allocator;

        VkPhysicalDeviceProperties properties {};
        vkGetPhysicalDeviceProperties(physical, &properties);
        m_max_storage_range = properties.limits.maxStorageBufferRange;

        std::vector<u32> tables = getAstcHighTables();
        if (tables.empty())
        {
            error = "ASTC arm: table overflow";
            destroy();
            return false;
        }
        const VkDeviceSize tableBytes = tables.size() * sizeof(u32);
        m_tables = allocator.createBuffer(tableBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::Upload, true);
        if (!m_tables.mapped)
        {
            error = "ASTC table allocation failed";
            destroy();
            return false;
        }
        std::memcpy(m_tables.mapped, tables.data(), size_t(tableBytes));
        allocator.flush(m_tables.allocation, 0, tableBytes);
        m_tables_bytes = tableBytes;

        VkDescriptorSetLayoutBinding bindings[10] = {
            { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        };
        VkDescriptorSetLayoutCreateInfo setInfo { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 10, .pBindings = bindings };
        if (vkCreateDescriptorSetLayout(m_device, &setInfo, nullptr, &m_set_layout) != VK_SUCCESS)
        {
            error = "ASTC arm: set layout failed";
            destroy();
            return false;
        }

        VkPushConstantRange push { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(AstcHighParameters) };
        VkPipelineLayoutCreateInfo plInfo { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &m_set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push };
        if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipeline_layout) != VK_SUCCESS)
        {
            error = "ASTC arm: pipeline layout failed";
            destroy();
            return false;
        }

        VkDescriptorPoolSize poolSizes[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 288 },
        };
        VkDescriptorPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 32, .poolSizeCount = 2, .pPoolSizes = poolSizes,
        };
        if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_desc_pool) != VK_SUCCESS)
        {
            error = "ASTC arm: descriptor pool failed";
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
            error = "ASTC arm: sampler failed";
            destroy();
            return false;
        }
        m_ready = true;
        return true;
    }

    AstcArmComputeEncodeResult AstcArmCompute::record(
        VkImageView src_view,
        u32 width, u32 height,
        int block_w, int block_h,
        int effort,
        BlockBatch& batch)
    {
        AstcArmComputeEncodeResult result;
        if (!ready())
        {
            result.error = "ASTC arm not initialized";
            return result;
        }

        const int si = sizeIndex(block_w, block_h);
        if (si < 0)
        {
            result.error = "ASTC arm: unsupported block size";
            return result;
        }
        const AstcHighConfig config = makeConfig(block_w, block_h, effort);
        const AstcHighPlan plan = getAstcHighPlan(config, width, height, m_max_storage_range);
        if (!plan.chunk_count)
        {
            result.error = "ASTC arm: empty image, or its buffers exceed maxStorageBufferRange";
            return result;
        }
        const u32 ntop = plan.parameters.ntop;
        if (!buildSize(si, config, ntop, result.error))
            return result;
        const SizePipe& pipe = m_sizes[si];

        VkCommandBuffer cmd = batch.cmd;
        VkDescriptorSet descSet = batch.allocate(m_desc_pool, m_set_layout);
        if (!descSet)
        {
            result.error = "compress: descriptor allocation failed";
            return result;
        }

        VkDescriptorImageInfo imageInfo { .sampler = m_sampler, .imageView = src_view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const VkDescriptorBufferInfo& bufferInfo = batch.output;
        const bool debug = config.debug;
        const VkDeviceSize debugBytes = plan.buffer_bytes[3];

        // Levels are recorded largest first. Reuse the chunk workspace after
        // the preceding level finishes, including any bin accesses.
        if (!m_scratch[0])
        {
            batch.cleanup.emplace_back([this]
            {
                for (auto& buffer : m_scratch)
                {
                    if (buffer)
                        m_allocator->destroyBuffer(buffer);
                    buffer = {};
                }
            });
            // Candidates, Results, Records, Partial, Bins, Order and the Debug stand-in.
            const u64 sizes[] = {
                plan.buffer_bytes[4], plan.buffer_bytes[5],
                plan.buffer_bytes[6], plan.buffer_bytes[7],
                plan.buffer_bytes[9], plan.buffer_bytes[10], 16,
            };
            for (u32 i = 0; i < std::size(sizes); ++i)
            {
                m_scratch[i] = m_allocator->createBuffer(sizes[i],
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::GpuOnly);
                if (!m_scratch[i])
                {
                    result.error = "ASTC scratch allocation failed";
                    return result;
                }
            }
        }
        else
        {
            VkMemoryBarrier reuse {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &reuse, 0, nullptr, 0, nullptr);
        }
        VkBuffer candBuf = m_scratch[0].buffer;
        VkBuffer resultBuf = m_scratch[1].buffer;
        VkBuffer recBuf = m_scratch[2].buffer;
        VkBuffer partialBuf = m_scratch[3].buffer;
        VkBuffer binBuf = m_scratch[4].buffer;
        VkBuffer orderBuf = m_scratch[5].buffer;
        VkBuffer debugBuf = m_scratch[6].buffer;
        BufferAllocation debugData;
        if (debug)
        {
            debugData = m_allocator->createBuffer(debugBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemoryUsage::Readback, true);
            batch.cleanup.emplace_back([this, debugData] { if (debugData) m_allocator->destroyBuffer(debugData); });
            if (!debugData.mapped)
            {
                result.error = "ASTC debug allocation failed";
                return result;
            }
            debugBuf = debugData.buffer;
        }

        VkDescriptorBufferInfo tablesInfo { .buffer = m_tables.buffer, .offset = 0, .range = m_tables_bytes };
        VkDescriptorBufferInfo debugInfo { .buffer = debugBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo candInfo { .buffer = candBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo resultInfo { .buffer = resultBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo recInfo { .buffer = recBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo partialInfo { .buffer = partialBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo binInfo { .buffer = binBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkDescriptorBufferInfo orderInfo { .buffer = orderBuf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkWriteDescriptorSet writes[10] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &imageInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bufferInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &tablesInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &debugInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &candInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &resultInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &recInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &partialInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &binInfo },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = descSet, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &orderInfo },
        };
        vkUpdateDescriptorSets(m_device, 10, writes, 0, nullptr);

        const VkMemoryBarrier passBarrier {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // Records one pass of one chunk, after a barrier when asked for; a pass the plan skips records nothing.
        auto recordPass = [=, this, &pipe](VkCommandBuffer cmd, u32 chunk, u32 pass, bool barrier)
        {
            const AstcHighDispatch dispatch = plan.getDispatch(chunk, pass);
            if (!dispatch.x)
                return;
            if (barrier)
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &passBarrier, 0, nullptr, 0, nullptr);
            const AstcHighParameters push = plan.getParameters(chunk);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline_layout, 0, 1, &descSet, 0, nullptr);
            vkCmdPushConstants(cmd, m_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline[pass]);
            vkCmdDispatch(cmd, dispatch.x, dispatch.y, dispatch.z);
        };

        // ASTC_ARM_PROFILE: run every pass as its own submit after the batch and print wall time per pass.
        if (std::getenv("ASTC_ARM_PROFILE"))
        {
            batch.diagnostics.emplace_back([=, this]() mutable
            {
                static const char* kPassNames[kPassCount] = { "setup", "sweep", "rank", "scan", "scatter", "refine", "select" };
                submitOneTime([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, binBuf, 0, VK_WHOLE_SIZE, 0); });
                double ms[kPassCount] = {};
                for (int run = 0; run < 2; ++run)       // first run warms up clocks and caches
                    for (u32 chunk = 0; chunk < plan.chunk_count; ++chunk)
                        for (int pass = 0; pass < kPassCount; ++pass)
                        {
                            if (!plan.getDispatch(chunk, pass).x)
                                continue;
                            const u64 p0 = Time::us();
                            submitOneTime([&](VkCommandBuffer cmd) { recordPass(cmd, chunk, pass, false); });
                            ms[pass] = (run == 0 || chunk == 0 ? 0.0 : ms[pass]) + double(Time::us() - p0) / 1000.0;
                        }
                std::printf("astc_arm passes (%u chunk%s of %u blocks):", plan.chunk_count, plan.chunk_count > 1 ? "s" : "", plan.chunk_blocks);
                for (int pass = 0; pass < kPassCount; ++pass)
                    std::printf("  %s %.2f", kPassNames[pass], ms[pass]);
                std::printf(" ms\n");
            });
        }

        if (plan.clear_bins)
        {
            vkCmdFillBuffer(cmd, binBuf, 0, VK_WHOLE_SIZE, 0);
            VkMemoryBarrier fillBarrier {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &fillBarrier, 0, nullptr, 0, nullptr);
        }
        for (u32 chunk = 0; chunk < plan.chunk_count; ++chunk)
            for (int pass = 0; pass < kPassCount; ++pass)
                recordPass(cmd, chunk, pass, chunk > 0 || pass > 0);

        if (debug)
        {
            VkMemoryBarrier host {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &host, 0, nullptr, 0, nullptr);
            batch.diagnostics.emplace_back([=, this]
            {
                m_allocator->invalidate(debugData.allocation, 0, debugBytes);
                const float* e = static_cast<const float*>(debugData.mapped);
                double sum = 0.0;
                for (u32 i = 0; i < plan.block_count; ++i)
                    sum += e[i];
                double mse = sum / (double(plan.block_count) * block_w * block_h * 3.0) / (255.0 * 255.0);
                std::printf("astc_arm predicted: MSE %g  PSNR %.2f dB (block-padded)\n", mse, 10.0 * std::log10(1.0 / mse));
            });
        }
        result.success = true;
        return result;
    }

} // namespace mango::vulkan
