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
        if (m_tables) vkDestroyBuffer(m_device, m_tables, nullptr);
        if (m_tables_memory) vkFreeMemory(m_device, m_tables_memory, nullptr);
        m_tables = VK_NULL_HANDLE;
        m_tables_memory = VK_NULL_HANDLE;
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

    u32 AstcArmCompute::findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const
    {
        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(m_physical, &memProps);
        for (u32 i = 0; i < memProps.memoryTypeCount; ++i)
            if ((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props)
                return i;
        return 0;
    }

    void AstcArmCompute::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                   VkMemoryPropertyFlags props,
                                   VkBuffer& buffer, VkDeviceMemory& memory) const
    {
        VkBufferCreateInfo info { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
        vkCreateBuffer(m_device, &info, nullptr, &buffer);
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(m_device, buffer, &req);
        VkMemoryAllocateInfo alloc { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = findMemoryType(req.memoryTypeBits, props) };
        vkAllocateMemory(m_device, &alloc, nullptr, &memory);
        vkBindBufferMemory(m_device, buffer, memory, 0);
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
        createBuffer(tableBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            m_tables, m_tables_memory);
        {
            void* mapped = nullptr;
            vkMapMemory(m_device, m_tables_memory, 0, tableBytes, 0, &mapped);
            std::memcpy(mapped, tables.data(), size_t(tableBytes));
            vkUnmapMemory(m_device, m_tables_memory);
        }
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
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 },
        };
        VkDescriptorPoolCreateInfo poolInfo {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = poolSizes,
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

    AstcArmComputeEncodeResult AstcArmCompute::encodeFromImage(
        VkImage /*src_image*/, VkImageView src_view,
        u32 width, u32 height,
        int block_w, int block_h,
        int effort,
        VkFormat bc_format,
        ImageAllocation* out_alloc, VkImageView* out_view,
        u8* out_blocks, u64 out_bytes)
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
            result.error = "ASTC arm: empty image, or its blocks exceed maxStorageBufferRange";
            return result;
        }
        const u32 ntop = plan.parameters.ntop;
        if (!buildSize(si, config, ntop, result.error))
            return result;
        const SizePipe& pipe = m_sizes[si];

        if (out_blocks && out_bytes < plan.buffer_bytes[1])
        {
            result.error = "ASTC arm: output buffer too small";
            return result;
        }

        const VkDeviceSize blockSize = plan.buffer_bytes[1];

        VkBuffer blockBuf = VK_NULL_HANDLE;
        VkDeviceMemory blockMem = VK_NULL_HANDLE;
        createBuffer(blockSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, blockBuf, blockMem);

        VkImage bcImage = VK_NULL_HANDLE;
        ImageAllocation bcAlloc;
        VkDeviceMemory bcMem = VK_NULL_HANDLE;
        VkImageView bcView = VK_NULL_HANDLE;
        if (out_alloc && sampledBlockImageSupported(m_physical, bc_format))
        {
            VkImageCreateInfo imageInfo {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = bc_format,
                .extent = { width, height, 1 },
                .mipLevels = 1, .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            bcAlloc = m_allocator->createImage(imageInfo, MemoryUsage::GpuOnly);
            if (!bcAlloc)
            {
                result.error = "block image allocation failed";
                return result;
            }
            bcImage = bcAlloc.image;
            VkImageViewCreateInfo viewInfo {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = bcImage, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = bc_format,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            vkCreateImageView(m_device, &viewInfo, nullptr, &bcView);
        }

        VkDescriptorSet descSet = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo dsAlloc { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = m_desc_pool, .descriptorSetCount = 1, .pSetLayouts = &m_set_layout };
        vkAllocateDescriptorSets(m_device, &dsAlloc, &descSet);

        VkDescriptorImageInfo imageInfo { .sampler = m_sampler, .imageView = src_view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorBufferInfo bufferInfo { .buffer = blockBuf, .offset = 0, .range = blockSize };
        const VkDeviceSize debugBytes = plan.buffer_bytes[3];
        VkBuffer debugBuf = VK_NULL_HANDLE;
        VkDeviceMemory debugMem = VK_NULL_HANDLE;
        createBuffer(debugBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, debugBuf, debugMem);

        VkBuffer candBuf = VK_NULL_HANDLE;
        VkDeviceMemory candMem = VK_NULL_HANDLE;
        VkBuffer resultBuf = VK_NULL_HANDLE;
        VkDeviceMemory resultMem = VK_NULL_HANDLE;
        VkBuffer recBuf = VK_NULL_HANDLE;
        VkDeviceMemory recMem = VK_NULL_HANDLE;
        VkBuffer partialBuf = VK_NULL_HANDLE;
        VkDeviceMemory partialMem = VK_NULL_HANDLE;
        createBuffer(plan.buffer_bytes[4], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, candBuf, candMem);
        createBuffer(plan.buffer_bytes[5], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, resultBuf, resultMem);
        createBuffer(plan.buffer_bytes[6], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, recBuf, recMem);
        createBuffer(plan.buffer_bytes[7], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, partialBuf, partialMem);
        VkBuffer binBuf = VK_NULL_HANDLE;
        VkDeviceMemory binMem = VK_NULL_HANDLE;
        VkBuffer orderBuf = VK_NULL_HANDLE;
        VkDeviceMemory orderMem = VK_NULL_HANDLE;
        createBuffer(plan.buffer_bytes[9], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, binBuf, binMem);
        createBuffer(plan.buffer_bytes[10], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, orderBuf, orderMem);

        VkDescriptorBufferInfo tablesInfo { .buffer = m_tables, .offset = 0, .range = m_tables_bytes };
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
        auto recordPass = [&](VkCommandBuffer cmd, u32 chunk, u32 pass, bool barrier)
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

        // ASTC_ARM_PROFILE: run every pass as its own submit first and print wall time per pass.
        if (std::getenv("ASTC_ARM_PROFILE"))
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
        }

        const u64 t0 = Time::us();
        VkResult submitted = submitOneTime([&](VkCommandBuffer cmd)
        {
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

            VkBufferMemoryBarrier blockBarrier {
                .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = blockBuf, .offset = 0, .size = blockSize,
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 1, &blockBarrier, 0, nullptr);

            if (bcImage)
            {
            VkImageMemoryBarrier bcToDst {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = bcImage,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &bcToDst);

            VkBufferImageCopy region { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { width, height, 1 } };
            vkCmdCopyBufferToImage(cmd, blockBuf, bcImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            VkImageMemoryBarrier bcToSample = bcToDst;
            bcToSample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bcToSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            bcToSample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bcToSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &bcToSample);
            }
        });
        result.encode_ms = double(Time::us() - t0) / 1000.0;

        if (config.debug)
        {
            void* mapped = nullptr;
            vkMapMemory(m_device, debugMem, 0, debugBytes, 0, &mapped);
            const float* e = static_cast<const float*>(mapped);
            double sum = 0.0;
            for (u32 i = 0; i < plan.block_count; ++i)
                sum += e[i];
            vkUnmapMemory(m_device, debugMem);
            double mse = sum / (double(plan.block_count) * block_w * block_h * 3.0) / (255.0 * 255.0);
            std::printf("astc_arm predicted: MSE %g  PSNR %.2f dB (block-padded)\n", mse, 10.0 * std::log10(1.0 / mse));
        }
        vkDestroyBuffer(m_device, debugBuf, nullptr);
        vkFreeMemory(m_device, debugMem, nullptr);

        if (out_blocks && submitted == VK_SUCCESS)
        {
            VkBuffer blockRead = VK_NULL_HANDLE;
            VkDeviceMemory blockReadMem = VK_NULL_HANDLE;
            createBuffer(blockSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                blockRead, blockReadMem);
            submitted = submitOneTime([&](VkCommandBuffer cmd)
            {
                VkBufferCopy bc { .size = blockSize };
                vkCmdCopyBuffer(cmd, blockBuf, blockRead, 1, &bc);
                VkBufferMemoryBarrier hostBarrier {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = blockRead, .offset = 0, .size = blockSize,
                };
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                    0, 0, nullptr, 1, &hostBarrier, 0, nullptr);
            });
            void* mapped = nullptr;
            vkMapMemory(m_device, blockReadMem, 0, blockSize, 0, &mapped);
            if (submitted == VK_SUCCESS)
                std::memcpy(out_blocks, mapped, size_t(blockSize));
            vkUnmapMemory(m_device, blockReadMem);
            vkDestroyBuffer(m_device, blockRead, nullptr);
            vkFreeMemory(m_device, blockReadMem, nullptr);
        }

        vkFreeDescriptorSets(m_device, m_desc_pool, 1, &descSet);
        vkDestroyBuffer(m_device, candBuf, nullptr);
        vkFreeMemory(m_device, candMem, nullptr);
        vkDestroyBuffer(m_device, resultBuf, nullptr);
        vkFreeMemory(m_device, resultMem, nullptr);
        vkDestroyBuffer(m_device, recBuf, nullptr);
        vkFreeMemory(m_device, recMem, nullptr);
        vkDestroyBuffer(m_device, partialBuf, nullptr);
        vkFreeMemory(m_device, partialMem, nullptr);
        vkDestroyBuffer(m_device, binBuf, nullptr);
        vkFreeMemory(m_device, binMem, nullptr);
        vkDestroyBuffer(m_device, orderBuf, nullptr);
        vkFreeMemory(m_device, orderMem, nullptr);
        vkDestroyBuffer(m_device, blockBuf, nullptr);
        vkFreeMemory(m_device, blockMem, nullptr);

        if (submitted != VK_SUCCESS)
        {
            if (bcView)
                vkDestroyImageView(m_device, bcView, nullptr);
            m_allocator->destroyImage(bcAlloc);
            result.error = "submit failed: VkResult " + std::to_string(int(submitted));
            return result;
        }

        if (out_view)
            *out_view = bcView;
        if (out_alloc)
            *out_alloc = bcAlloc;
        result.success = bcImage != VK_NULL_HANDLE || out_blocks != nullptr;
        if (!result.success && result.error.empty())
            result.error = "format cannot be sampled on this device";
        return result;
    }

} // namespace mango::vulkan
