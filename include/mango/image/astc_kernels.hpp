/*
    MANGO Multimedia Development Platform
    Copyright (C) 2012-2026 Twilight Finland 3D Oy Ltd. All rights reserved.
*/
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include <mango/core/configure.hpp>

namespace mango::image
{

    // ASTC LDR RGB compute encoder (CompressEffort::High), every 2D footprint,
    // one or two weight planes; alpha is written as 1.0. Without a dependency on
    // Vulkan: a consumer creates its own pipelines and buffers and records the
    // dispatches of the plan.
    //
    // The search and the tables come from ARM astc-encoder:
    //   https://github.com/ARM-software/astc-encoder
    //   Copyright Arm Limited and contributors
    //   SPDX-License-Identifier: Apache-2.0
    //
    // Usage:
    //   - one pipeline per pass 0 .. AstcHighPlan::PassCount - 1, compiled from
    //     the kernel text with getAstcHighPreamble(config, pass) placed between
    //     header_glsl and defines_glsl (or given as a compiler preamble);
    //     a pass that the plan skips needs no pipeline
    //   - buffers of AstcHighPlan::buffer_bytes, Tables filled from
    //     getAstcHighTables()
    //   - for every chunk, for every pass in order: bind, set getParameters(chunk),
    //     dispatch getDispatch(chunk, pass); skip the pass when its x is 0
    //
    // Every dispatch, also the first one of the next chunk, must see the buffer
    // writes of the dispatch before it: a compute to compute memory barrier, read
    // and write.

    struct AstcHighKernel
    {
        // The complete shader is header + defines + source + buffers + parameters
        // + body, in this order. A consumer may replace header, source and
        // parameters with its own declarations of the same names; the other parts
        // are used as they are.

        std::string_view header_glsl;     // #version 450, #extension GL_EXT_control_flow_attributes
        std::string_view defines_glsl;    // local size 64 x 1 x 1, macros
        std::string_view source_glsl;     // binding 0: sampler2D uSrc, the RGBA8 UNORM source,
                                          // read with texelFetch, level 0
        std::string_view buffers_glsl;    // std430 storage buffers, bindings 1 .. 7, 9, 10
        std::string_view parameters_glsl; // push constant block, instance name "u", the members
                                          // of AstcHighParameters; binding 8 is free for a
                                          // uniform block (std140: 48 bytes)
        std::string_view body_glsl;       // helpers and main(), no layout qualifier
    };

    AstcHighKernel getAstcHighKernel();

    // The supported footprints, width and height.
    constexpr int AstcHighFootprints[14][2] =
    {
        {  4,  4 }, {  5,  4 }, {  5,  5 }, {  6,  5 }, {  6,  6 }, {  8,  5 }, {  8,  6 }, {  8,  8 },
        { 10,  5 }, { 10,  6 }, { 10,  8 }, { 10, 10 }, { 12, 10 }, { 12, 12 }
    };

    struct AstcHighConfig
    {
        int block_width = 4;
        int block_height = 4;
        int effort = 0;         // 0 (CompressEffort::High) .. 3

        // Tuning, normally left as it is.
        u32 candidates = 0;     // candidates refined per block, 1 .. 16; 0: by effort
        u32 groups = 0;         // sweep groups; 0: one per weight grid width
        bool debug = false;     // select writes the squared error of each block to Debug
        std::string defines;    // "#define" lines added to every preamble
    };

    // "#define" lines of one pass. They depend on the footprint, the effort and
    // the tuning values, not on the image. Empty for an unsupported footprint.
    std::string getAstcHighPreamble(const AstcHighConfig& config, u32 pass);

    // Contents of the Tables buffer, the same for every footprint and effort.
    std::vector<u32> getAstcHighTables();

    // The members of the parameter block, in order.
    struct AstcHighParameters
    {
        u32 width = 0;
        u32 height = 0;
        u32 blocksX = 0;
        u32 effort = 0;
        u32 ntop = 0;
        u32 blockBase = 0;
        u32 blockCount = 0;
        u32 groups = 0;
        u32 slots = 0;
    };

    // Workgroup counts; x is 0 when the pass is skipped.
    struct AstcHighDispatch
    {
        u32 x = 0;
        u32 y = 0;
        u32 z = 0;
    };

    struct AstcHighPlan
    {
        static constexpr u32 PassCount = 7; // setup, sweep, rank, scan, scatter, refine, select

        u32 block_count = 0;
        u32 chunk_blocks = 0;   // blocks of every chunk but the last
        u32 chunk_count = 0;    // 0: unsupported footprint, empty image, or a buffer over max_buffer_bytes

        // Bins must be zero before the first chunk; the passes reset it for the
        // next one. False when no pass uses Bins and Order (one candidate).
        bool clear_bins = false;

        // Buffer size by binding; 0 for the bindings without a buffer (0, 8).
        //   1 Blocks: the result, 16 bytes per block, rows of blocksX
        //   2 Tables: host written, read only
        //   3 Debug: host read; the shader names it, so it is bound also without
        //     AstcHighConfig::debug (then 16 bytes, not written)
        //   4 Candidates, 5 Results, 6 Records, 7 Partial, 9 Bins, 10 Order:
        //     scratch, contents undefined, reused by every chunk
        u64 buffer_bytes[11] = {};

        AstcHighParameters parameters; // of no chunk: blockBase and blockCount are 0

        AstcHighParameters getParameters(u32 chunk) const;
        AstcHighDispatch getDispatch(u32 chunk, u32 pass) const;
    };

    // max_buffer_bytes is the largest storage buffer binding of the device
    // (Vulkan: VkPhysicalDeviceLimits::maxStorageBufferRange); the chunks are
    // sized so that no buffer of the plan is larger. Blocks holds the whole
    // image: an image whose Blocks do not fit gets an empty plan.
    AstcHighPlan getAstcHighPlan(const AstcHighConfig& config, u32 width, u32 height, u64 max_buffer_bytes = ~u64(0));

} // namespace mango::image
