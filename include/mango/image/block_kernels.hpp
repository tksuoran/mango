/*
    MANGO Multimedia Development Platform
    Copyright (C) 2012-2024 Twilight Finland 3D Oy Ltd. All rights reserved.
*/
#pragma once

#include <string_view>

namespace mango::image
{

    // GLSL compute kernels that encode RGBA8 into block compressed formats, one
    // thread per block. The text has no dependencies on Vulkan: a consumer may
    // write its own interface and append the body.
    //
    // interface_glsl: the declarations the mango Vulkan compressor uses, from
    //   "#version 450" to the end of the push constant block.
    // body_glsl: plain GLSL (helpers and main()) with no #version, no layout
    //   qualifier and no Vulkan type. Concatenating interface_glsl and body_glsl
    //   gives the complete shader mango compiles.
    //
    // Contract of every body: it reads and writes these names, which the
    // interface must declare.
    //
    //   uSrc    a sampler2D of the RGBA8 UNORM source, read with texelFetch,
    //           level 0; coordinates are clamped to the image.
    //   blocks  a runtime array of the output blocks, written only, one element
    //           per block at index blockY * <parameters>.blocksX + blockX.
    //           The element type is uvec4 (16-byte blocks) except for BC4,
    //           where it is uvec2 (8-byte blocks).
    //   <parameters>  a block of uint members, with the instance name given for
    //           each kernel below; mango declares it as a push constant.
    //   local size    8 x 8 x 1. The body takes the block coordinate from
    //           gl_GlobalInvocationID.xy and discards threads outside the image,
    //           so a dispatch covers ceil(blocksX / 8) x ceil(blocksY / 8)
    //           groups with blocksX = ceil(width / 4), blocksY = ceil(height / 4).
    //
    // The bodies use no shared variable, no specialization constant and no
    // extension.
    struct BlockKernel
    {
        std::string_view interface_glsl;
        std::string_view body_glsl;
    };

    // BC7, mode 6 only. 16-byte blocks. Adapted from bc7enc (MIT or Unlicense)
    // by way of ArmorPaint gpu_bc7.shader (zlib).
    // Parameters, instance name "u": width, height, blocksX, _pad.
    // The body reads u.width, u.height and u.blocksX.
    BlockKernel getBc7Kernel();

    // BC4, one channel in 8-byte blocks (mango's own kernel, zlib).
    // Parameters, instance name "pc": width, height, blocksX, channel (0..3
    // selects r, g, b or a), refinements (refinement passes of the endpoint fit).
    BlockKernel getBc4Kernel();

    // BC5, channels r and g in 16-byte blocks (mango's own kernel, zlib).
    // Parameters, instance name "pc": width, height, blocksX, channel (unused),
    // refinements.
    BlockKernel getBc5Kernel();

    // BC3, a BC1-style color fit plus a BC4 alpha, 16-byte blocks (mango's own
    // kernel, zlib).
    // Parameters, instance name "pc": width, height, blocksX, channel (unused),
    // refinements.
    BlockKernel getBc3Kernel();

    // ASTC 4x4 LDR RGB, one partition, fixed weight quantization, 16-byte
    // blocks. Port of niepp/astc_encoder (MIT).
    // Parameters, instance name "u": width, height, blocksX, _pad.
    BlockKernel getAstcFastKernel();

} // namespace mango::image
