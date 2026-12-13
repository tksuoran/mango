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
    // Contract of every body but the BC7 ones, which have their own below: it
    // reads and writes these names, which the interface must declare.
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

    // BC7, 16-byte blocks, of one image or of a mip chain in one dispatch.
    // Both kernels share the interface, which a consumer of the bodies must
    // provide:
    //
    //   readPixel(ivec2 p, int lod)  a function returning the RGBA texel p of
    //           level lod as vec4 in 0..1; mango reads level 0 from uSrc and
    //           level lod > 0 from level lod - 1 of a second sampler2D, uMips.
    //   blocks  as above, uvec4 elements. Level 0 is written in rows of
    //           ceil(width / 4) blocks from index 0; each further level
    //           follows, its start rounded up to a multiple of alignment.
    //   "u"     the parameters: width, height (of level 0), levels (1 for one
    //           image), alignment (in blocks, a power of two; 1 packs the
    //           levels), uniformMetric (mode 6 only: not 0 weights the
    //           channels equally).
    //   local size  8 x 8 x 1. The body reads gl_WorkGroupID, gl_NumWorkGroups
    //           and gl_LocalInvocationID: level 0 takes the first
    //           ceil(blocksX / 8) x ceil(blocksY / 8) groups in rows of
    //           gl_NumWorkGroups.x, which must be ceil(blocksX / 8) of level 0;
    //           the groups of the further levels follow in row-major order.
    //
    // getBc7Kernel: mode 6 only. Adapted from bc7enc (MIT or Unlicense) by way
    // of ArmorPaint gpu_bc7.shader (zlib).
    // getBc7HighKernel: all eight modes. Basis Universal bc7f (Apache-2.0) by
    // way of Shader.jp's HLSL port (MIT).
    BlockKernel getBc7Kernel();
    BlockKernel getBc7HighKernel();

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

    // ASTC 4x4 LDR RGBA, one partition, fixed weight quantization, 16-byte
    // blocks. Port of niepp/astc_encoder (MIT).
    // Parameters, instance name "u": width, height, blocksX, _pad.
    BlockKernel getAstcFastKernel();

} // namespace mango::image
