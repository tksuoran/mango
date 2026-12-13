/*
    MANGO Multimedia Development Platform
    Copyright (C) 2012-2024 Twilight Finland 3D Oy Ltd. All rights reserved.
*/
/*
    GLSL source of the block compression compute kernels, shared by every
    Vulkan-free consumer. Each kernel is split into the interface (what the
    mango Vulkan compressor declares) and the body (plain GLSL).

    The texts are moved verbatim from the *_compute.cpp files of mango-vulkan.
    Origins and licenses of the kernels:

    BC7 (mode 6): Richard Geldreich, Jr.'s bc7enc, 31 March 2020, Copyright (c)
        2020 Richard Geldreich, Jr., SPDX-License-Identifier: MIT OR Unlicense
        https://github.com/richgel999/bc7enc
        by way of ArmorPaint gpu_bc7.shader (zlib). See info/LICENSE-BC7.md.

    BC7 (all modes): Basis Universal bc7f, Copyright 2016-2026 Binomial LLC,
        Apache-2.0, https://github.com/BinomialLLC/basis_universal
        by way of Shader.jp's HLSL port (MIT),
        https://github.com/shaderjp/BC7AnalyticalEncoder
        Partition tables from Microsoft DirectXTex BC7Encode.hlsl (MIT).

    BC4, BC5, BC3: original mango kernels (zlib), same family as the BC1 kernel.

    ASTC Fast: niepp/astc_encoder, Copyright (c) 2021 niedap,
        SPDX-License-Identifier: MIT, https://github.com/niepp/astc_encoder
        See info/LICENSE-ASTC.md.
*/
#include <string>
#include <mango/image/block_kernels.hpp>

namespace mango::image
{
namespace
{

    // ---- BC7: the interface and the block locator shared by both kernels, then each encoder

    static const char* kBc7Interface =
R"GLSL(
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(binding = 0) uniform sampler2D uSrc;
layout(binding = 2) uniform sampler2D uMips;

vec4 readPixel(ivec2 p, int lod)
{
    return lod == 0 ? texelFetch(uSrc, p, 0) : texelFetch(uMips, p, lod - 1);
}

layout(std430, binding = 1) writeonly buffer Blocks {
    uvec4 blocks[];
};

layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint levels;
    uint alignment;
    uint uniformMetric; // mode 6; bc7f is always uniform
} u;
)GLSL";

    static const char* kBc7Locate =
R"GLSL(
// Level zero uses the original grid. Pack subsequent grids consecutively
// after it. Offsets and alignment are in 16-byte BC7 blocks.
bool locateBlock(out ivec2 base, out ivec2 last, out int lod, out uint index)
{
    uvec2 size = uvec2(u.width, u.height);
    uint group = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint offset = 0u;
    for (uint level = 0u; level < u.levels; ++level)
    {
        uvec2 count = (size + 3u) / 4u;
        uvec2 grid = (count + 7u) / 8u;
        uint groups = grid.x * grid.y;
        if (group < groups)
        {
            uvec2 tile = level == 0u ? gl_WorkGroupID.xy : uvec2(group % grid.x, group / grid.x);
            uvec2 block = tile * 8u + gl_LocalInvocationID.xy;
            if (any(greaterThanEqual(block, count)))
                return false;
            base = ivec2(block * 4u);
            last = ivec2(size) - 1;
            lod = int(level);
            index = offset + block.y * count.x + block.x;
            return true;
        }
        group -= groups;
        size = max(size >> 1u, uvec2(1));
        offset += (count.x * count.y + u.alignment - 1u) & ~(u.alignment - 1u);
    }
    return false;
}
)GLSL";

    static const char* kBc7Mode6 =
R"GLSL(
/*
    BC7 mode-6 compute encoder.

    Algorithm adapted from ArmorPaint gpu_bc7.shader (zlib), itself a port of
    richgel999/bc7enc mode-6 (MIT / public domain). See info/LICENSE-BC7.md.

    One thread per 4x4 block. RGBA8 UNORM source → 16-byte BC7 blocks.
*/

// Pixel i as 0..255 float4 (ArmorPaint/bc7enc convention).
vec4 loadPixel(ivec2 base, ivec2 last, int lod, int i)
{
    int x = i & 3;
    int y = i >> 2;
    ivec2 p = clamp(base + ivec2(x, y), ivec2(0),
                    last);
    return readPixel(p, lod) * 255.0;
}

// 7-bit endpoint with p-bit → reconstructed 8-bit value (ep << 1 | p).
int quantize(float x, int p)
{
    int v = int((x * 255.0 - float(p)) / 2.0 + 0.5) * 2 + p;
    v = max(v, p);
    v = min(v, 254 + p);
    return v;
}

float quantizeError(vec4 x, int p, bool hasAlpha)
{
    float d = float(quantize(x.x, p)) - x.x * 255.0;
    float err = d * d;
    d = float(quantize(x.y, p)) - x.y * 255.0;
    err += d * d;
    d = float(quantize(x.z, p)) - x.z * 255.0;
    err += d * d;
    if (hasAlpha)
    {
        d = float(quantize(x.w, p)) - x.w * 255.0;
        err += d * d;
    }
    return err;
}

int bestPbit(vec4 x, bool hasAlpha)
{
    return quantizeError(x, 1, hasAlpha) < quantizeError(x, 0, hasAlpha) ? 1 : 0;
}

int interpolate(int a, int b, int j)
{
    int w = (j * 64 + 7) / 15;
    return (a * (64 - w) + b * w + 32) >> 6;
}

uint selector(uint lo, uint hi, int i)
{
    if (i < 8)
        return (lo >> uint(i * 4)) & 15u;
    return (hi >> uint((i - 8) * 4)) & 15u;
}

uint bitsInWord(uint val, int ofs, int word)
{
    int shift = ofs - word * 32;
    if (shift >= 0 && shift < 32)
        return val << uint(shift);
    if (shift < 0 && shift > -32)
        return val >> uint(-shift);
    return 0u;
}

void main()
{
    ivec2 base, last;
    int lod;
    uint index;
    if (!locateBlock(base, last, lod, index))
        return;

    bool hasAlpha = false;
    vec4 meanSum = vec4(0.0);
    vec4 pix[16];
    for (int i = 0; i < 16; ++i)
    {
        pix[i] = loadPixel(base, last, lod, i);
        if (pix[i].w < 255.0)
            hasAlpha = true;
        meanSum += pix[i];
    }

    vec4 meanScaled = meanSum * 0.0625; // /16
    vec4 meanColor = clamp(meanSum * (1.0 / (16.0 * 255.0)), vec4(0.0), vec4(1.0));

    vec4 axis = vec4(0.0);
    if (hasAlpha)
    {
        for (int i = 0; i < 16; ++i)
        {
            vec4 color = pix[i] - meanScaled;
            vec4 n = (i == 0) ? color : axis;
            float s = dot(n, n);
            if (s != 0.0)
                n *= inversesqrt(s);
            axis.x += dot(color * color.x, n);
            axis.y += dot(color * color.y, n);
            axis.z += dot(color * color.z, n);
            axis.w += dot(color * color.w, n);
        }
        float s = dot(axis, axis);
        if (s != 0.0)
            axis *= inversesqrt(s);
    }
    else
    {
        float cov0 = 0.0, cov1 = 0.0, cov2 = 0.0, cov3 = 0.0, cov4 = 0.0, cov5 = 0.0;
        for (int i = 0; i < 16; ++i)
        {
            float r = pix[i].x - meanScaled.x;
            float g = pix[i].y - meanScaled.y;
            float b = pix[i].z - meanScaled.z;
            cov0 += r * r;
            cov1 += r * g;
            cov2 += r * b;
            cov3 += g * g;
            cov4 += g * b;
            cov5 += b * b;
        }

        float vfr = 0.9, vfg = 1.0, vfb = 0.7;
        for (int iter = 0; iter < 3; ++iter)
        {
            float r = vfr * cov0 + vfg * cov1 + vfb * cov2;
            float g = vfr * cov1 + vfg * cov3 + vfb * cov4;
            float b = vfr * cov2 + vfg * cov4 + vfb * cov5;
            float m = max(max(abs(r), abs(g)), abs(b));
            if (m > 1e-10)
            {
                m = 1.0 / m;
                r *= m;
                g *= m;
                b *= m;
            }
            vfr = r;
            vfg = g;
            vfb = b;
        }

        float len = vfr * vfr + vfg * vfg + vfb * vfb;
        if (len >= 1e-10)
        {
            len = inversesqrt(len);
            axis = vec4(vfr * len, vfg * len, vfb * len, 0.0);
        }
    }

    if (dot(axis, axis) < 0.5)
    {
        axis = vec4(0.213, 0.715, 0.072, 0.0);
        if (hasAlpha)
            axis.w = 0.715;
        axis *= inversesqrt(dot(axis, axis));
    }

    float lo = 1e9;
    float hi = -1e9;
    for (int i = 0; i < 16; ++i)
    {
        vec4 q = pix[i] - meanScaled;
        float d = dot(q.xyz, axis.xyz);
        if (hasAlpha)
            d += q.w * axis.w;
        lo = min(lo, d);
        hi = max(hi, d);
    }
    lo *= (1.0 / 255.0);
    hi *= (1.0 / 255.0);

    vec4 minColor = clamp(meanColor + axis * lo, vec4(0.0), vec4(1.0));
    vec4 maxColor = clamp(meanColor + axis * hi, vec4(0.0), vec4(1.0));
    if (dot(minColor, vec4(1.0)) > dot(maxColor, vec4(1.0)))
    {
        vec4 t = minColor;
        minColor = maxColor;
        maxColor = t;
    }

    int pbit0 = bestPbit(minColor, hasAlpha);
    int pbit1 = bestPbit(maxColor, hasAlpha);
    int loR = quantize(minColor.x, pbit0);
    int loG = quantize(minColor.y, pbit0);
    int loB = quantize(minColor.z, pbit0);
    int loA = quantize(minColor.w, pbit0);
    int hiR = quantize(maxColor.x, pbit1);
    int hiG = quantize(maxColor.y, pbit1);
    int hiB = quantize(maxColor.z, pbit1);
    int hiA = quantize(maxColor.w, pbit1);

    uint selLo = 0u;
    uint selHi = 0u;
    for (int i = 0; i < 16; ++i)
    {
        int px = int(pix[i].x + 0.5);
        int py = int(pix[i].y + 0.5);
        int pz = int(pix[i].z + 0.5);
        int pa = int(pix[i].w + 0.5);
        int pixLum = px * 109 + py * 366 + pz * 37;
        float pixL = float(pixLum);
        float pixCr = float(px * 512 - pixLum);
        float pixCb = float(pz * 512 - pixLum);
        float pixA = float(pa);

        float bestErr = 1e30;
        int bestSel = 0;
        for (int j = 0; j < 16; ++j)
        {
            int r = interpolate(loR, hiR, j);
            int g = interpolate(loG, hiG, j);
            int b = interpolate(loB, hiB, j);
            int lum = r * 109 + g * 366 + b * 37;
            float dr = (float(lum) - pixL) * 0.00390625;
            float dg = (float(r * 512 - lum) - pixCr) * 0.00390625;
            float db = (float(b * 512 - lum) - pixCb) * 0.00390625;
            float err = 512.0 * (dr * dr) + 103.0 * (dg * dg) + 18.0 * (db * db);
            float alphaWeight = 128.0;
            if (u.uniformMetric != 0u)
            {
                ivec3 d = ivec3(r, g, b) - ivec3(px, py, pz);
                err = float(d.x * d.x + d.y * d.y + d.z * d.z);
                alphaWeight = 1.0;
            }
            if (hasAlpha)
            {
                float da = float(interpolate(loA, hiA, j)) - pixA;
                err += alphaWeight * (da * da);
            }
            if (err < bestErr)
            {
                bestErr = err;
                bestSel = j;
            }
        }
        if (i < 8)
            selLo |= uint(bestSel) << uint(i * 4);
        else
            selHi |= uint(bestSel) << uint((i - 8) * 4);
    }

    int eLoR = loR >> 1, eLoG = loG >> 1, eLoB = loB >> 1, eLoA = loA >> 1;
    int eHiR = hiR >> 1, eHiG = hiG >> 1, eHiB = hiB >> 1, eHiA = hiA >> 1;
    if ((selLo & 8u) != 0u)
    {
        uint allOnes = 0xffffffffu;
        selLo ^= allOnes;
        selHi ^= allOnes;
        eLoR = hiR >> 1; eLoG = hiG >> 1; eLoB = hiB >> 1; eLoA = hiA >> 1;
        eHiR = loR >> 1; eHiG = loG >> 1; eHiB = loB >> 1; eHiA = loA >> 1;
        int t = pbit0; pbit0 = pbit1; pbit1 = t;
    }

    // Mode 6: mode=64 at bit0, endpoints, pbits, indices
    uvec4 block = uvec4(0u);
    for (int w = 0; w < 4; ++w)
    {
        uint word = bitsInWord(64u, 0, w);
        word |= bitsInWord(uint(eLoR), 7, w);
        word |= bitsInWord(uint(eHiR), 14, w);
        word |= bitsInWord(uint(eLoG), 21, w);
        word |= bitsInWord(uint(eHiG), 28, w);
        word |= bitsInWord(uint(eLoB), 35, w);
        word |= bitsInWord(uint(eHiB), 42, w);
        word |= bitsInWord(uint(eLoA), 49, w);
        word |= bitsInWord(uint(eHiA), 56, w);
        word |= bitsInWord(uint(pbit0), 63, w);
        word |= bitsInWord(uint(pbit1), 64, w);
        word |= bitsInWord(selLo & 7u, 65, w);
        for (int i = 1; i < 16; ++i)
            word |= bitsInWord(selector(selLo, selHi, i), 68 + (i - 1) * 4, w);
        block[w] = word;
    }

    blocks[index] = block;
}

)GLSL";

    // Adjacent literals: MSVC rejects a raw string past 16380 characters.
    static const char* kBc7High =
R"GLSL(
/*
    BC7 all-mode analytical compute encoder (High effort).

    GLSL port of the Shader.jp HLSL adaptation (MIT) of Basis Universal bc7f
    (Apache-2.0, Copyright 2016-2026 Binomial LLC):
        https://github.com/shaderjp/BC7AnalyticalEncoder
        https://github.com/BinomialLLC/basis_universal
    Partition tables from Microsoft DirectXTex BC7Encode.hlsl (MIT).

    One thread per 4x4 block. Block statistics predict the error of every
    mode; the two best candidates are fitted and the lower SSE is kept.
    PARTIAL 0 fits only the predicted winner.
*/
#define PARTIAL 1

const uint candidateSectionBit[64] = uint[](
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u,
    0xC800u, 0xFFECu, 0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u,
    0xF710u, 0x008Eu, 0x7100u, 0x08CEu, 0x008Cu, 0x7310u, 0x3100u, 0x8CCEu,
    0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u, 0x718Eu, 0x399Cu,
    0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u,
    0x0272u, 0x04E4u, 0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu,
    0x9336u, 0x9CC6u, 0x817Eu, 0xE718u, 0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u);

const uint candidateSectionBit2[64] = uint[](
    0xAA685050u, 0x6A5A5040u, 0x5A5A4200u, 0x5450A0A8u, 0xA5A50000u, 0xA0A05050u, 0x5555A0A0u, 0x5A5A5050u,
    0xAA550000u, 0xAA555500u, 0xAAAA5500u, 0x90909090u, 0x94949494u, 0xA4A4A4A4u, 0xA9A59450u, 0x2A0A4250u,
    0xA5945040u, 0x0A425054u, 0xA5A5A500u, 0x55A0A0A0u, 0xA8A85454u, 0x6A6A4040u, 0xA4A45000u, 0x1A1A0500u,
    0x0050A4A4u, 0xAAA59090u, 0x14696914u, 0x69691400u, 0xA08585A0u, 0xAA821414u, 0x50A4A450u, 0x6A5A0200u,
    0xA9A58000u, 0x5090A0A8u, 0xA8A09050u, 0x24242424u, 0x00AA5500u, 0x24924924u, 0x24499224u, 0x50A50A50u,
    0x500AA550u, 0xAAAA4444u, 0x66660000u, 0xA5A0A5A0u, 0x50A050A0u, 0x69286928u, 0x44AAAA44u, 0x66666600u,
    0xAA444444u, 0x54A854A8u, 0x95809580u, 0x96969600u, 0xA85454A8u, 0x80959580u, 0xAA141414u, 0x96960000u,
    0xAAAA1414u, 0xA05050A0u, 0xA0A5A5A0u, 0x96000000u, 0x40804080u, 0xA9A8A9A8u, 0xAAAAAA44u, 0x2A4A5254u);

// Anchor of subset 1 (2 subsets, partitions 0..63) and subsets 1, 2
// (3 subsets, partitions 64..127).
const uvec2 candidateFixUpIndex1D[128] = uvec2[](
    uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0),
    uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0),
    uvec2(15, 0), uvec2( 2, 0), uvec2( 8, 0), uvec2( 2, 0), uvec2( 2, 0), uvec2( 8, 0), uvec2( 8, 0), uvec2(15, 0),
    uvec2( 2, 0), uvec2( 8, 0), uvec2( 2, 0), uvec2( 2, 0), uvec2( 8, 0), uvec2( 8, 0), uvec2( 2, 0), uvec2( 2, 0),
    uvec2(15, 0), uvec2(15, 0), uvec2( 6, 0), uvec2( 8, 0), uvec2( 2, 0), uvec2( 8, 0), uvec2(15, 0), uvec2(15, 0),
    uvec2( 2, 0), uvec2( 8, 0), uvec2( 2, 0), uvec2( 2, 0), uvec2( 2, 0), uvec2(15, 0), uvec2(15, 0), uvec2( 6, 0),
    uvec2( 6, 0), uvec2( 2, 0), uvec2( 6, 0), uvec2( 8, 0), uvec2(15, 0), uvec2(15, 0), uvec2( 2, 0), uvec2( 2, 0),
    uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2(15, 0), uvec2( 2, 0), uvec2( 2, 0), uvec2(15, 0),
    uvec2( 3,15), uvec2( 3, 8), uvec2(15, 8), uvec2(15, 3), uvec2( 8,15), uvec2( 3,15), uvec2(15, 3), uvec2(15, 8),
    uvec2( 8,15), uvec2( 8,15), uvec2( 6,15), uvec2( 6,15), uvec2( 6,15), uvec2( 5,15), uvec2( 3,15), uvec2( 3, 8),
    uvec2( 3,15), uvec2( 3, 8), uvec2( 8,15), uvec2(15, 3), uvec2( 3,15), uvec2( 3, 8), uvec2( 6,15), uvec2(10, 8),
    uvec2( 5, 3), uvec2( 8,15), uvec2( 8, 6), uvec2( 6,10), uvec2( 8,15), uvec2( 5,15), uvec2(15,10), uvec2(15, 8),
    uvec2( 8,15), uvec2(15, 3), uvec2( 3,15), uvec2( 5,10), uvec2( 6,10), uvec2(10, 8), uvec2( 8, 9), uvec2(15,10),
    uvec2(15, 6), uvec2( 3,15), uvec2(15, 8), uvec2( 5,15), uvec2(15, 3), uvec2(15, 6), uvec2(15, 6), uvec2(15, 8),
    uvec2( 3,15), uvec2(15, 3), uvec2( 5,15), uvec2( 5,15), uvec2( 5,15), uvec2( 8,15), uvec2( 5,15), uvec2(10,15),
    uvec2( 5,15), uvec2(10,15), uvec2( 8,15), uvec2(13,15), uvec2(15, 3), uvec2(12,15), uvec2( 3,15), uvec2( 3, 8));

const uint nsub[8]    = uint[](3u, 2u, 3u, 2u, 1u, 1u, 1u, 2u);
const uint pwidth[8]  = uint[](4u, 6u, 6u, 6u, 0u, 0u, 0u, 6u);
const uint rgbbits[8] = uint[](4u, 6u, 5u, 7u, 5u, 7u, 7u, 5u);
const uint abits[8]   = uint[](0u, 0u, 0u, 0u, 6u, 8u, 7u, 5u);
const uint ibits[8]   = uint[](3u, 3u, 2u, 2u, 2u, 2u, 4u, 2u);
const uint hasp[8]    = uint[](1u, 1u, 0u, 1u, 0u, 0u, 1u, 1u);
const uint weights[28] = uint[](
    0u, 21u, 43u, 64u,
    0u, 9u, 18u, 27u, 37u, 46u, 55u, 64u,
    0u, 4u, 9u, 13u, 17u, 21u, 26u, 30u, 34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u);

uint subsetAt(uint n, uint p, uint i)
{
    if (n == 1u)
        return 0u;
    if (n == 2u)
        return (candidateSectionBit[p] >> i) & 1u;
    return (candidateSectionBit2[p] >> (2u * i)) & 3u;
}

uint anchor(uint n, uint p, uint s)
{
    if (s == 0u)
        return 0u;
    return candidateFixUpIndex1D[p + (n == 3u ? 64u : 0u)][s - 1u];
}

vec4 px[16];

float max4(vec4 x) { return max(max(x.x, x.y), max(x.z, x.w)); }
float sum4(vec4 x) { return dot(x, vec4(1.0)); }

vec4 rotateChannel(vec4 x, uint r)
{
    if (r == 1u) return x.wyzx;
    if (r == 2u) return x.xwzy;
    if (r == 3u) return x.xywz;
    return x;
}

// Rows of the symmetric covariance matrix.
vec4 mulC(mat4 C, vec4 v)
{
    return vec4(dot(C[0], v), dot(C[1], v), dot(C[2], v), dot(C[3], v));
}

struct Stats
{
    vec4 mean, lo, hi, axis, var;
    vec4 corr;
    float residual, n;
};

// Unnormalized covariance. Start from the highest-energy row, two power steps.
Stats moments(uint n, uint p, uint s, uint rot, bool dual)
{
    Stats a;
    a.mean = vec4(0.0);
    a.lo = vec4(255.0);
    a.hi = vec4(0.0);
    a.var = vec4(0.0);
    a.corr = vec4(0.0);
    a.n = 0.0;
    mat4 C = mat4(0.0);
    for (uint i = 0u; i < 16u; ++i)
    {
        vec4 x = rotateChannel(px[i], rot);
        if (subsetAt(n, p, i) == s)
        {
            a.n += 1.0;
            a.mean += x;
            a.lo = min(a.lo, x);
            a.hi = max(a.hi, x);
            for (int k = 0; k < 4; ++k)
                C[k] += x[k] * x;
        }
    }
    a.mean /= max(1.0, a.n);
    for (int k = 0; k < 4; ++k)
    {
        C[k] -= a.mean[k] * a.mean * a.n;
        a.var[k] = max(C[k][k], 0.0);
    }
    vec4 scale = inversesqrt(max(vec4(1.0), a.var));
    for (int k = 0; k < 4; ++k)
        a.corr[k] = sum4(abs(C[k] * scale[k] * scale)) - min(1.0, a.var[k]);
    if (dual)
    {
        C[3] = vec4(0.0);
        C[0].w = 0.0;
        C[1].w = 0.0;
        C[2].w = 0.0;
        a.var.w = 0.0;
    }
    vec4 v = C[0];
    float peak = a.var.x;
    for (int k = 1; k < 4; ++k)
    {
        if (a.var[k] > peak)
        {
            v = C[k];
            peak = a.var[k];
        }
    }
    for (int j = 0; j < 2; ++j)
        v = mulC(C, v / max(max4(abs(v)), 1.0));
    a.axis = dot(v, v) > 1e-10 ? normalize(v) : vec4(1.0, 0.0, 0.0, 0.0);
    a.residual = max(0.0, sum4(a.var) - dot(a.axis, mulC(C, a.axis)));
    return a;
}

// analytical_quant_est_sse(): endpoint noise plus selector noise scaled by squared span.
float quant(float levels, float N, float channels, float span2, float discount)
{
    float blend = (2.0 * N - 1.0) / (3.0 * (N - 1.0));
    float ep = 255.0 / (levels - 1.0);
    float endpoint = levels == 256.0 ? 0.0 : ep * ep * blend * channels * discount;
    return (endpoint + span2 / ((N - 1.0) * (N - 1.0))) / 12.0;
}

float predict(Stats a, uint m, uint sel)
{
    vec4 span = a.hi - a.lo;
    bool dp = m == 4u || m == 5u;
    bool alpha = (m == 6u || m == 7u) && a.lo.a < 255.0;
    float discount = m == 1u ? 0.85 : ((m == 0u || m == 3u || m == 7u) ? 0.95 : 1.0);
    float q = quant(float(1u << rgbbits[m]), float(1u << (ibits[m] + sel)), alpha ? 4.0 : 3.0,
                    dot(span.rgb, span.rgb) + (alpha ? span.a * span.a : 0.0), discount);
    if (dp)
        q += quant(float(1u << abits[m]), (m == 4u && sel == 0u) ? 8.0 : 4.0, 1.0, span.a * span.a, 1.0);
    return a.residual + a.n * q;
}

struct Choice
{
    uint mode, part, rot, sel;
    float err;
};

void offer(inout Choice best, inout Choice next, uint m, uint p, uint rot, uint sel, float e)
{
    Choice c = Choice(m, p, rot, sel, e);
    if (e < best.err)
    {
        next = best;
        best = c;
    }
    else if (e < next.err)
        next = c;
}

// 2 subsets: distance to a binary template. 3 subsets: minimize mismatch over label permutations.
uvec3 partitions(Stats a, bool three)
{
    uint pos = 0u, l = 0u, h = 0u;
    float threshold = 0.42 * sqrt(max(0.0, (sum4(a.var) - a.residual) / 16.0));
    for (uint i = 0u; i < 16u; ++i)
    {
        float t = dot(px[i] - a.mean, a.axis);
        pos |= uint(t > 0.0) << i;
        l |= uint(t < -threshold) << (i * 2u);
        h |= uint(t > threshold) << (i * 2u);
    }
    uint mid = 0x55555555u ^ (l | h);
    uvec3 best = uvec3(0xffffffffu);
    for (uint p = 0u; p < 64u; ++p)
    {
        uint d = uint(bitCount(candidateSectionBit[p] ^ pos));
        best.x = min(best.x, min(d, 16u - d) * 256u + p);
        if (three)
        {
            uint bits = candidateSectionBit2[p];
            uint y = bits & 0x55555555u;
            uint z = (bits >> 1) & 0x55555555u;
            uint x = 0x55555555u ^ (y | z);
            int correct = max(max(bitCount((x & l) | (y & mid) | (z & h)), bitCount((x & l) | (z & mid) | (y & h))),
                          max(max(bitCount((y & l) | (x & mid) | (z & h)), bitCount((y & l) | (z & mid) | (x & h))),
                              max(bitCount((z & l) | (x & mid) | (y & h)), bitCount((z & l) | (y & mid) | (x & h)))));
            best.z = min(best.z, uint(16 - correct) * 256u + p);
            if (p < 16u)
                best.y = best.z;
        }
    }
    return best & 63u;
}

void selectModes(out Choice best, out Choice next)
{
    Stats a = moments(1u, 0u, 0u, 0u, false);
    bool alpha = a.lo.a < 255.0;
    best = Choice(0u, 0u, 0u, 0u, 1e30);
    next = best;
    offer(best, next, 6u, 0u, 0u, 0u, predict(a, 6u, 0u));
    float energy = max4(a.var);
    if (energy < (alpha ? 32.0 : 320.0))
        return;
    bool three = !alpha && energy >= 8000.0;
    if (energy >= 1600.0 && a.residual > max(16.0, 0.004 * sum4(a.var)))
    {
        uvec3 pats = partitions(a, three);
        vec2 score = vec2(0.0);
        for (uint s = 0u; s < 2u; ++s)
        {
            Stats b = moments(2u, pats.x, s, 0u, false);
            score += vec2(predict(b, alpha ? 7u : 1u, 0u), predict(b, 3u, 0u));
        }
        offer(best, next, alpha ? 7u : 1u, pats.x, 0u, 0u, score.x);
        if (!alpha)
            offer(best, next, 3u, pats.x, 0u, 0u, score.y);
        if (three)
        {
            vec2 e = vec2(0.0);
            for (uint s = 0u; s < 3u; ++s)
            {
                Stats b = moments(3u, pats.y, s, 0u, false);
                e.x += predict(b, 0u, 0u);
                if (pats.z != pats.y)
                    b = moments(3u, pats.z, s, 0u, false);
                e.y += predict(b, 2u, 0u);
            }
            offer(best, next, 0u, pats.y, 0u, 0u, e.x);
            offer(best, next, 2u, pats.z, 0u, 0u, e.y);
        }
    }
    // Separate the least correlated varying component.
    float weak = 100.0;
    uint r = 0u;
    for (uint k = 0u; k < 4u; ++k)
    {
        if (a.var[k] >= 16.0 && a.corr[k] < weak)
        {
            weak = a.corr[k];
            r = (k + 1u) % 4u;
        }
    }
    if (weak < (alpha ? 2.985 : 1.7))
    {
        Stats b = moments(1u, 0u, 0u, r, true);
        offer(best, next, 4u, 0u, r, 0u, predict(b, 4u, 0u));
        offer(best, next, 4u, 0u, r, 1u, predict(b, 4u, 1u));
        offer(best, next, 5u, 0u, r, 0u, predict(b, 5u, 0u));
    }
}

void put(inout uvec4 data, inout uint offset, uint value, uint bits)
{
    if (bits == 0u)
        return;
    uint w = offset >> 5;
    uint sh = offset & 31u;
    value &= (1u << bits) - 1u;
    data[w] |= value << sh;
    if (sh + bits > 32u)
        data[(w + 1u) & 3u] |= value >> (32u - sh);
    offset += bits;
}

uvec4 expandColor(uvec4 q, uvec4 bits)
{
    uvec4 hi = q << (uvec4(8u) - bits);
    return hi | (hi >> bits);
}

uvec4 rounded(vec4 ep, uvec4 bits, uint pb, uint parity)
{
    vec4 v = clamp(ep / 255.0, 0.0, 1.0) * vec4((uvec4(1u) << bits) - 1u);
    vec4 q = floor((v - float(parity)) / float(1u + pb) + 0.5);
    return uvec4(clamp(q, vec4(0.0), vec4((uvec4(1u) << (bits - pb)) - 1u)));
}

uint selector(float t, uint bits) { return uint(clamp(t, 0.0, 1.0) * float((1u << bits) - 1u) + 0.5); }
uint weight(uint i, uint bits) { return weights[(1u << bits) - 4u + i]; }

vec4 interpolate(vec4 lo, vec4 hi, uint w)
{
    float fw = float(w);
    return floor((lo * (64.0 - fw) + hi * fw + 32.0) / 64.0);
}

// Index with the lowest decoded error over the masked channels.
uint bestIndex(vec4 x, vec4 lo, vec4 hi, uint bits, vec4 mask, out float error)
{
    uint best = 0u;
    error = 1e30;
    for (uint i = 0u; i < (1u << bits); ++i)
    {
        vec4 d = (interpolate(lo, hi, weight(i, bits)) - x) * mask;
        float e = dot(d, d);
        if (e < error)
        {
            error = e;
            best = i;
        }
    }
    return best;
}

// Fit endpoints only after the mode decision. Correct the anchor by reversing each affected ramp.
uvec4 encodeBlock(Choice c, out float sse)
{
    uint m = c.mode, n = nsub[m], p = c.part, rb = rgbbits[m], ab = abits[m], pb = hasp[m];
    uint ib = ibits[m], jb = m == 4u ? 3u : 2u;
    uint cb = c.sel != 0u ? jb : ib;
    uint db = c.sel != 0u ? ib : jb;
    bool dp = m == 4u || m == 5u;
    uvec4 bits = uvec4(rb, rb, rb, ab != 0u ? ab : rb) + pb;
    vec4 mask = vec4(1.0, 1.0, 1.0, (dp || ab == 0u) ? 0.0 : 1.0);
    uvec4 endpoints[6];
    uint parity[6];
    uint idx[16], idxA[16];
    sse = 0.0;
    for (uint s = 0u; s < n; ++s)
    {
        Stats a = moments(n, p, s, c.rot, dp);
        vec4 axis = a.axis * mask;
        float low = 1e10, high = -1e10;
        for (uint i = 0u; i < 16u; ++i)
        {
            if (subsetAt(n, p, i) == s)
            {
                float t = dot(rotateChannel(px[i], c.rot) - a.mean, axis);
                low = min(low, t);
                high = max(high, t);
            }
        }
        vec4 left = a.mean + low * axis;
        vec4 right = a.mean + high * axis;

)GLSL"
R"GLSL(        // One least-squares solve with fixed indices.
        float sum = 0.0, sum2 = 0.0;
        vec4 sumX = vec4(0.0);
        for (uint i = 0u; i < 16u; ++i)
        {
            if (subsetAt(n, p, i) == s)
            {
                vec4 x = rotateChannel(px[i], c.rot);
                float t = (dot(x - a.mean, axis) - low) / max(high - low, 1e-5);
                float w = float(weight(selector(t, cb), cb)) / 64.0;
                sum += w;
                sum2 += w * w;
                sumX += x * w;
            }
        }
        float det = sum2 - sum * sum / a.n;
        if (det > 1e-5)
        {
            vec4 slope = (sumX - a.mean * sum) / det;
            left = a.mean - slope * (sum / a.n);
            right = left + slope;
        }
        if (dp)
        {
            left.w = a.lo.w;
            right.w = a.hi.w;
        }

        uvec4 q0 = uvec4(0u), q1 = uvec4(0u);
        uint p0 = 0u, p1 = 0u;
        float best = 1e30;
        uint trials = pb != 0u ? (m == 1u ? 2u : 4u) : 1u;
        for (uint k = 0u; k < trials; ++k)
        {
            uint pu = k & 1u;
            uint pv = m == 1u ? pu : (k >> 1);
            if (m == 6u && a.lo.w == 255.0 && k != 3u)
                continue;
            uvec4 l = rounded(left, bits, pb, pu);
            uvec4 h = rounded(right, bits, pb, pv);
            vec4 dl = vec4(expandColor((l << pb) | pu, bits)) - left;
            vec4 dh = vec4(expandColor((h << pb) | pv, bits)) - right;
            float e = dot(dl * dl + dh * dh, vec4(1.0, 1.0, 1.0, ab != 0u ? 1.0 : 0.0));
            if (e < best)
            {
                best = e;
                q0 = l;
                q1 = h;
                p0 = pu;
                p1 = pv;
            }
        }

        vec4 lo = vec4(expandColor((q0 << pb) | p0, bits));
        vec4 hi = vec4(expandColor((q1 << pb) | p1, bits));
        if (ab == 0u)
        {
            lo.w = 255.0;
            hi.w = 255.0;
        }
        const vec4 alphaMask = vec4(0.0, 0.0, 0.0, 1.0);
        float unused;
        vec4 f = rotateChannel(px[anchor(n, p, s)], c.rot);
        bool flip = bestIndex(f, lo, hi, cb, mask, unused) >= (1u << (cb - 1u));
        bool flipA = dp && bestIndex(f, lo, hi, db, alphaMask, unused) >= (1u << (db - 1u));
        endpoints[s * 2u] = flip ? q1 : q0;
        endpoints[s * 2u + 1u] = flip ? q0 : q1;
        parity[s * 2u] = flip ? p1 : p0;
        parity[s * 2u + 1u] = flip ? p0 : p1;
        if (dp)
        {
            endpoints[s * 2u].a = flipA ? q1.a : q0.a;
            endpoints[s * 2u + 1u].a = flipA ? q0.a : q1.a;
        }
        for (uint i = 0u; i < 16u; ++i)
        {
            if (subsetAt(n, p, i) == s)
            {
                vec4 x = rotateChannel(px[i], c.rot);
                float colorError, alphaError = 0.0;
                uint ci = bestIndex(x, lo, hi, cb, mask, colorError);
                uint ai = dp ? bestIndex(x, lo, hi, db, alphaMask, alphaError) : 0u;
                sse += colorError + alphaError;
                if (flip)
                    ci = (1u << cb) - 1u - ci;
                if (flipA)
                    ai = (1u << db) - 1u - ai;
                idx[i] = c.sel != 0u ? ai : ci;
                idxA[i] = c.sel != 0u ? ci : ai;
            }
        }
    }

    uvec4 block = uvec4(1u << m, 0u, 0u, 0u);
    uint cursor = m + 1u;
    put(block, cursor, p, pwidth[m]);
    if (dp)
        put(block, cursor, c.rot, 2u);
    if (m == 4u)
        put(block, cursor, c.sel, 1u);
    for (uint k = 0u; k < (ab != 0u ? 4u : 3u); ++k)
        for (uint j = 0u; j < n * 2u; ++j)
            put(block, cursor, endpoints[j][k], k == 3u ? ab : rb);
    if (pb != 0u)
        for (uint j = 0u; j < n * 2u; j += (m == 1u ? 2u : 1u))
            put(block, cursor, parity[j], 1u);
    for (uint i = 0u; i < 16u; ++i)
        put(block, cursor, idx[i], ib - uint(anchor(n, p, subsetAt(n, p, i)) == i));
    if (dp)
        for (uint i = 0u; i < 16u; ++i)
            put(block, cursor, idxA[i], jb - uint(i == 0u));
    return block;
}

void main()
{
    ivec2 base, last;
    int lod;
    uint index;
    if (!locateBlock(base, last, lod, index))
        return;

    for (int i = 0; i < 16; ++i)
    {
        ivec2 p = clamp(base + ivec2(i & 3, i >> 2), ivec2(0), last);
        px[i] = round(readPixel(p, lod) * 255.0);
    }

    Choice a, b;
    selectModes(a, b);
    float e;
    uvec4 block = encodeBlock(a, e);
#if PARTIAL
    if (b.err < 1e29)
    {
        float other;
        uvec4 trial = encodeBlock(b, other);
        if (other < e)
            block = trial;
    }
#endif
    blocks[index] = block;
}

)GLSL";

    // ---- BC4, BC5, BC3: the shared helpers, then the entry point of each kernel

    static const char* kBc4Helpers =
R"GLSL(
uvec2 packBc4(uint a0, uint a1, uvec2 idx48)
{
    // idx48.x = bits 0..31, idx48.y = bits 32..47 of the 3-bit index stream
    uint word0 = a0 | (a1 << 8u) | ((idx48.x & 0xFFFFu) << 16u);
    uint word1 = (idx48.x >> 16u) | (idx48.y << 16u);
    return uvec2(word0, word1);
}

void setIndex3(inout uvec2 bits, uint pixel, uint idx)
{
    uint v = idx & 7u;
    uint pos = pixel * 3u;
    if (pos < 32u)
    {
        bits.x |= v << pos;
        if (pos > 29u)
            bits.y |= v >> (32u - pos);
    }
    else
    {
        bits.y |= v << (pos - 32u);
    }
}

void buildPalette(uint a0, uint a1, out float pal[8])
{
    pal[0] = float(a0) / 255.0;
    pal[1] = float(a1) / 255.0;
    if (a0 > a1)
    {
        for (uint i = 1u; i <= 6u; ++i)
            pal[i + 1u] = ((7.0 - float(i)) * float(a0) + float(i) * float(a1)) / (7.0 * 255.0);
    }
    else
    {
        for (uint i = 1u; i <= 4u; ++i)
            pal[i + 1u] = ((5.0 - float(i)) * float(a0) + float(i) * float(a1)) / (5.0 * 255.0);
        pal[6] = 0.0;
        pal[7] = 1.0;
    }
}

float channelError(float v[16], uint a0, uint a1, uvec2 idx48)
{
    float pal[8];
    buildPalette(a0, a1, pal);
    float err = 0.0;
    for (uint i = 0u; i < 16u; ++i)
    {
        uint bit = i * 3u;
        uint idx;
        if (bit < 32u)
        {
            idx = (idx48.x >> bit) & 7u;
            if (bit > 29u)
                idx |= (idx48.y << (32u - bit)) & 7u;
        }
        else
            idx = (idx48.y >> (bit - 32u)) & 7u;
        float d = v[i] - pal[idx];
        err += d * d;
    }
    return err;
}

uvec2 assignAlphaIndices(float v[16], uint a0, uint a1)
{
    float pal[8];
    buildPalette(a0, a1, pal);
    uvec2 bits = uvec2(0u);
    for (uint i = 0u; i < 16u; ++i)
    {
        uint best = 0u;
        float bestD = 1e30;
        for (uint k = 0u; k < 8u; ++k)
        {
            float e = v[i] - pal[k];
            e = e * e;
            if (e < bestD)
            {
                bestD = e;
                best = k;
            }
        }
        setIndex3(bits, i, best);
    }
    return bits;
}

void encodeChannel(float v[16], uint refinements, out uint outA0, out uint outA1, out uvec2 outIdx)
{
    float vmin = v[0];
    float vmax = v[0];
    for (uint i = 1u; i < 16u; ++i)
    {
        vmin = min(vmin, v[i]);
        vmax = max(vmax, v[i]);
    }

    uint min8 = uint(clamp(vmin, 0.0, 1.0) * 255.0 + 0.5);
    uint max8 = uint(clamp(vmax, 0.0, 1.0) * 255.0 + 0.5);
    if (min8 > max8) { uint t = min8; min8 = max8; max8 = t; }

    // Candidate A: 8-alpha (a0 > a1)
    uint c0a = max8;
    uint c1a = min8;
    if (c0a == c1a)
    {
        if (c0a < 255u) c0a++; else if (c1a > 0u) c1a--;
    }
    if (c0a < c1a) { uint t = c0a; c0a = c1a; c1a = t; }
    uvec2 idxA = assignAlphaIndices(v, c0a, c1a);
    float errA = channelError(v, c0a, c1a, idxA);

    // Candidate B: 6-alpha (a0 <= a1) — better when 0/1 present
    uint c0b = min8;
    uint c1b = max8;
    if (c0b > c1b) { uint t = c0b; c0b = c1b; c1b = t; }
    uvec2 idxB = assignAlphaIndices(v, c0b, c1b);
    float errB = channelError(v, c0b, c1b, idxB);

    uint best0, best1;
    uvec2 bestIdx;
    float bestErr;
    if (errA <= errB)
    {
        best0 = c0a; best1 = c1a; bestIdx = idxA; bestErr = errA;
    }
    else
    {
        best0 = c0b; best1 = c1b; bestIdx = idxB; bestErr = errB;
    }

    // Bias refine: nudge endpoints ±1 and keep best (effort passes)
    for (uint r = 0u; r < refinements; ++r)
    {
        bool improved = false;
        for (int d0 = -1; d0 <= 1; ++d0)
        for (int d1 = -1; d1 <= 1; ++d1)
        {
            int na0 = int(best0) + d0;
            int na1 = int(best1) + d1;
            if (na0 < 0 || na0 > 255 || na1 < 0 || na1 > 255)
                continue;
            if (d0 == 0 && d1 == 0)
                continue;
            uint u0 = uint(na0);
            uint u1 = uint(na1);
            uvec2 nidx = assignAlphaIndices(v, u0, u1);
            float nerr = channelError(v, u0, u1, nidx);
            if (nerr + 1e-12 < bestErr)
            {
                bestErr = nerr;
                best0 = u0;
                best1 = u1;
                bestIdx = nidx;
                improved = true;
            }
        }
        if (!improved)
            break;
    }

    outA0 = best0;
    outA1 = best1;
    outIdx = bestIdx;
}
)GLSL";

    static const char* kBc4Interface =
R"GLSL(#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(binding = 0) uniform sampler2D uSrc;
layout(std430, binding = 1) writeonly restrict buffer Blocks { uvec2 blocks[]; };
layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint blocksX;
    uint channel;
    uint refinements;
} pc;
)GLSL";

    static const char* kBc4Main =
R"GLSL(
void main()
{
    uvec2 bc = gl_GlobalInvocationID.xy;
    if (bc.x >= pc.blocksX) return;
    uint blocksY = (pc.height + 3u) / 4u;
    if (bc.y >= blocksY) return;

    float v[16];
    ivec2 base = ivec2(bc) * 4;
    for (uint i = 0u; i < 16u; ++i)
    {
        ivec2 p = base + ivec2(int(i & 3u), int(i >> 2u));
        p = clamp(p, ivec2(0), ivec2(int(pc.width) - 1, int(pc.height) - 1));
        vec4 s = texelFetch(uSrc, p, 0);
        v[i] = (pc.channel == 0u) ? s.r : (pc.channel == 1u) ? s.g : (pc.channel == 2u) ? s.b : s.a;
    }

    uint a0, a1;
    uvec2 idx;
    encodeChannel(v, pc.refinements, a0, a1, idx);
    uint blockIndex = bc.y * pc.blocksX + bc.x;
    blocks[blockIndex] = packBc4(a0, a1, idx);
}
)GLSL";

    static const char* kBc5Interface =
R"GLSL(#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(binding = 0) uniform sampler2D uSrc;
layout(std430, binding = 1) writeonly restrict buffer Blocks { uvec4 blocks[]; };
layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint blocksX;
    uint channel; // unused
    uint refinements;
} pc;
)GLSL";

    static const char* kBc5Main =
R"GLSL(
void main()
{
    uvec2 bc = gl_GlobalInvocationID.xy;
    if (bc.x >= pc.blocksX) return;
    uint blocksY = (pc.height + 3u) / 4u;
    if (bc.y >= blocksY) return;

    float vr[16];
    float vg[16];
    ivec2 base = ivec2(bc) * 4;
    for (uint i = 0u; i < 16u; ++i)
    {
        ivec2 p = base + ivec2(int(i & 3u), int(i >> 2u));
        p = clamp(p, ivec2(0), ivec2(int(pc.width) - 1, int(pc.height) - 1));
        vec4 s = texelFetch(uSrc, p, 0);
        vr[i] = s.r;
        vg[i] = s.g;
    }

    uint a0, a1, b0, b1;
    uvec2 idxR, idxG;
    encodeChannel(vr, pc.refinements, a0, a1, idxR);
    encodeChannel(vg, pc.refinements, b0, b1, idxG);
    uvec2 br = packBc4(a0, a1, idxR);
    uvec2 bg = packBc4(b0, b1, idxG);
    uint blockIndex = bc.y * pc.blocksX + bc.x;
    blocks[blockIndex] = uvec4(br, bg);
}
)GLSL";

    static const char* kBc3Interface =
R"GLSL(#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(binding = 0) uniform sampler2D uSrc;
layout(std430, binding = 1) writeonly restrict buffer Blocks { uvec4 blocks[]; };
layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint blocksX;
    uint channel;
    uint refinements;
} pc;
)GLSL";

    static const char* kBc3Main =
R"GLSL(
vec3 expand565(uint c)
{
    float r = float((c >> 11) & 31u);
    float g = float((c >> 5) & 63u);
    float b = float(c & 31u);
    return vec3((r * 527.0 + 23.0) / 64.0, (g * 259.0 + 33.0) / 64.0, (b * 527.0 + 23.0) / 64.0) / 255.0;
}
uint pack565(vec3 c)
{
    c = clamp(c, 0.0, 1.0);
    return (uint(c.r * 31.0 + 0.5) << 11) | (uint(c.g * 63.0 + 0.5) << 5) | uint(c.b * 31.0 + 0.5);
}
void palette4(uint c0, uint c1, out vec3 pal[4])
{
    pal[0] = expand565(c0); pal[1] = expand565(c1);
    pal[2] = (2.0 * pal[0] + pal[1]) / 3.0;
    pal[3] = (pal[0] + 2.0 * pal[1]) / 3.0;
}
uint assignColor(vec3 pix[16], uint c0, uint c1)
{
    vec3 pal[4]; palette4(c0, c1, pal);
    uint mask = 0u;
    for (uint i = 0u; i < 16u; ++i)
    {
        uint best = 0u; float bestD = 1e30;
        for (uint k = 0u; k < 4u; ++k)
        {
            vec3 d = pix[i] - pal[k];
            float e = dot(d, d);
            if (e < bestD) { bestD = e; best = k; }
        }
        mask |= best << (i * 2u);
    }
    return mask;
}
float colorErr(vec3 pix[16], uint c0, uint c1, uint mask)
{
    vec3 pal[4]; palette4(c0, c1, pal);
    float err = 0.0;
    for (uint i = 0u; i < 16u; ++i)
    {
        uint idx = (mask >> (i * 2u)) & 3u;
        vec3 d = pix[i] - pal[idx];
        err += dot(d, d);
    }
    return err;
}
void refineColor(vec3 pix[16], uint mask, out uint oc0, out uint oc1)
{
    vec3 sum0 = vec3(0.0), sum1 = vec3(0.0);
    float w00 = 0.0, w01 = 0.0, w11 = 0.0;
    for (uint i = 0u; i < 16u; ++i)
    {
        uint idx = (mask >> (i * 2u)) & 3u;
        float a = 0.0, b = 0.0;
        if (idx == 0u) { a = 1.0; }
        else if (idx == 1u) { b = 1.0; }
        else if (idx == 2u) { a = 2.0/3.0; b = 1.0/3.0; }
        else { a = 1.0/3.0; b = 2.0/3.0; }
        sum0 += a * pix[i]; sum1 += b * pix[i];
        w00 += a*a; w01 += a*b; w11 += b*b;
    }
    float det = w00 * w11 - w01 * w01;
    vec3 e0, e1;
    if (abs(det) < 1e-8) { e0 = (sum0+sum1) / max(w00+2.0*w01+w11, 1e-8); e1 = e0; }
    else { e0 = (w11*sum0 - w01*sum1)/det; e1 = (w00*sum1 - w01*sum0)/det; }
    oc0 = pack565(e0); oc1 = pack565(e1);
}

void main()
{
    uvec2 bc = gl_GlobalInvocationID.xy;
    if (bc.x >= pc.blocksX) return;
    uint blocksY = (pc.height + 3u) / 4u;
    if (bc.y >= blocksY) return;

    vec3 pix[16];
    float alpha[16];
    ivec2 base = ivec2(bc) * 4;
    for (uint i = 0u; i < 16u; ++i)
    {
        ivec2 p = base + ivec2(int(i & 3u), int(i >> 2u));
        p = clamp(p, ivec2(0), ivec2(int(pc.width) - 1, int(pc.height) - 1));
        vec4 s = texelFetch(uSrc, p, 0);
        pix[i] = s.rgb;
        alpha[i] = s.a;
    }

    // --- BC1-style color ---
    vec3 mean = vec3(0.0);
    for (uint i = 0u; i < 16u; ++i) mean += pix[i];
    mean /= 16.0;
    mat3 cov = mat3(0.0);
    for (uint i = 0u; i < 16u; ++i)
    {
        vec3 d = pix[i] - mean;
        cov[0] += d * d.x; cov[1] += d * d.y; cov[2] += d * d.z;
    }
    vec3 axis = vec3(cov[0][0], cov[1][1], cov[2][2]);
    if (dot(axis, axis) < 1e-12) axis = vec3(1,0,0); else axis = normalize(axis);
    for (uint it = 0u; it < 4u; ++it)
    {
        vec3 v = cov * axis;
        float len2 = dot(v, v);
        if (len2 < 1e-20) break;
        axis = v * inversesqrt(len2);
    }
    float minDot = 1e30, maxDot = -1e30;
    vec3 minC = mean, maxC = mean;
    for (uint i = 0u; i < 16u; ++i)
    {
        float t = dot(pix[i] - mean, axis);
        if (t < minDot) { minDot = t; minC = pix[i]; }
        if (t > maxDot) { maxDot = t; maxC = pix[i]; }
    }
    uint c0 = pack565(maxC);
    uint c1 = pack565(minC);
    if (c0 < c1) { uint t = c0; c0 = c1; c1 = t; }
    else if (c0 == c1) { if (c0 < 0xFFFFu) c0++; else if (c1 > 0u) c1--; }
    uint mask = assignColor(pix, c0, c1);
    float bestErr = colorErr(pix, c0, c1, mask);
    for (uint r = 0u; r < pc.refinements; ++r)
    {
        uint nc0, nc1;
        refineColor(pix, mask, nc0, nc1);
        if (nc0 < nc1) { uint t = nc0; nc0 = nc1; nc1 = t; }
        else if (nc0 == nc1) { if (nc0 < 0xFFFFu) nc0++; else if (nc1 > 0u) nc1--; }
        uint nmask = assignColor(pix, nc0, nc1);
        float nerr = colorErr(pix, nc0, nc1, nmask);
        if (nerr + 1e-8 < bestErr) { bestErr = nerr; c0 = nc0; c1 = nc1; mask = nmask; }
        else break;
    }
    uvec2 colorBlock = uvec2(c0 | (c1 << 16), mask);

    // --- BC4 alpha ---
    uint a0, a1;
    uvec2 aidx;
    encodeChannel(alpha, pc.refinements, a0, a1, aidx);
    uvec2 alphaBlock = packBc4(a0, a1, aidx);

    // BC3 layout: alpha (8) then color (8)
    uint blockIndex = bc.y * pc.blocksX + bc.x;
    blocks[blockIndex] = uvec4(alphaBlock, colorBlock);
}
)GLSL";

    // The body of BC4, BC5 and BC3 is the helpers followed by the entry point.
    static std::string_view makeBc4FamilyBody(std::string& storage, const char* main)
    {
        storage = std::string(kBc4Helpers) + main;
        return storage;
    }

    // ---- ASTC Fast. Adjacent literals: MSVC rejects a raw string past 16380 characters.

    static const char* kAstcFastInterface =
R"GLSL(
#version 450
/*
    ASTC 4x4 LDR RGB compute — niepp path.
    Port of niepp/astc_encoder (MIT). See info/LICENSE-ASTC.md.
*/
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(binding = 0) uniform sampler2D uSrc;
layout(std430, binding = 1) writeonly buffer Blocks {
    uvec4 blocks[];
};

layout(push_constant) uniform Push {
    uint width;
    uint height;
    uint blocksX;
    uint _pad;
} u;
)GLSL";

    static const char* kAstcFastBody =
R"GLSL(
#define DIM 4
#define BLOCK_SIZE 16
#define BLOCK_BYTES 16
#define X_GRIDS 4
#define Y_GRIDS 4
#define SMALL_VALUE 0.00001
#define CEM_LDR_RGB_DIRECT 8
#define CEM_LDR_RGBA_DIRECT 12
#define HAS_ALPHA 1
#define IS_NORMALMAP 0
#define BLOCK_6X6 0
#define QUANT_2 0
#define QUANT_3 1
#define QUANT_4 2
#define QUANT_5 3
#define QUANT_6 4
#define QUANT_8 5
#define QUANT_10 6
#define QUANT_12 7
#define QUANT_16 8
#define QUANT_20 9
#define QUANT_24 10
#define QUANT_32 11
#define QUANT_40 12
#define QUANT_48 13
#define QUANT_64 14
#define QUANT_80 15
#define QUANT_96 16
#define QUANT_128 17
#define QUANT_160 18
#define QUANT_192 19
#define QUANT_256 20
#define QUANT_MAX 21
#define WEIGHT_QUANTIZE_NUM 32


// from [ARM:astc-encoder] quantization_and_transfer_table quant_and_xfer_tables
#define WEIGHT_QUANTIZE_NUM 32
const int scramble_table[12 * WEIGHT_QUANTIZE_NUM] = {
	// quantization method 0, range 0..1
	//{
		0, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 1, range 0..2
	//{
		0, 1, 2,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 2, range 0..3
	//{
		0, 1, 2, 3,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 3, range 0..4
	//{
		0, 1, 2, 3, 4,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 4, range 0..5
	//{
		0, 2, 4, 5, 3, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 5, range 0..7
	//{
		0, 1, 2, 3, 4, 5, 6, 7,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 6, range 0..9
	//{
		0, 2, 4, 6, 8, 9, 7, 5, 3, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 7, range 0..11
	//{
		0, 4, 8, 2, 6, 10, 11, 7, 3, 9, 5, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 8, range 0..15
	//{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 9, range 0..19
	//{
		0, 4, 8, 12, 16, 2, 6, 10, 14, 18, 19, 15, 11, 7, 3, 17, 13, 9, 5, 1,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 10, range 0..23
	//{
		0, 8, 16, 2, 10, 18, 4, 12, 20, 6, 14, 22, 23, 15, 7, 21, 13, 5, 19,
		11, 3, 17, 9, 1, 0, 0, 0, 0, 0, 0, 0, 0,
	//},
	// quantization method 11, range 0..31
	//{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
		20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
	//}

};


 /**
  * Table that describes the number of trits or quints along with bits required
  * for storing each range.
  */
const int bits_trits_quints_table[QUANT_MAX * 3] =
{
	1, 0, 0,  // RANGE_2
	0, 1, 0,  // RANGE_3
	2, 0, 0,  // RANGE_4
	0, 0, 1,  // RANGE_5
	1, 1, 0,  // RANGE_6
	3, 0, 0,  // RANGE_8
	1, 0, 1,  // RANGE_10
	2, 1, 0,  // RANGE_12
	4, 0, 0,  // RANGE_16
	2, 0, 1,  // RANGE_20
	3, 1, 0,  // RANGE_24
	5, 0, 0,  // RANGE_32
	3, 0, 1,  // RANGE_40
	4, 1, 0,  // RANGE_48
	6, 0, 0,  // RANGE_64
	4, 0, 1,  // RANGE_80
	5, 1, 0,  // RANGE_96
	7, 0, 0,  // RANGE_128
	5, 0, 1,  // RANGE_160
	6, 1, 0,  // RANGE_192
	8, 0, 0   // RANGE_256
};

const int integer_from_trits[243] =
{
	0,1,2,    4,5,6,    8,9,10, 
	16,17,18, 20,21,22, 24,25,26,
	3,7,15,   19,23,27, 12,13,14, 
	32,33,34, 36,37,38, 40,41,42,
	48,49,50, 52,53,54, 56,57,58,
	35,39,47, 51,55,59, 44,45,46, 
	64,65,66, 68,69,70, 72,73,74,
	80,81,82, 84,85,86, 88,89,90,
	67,71,79, 83,87,91, 76,77,78,

	128,129,130, 132,133,134, 136,137,138,
	144,145,146, 148,149,150, 152,153,154,
	131,135,143, 147,151,155, 140,141,142,
	160,161,162, 164,165,166, 168,169,170,
	176,177,178, 180,181,182, 184,185,186,
	163,167,175, 179,183,187, 172,173,174,
	192,193,194, 196,197,198, 200,201,202,
	208,209,210, 212,213,214, 216,217,218,
	195,199,207, 211,215,219, 204,205,206,

	96,97,98, 	 100,101,102, 104,105,106,
	112,113,114, 116,117,118, 120,121,122,
	99,103,111,  115,119,123, 108,109,110, 
	224,225,226, 228,229,230, 232,233,234,
	240,241,242, 244,245,246, 248,249,250,
	227,231,239, 243,247,251, 236,237,238,
	28,29,30, 	 60,61,62, 	  92,93,94, 
	156,157,158, 188,189,190, 220,221,222,
	31,63,127, 	 159,191,255, 252,253,254,

};

const int integer_from_quints[125] =
{
	0,1,2,3,4, 			8,9,10,11,12, 			16,17,18,19,20,			24,25,26,27,28, 		5,13,21,29,6,
	32,33,34,35,36, 	40,41,42,43,44, 		48,49,50,51,52, 		56,57,58,59,60, 		37,45,53,61,14,	
	64,65,66,67,68, 	72,73,74,75,76, 		80,81,82,83,84, 		88,89,90,91,92, 		69,77,85,93,22,
	96,97,98,99,100, 	104,105,106,107,108,	112,113,114,115,116,	120,121,122,123,124, 	101,109,117,125,30,	
	102,103,70,71,38, 	110,111,78,79,46, 		118,119,86,87,54, 		126,127,94,95,62, 		39,47,55,63,31
};


// Compute the number of bits required to store a number of items in a specific
// range using the bounded integer sequence encoding.
uint compute_ise_bitcount(uint items, int range)
{
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];

	if (trits != 0u)
	{
		return ((8 + 5 * bits) * items + 4) / 5;
	}

	if (quints != 0u)
	{
		return ((7 + 3 * bits) * items + 2) / 3;
	}

	return items * bits;
}


// 把number的低bitcount位写到bytes的bitoffset偏移处开始的位置
// number must be <= 255; bitcount must be <= 8
void orbits8_ptr(inout uvec4 outputs, inout uint bitoffset, uint number, uint bitcount)
{
	//bitcount = clamp(bitcount, 0, 8);
	//number &= (1u << bitcount) - 1u;
	uint newpos = bitoffset + bitcount;

	uint nidx = newpos >> 5;
	uint uidx = bitoffset >> 5;
	uint bit_idx = bitoffset & 31;

	uint bytes[4] = {outputs.x, outputs.y, outputs.z, outputs.w};
	bytes[uidx] |= (number << bit_idx);
	bytes[uidx + 1] |= (nidx > uidx) ? (number >> (32 - bit_idx)) : 0;

	outputs.x = bytes[0];
	outputs.y = bytes[1];
	outputs.z = bytes[2];
	outputs.w = bytes[3];

	bitoffset = newpos;

}

void split_high_low(uint n, uint i, out int high, out uint low)
{
	uint low_mask = ((1u << i) - 1u);
	low = n & low_mask;
	high = int((n >> i) & 0xFFu);
}

/**
 * Reverse bits of a byte.
 */
uint reverse_byte(uint p)
{
	p = ((p & 0xFu) << 4) | ((p >> 4) & 0xFu);
	p = ((p & 0x33u) << 2) | ((p >> 2) & 0x33u);
	p = ((p & 0x55u) << 1) | ((p >> 1) & 0x55u);
	return p;
}

/**
 * Encode a group of 5 numbers using trits and bits.
 */
void encode_trits(uint bitcount,
	uint b0,
	uint b1,
	uint b2,
	uint b3,
	uint b4,
	inout uvec4 outputs, inout uint outpos)
{
	int t0, t1, t2, t3, t4;
	uint m0, m1, m2, m3, m4;

	split_high_low(b0, bitcount, t0, m0);
	split_high_low(b1, bitcount, t1, m1);
	split_high_low(b2, bitcount, t2, m2);
	split_high_low(b3, bitcount, t3, m3);
	split_high_low(b4, bitcount, t4, m4);

	uint packhigh = integer_from_trits[t4 * 81 + t3 * 27 + t2 * 9 + t1 * 3 + t0];

	orbits8_ptr(outputs, outpos, m0, bitcount);
	orbits8_ptr(outputs, outpos, packhigh & 3, 2);

	orbits8_ptr(outputs, outpos, m1, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 2) & 3, 2);

	orbits8_ptr(outputs, outpos, m2, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 4) & 1, 1);

	orbits8_ptr(outputs, outpos, m3, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 5) & 3, 2);

	orbits8_ptr(outputs, outpos, m4, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 7) & 1, 1);

}

/**
 * Encode a group of 3 numbers using quints and bits.
 */
void encode_quints(uint bitcount,
	uint b0,
	uint b1,
	uint b2,
	inout uvec4 outputs, inout uint outpos)
{
	int q0, q1, q2;
	uint m0, m1, m2;

	split_high_low(b0, bitcount, q0, m0);
	split_high_low(b1, bitcount, q1, m1);
	split_high_low(b2, bitcount, q2, m2);

	uint packhigh = integer_from_quints[q2 * 25 + q1 * 5 + q0];

	orbits8_ptr(outputs, outpos, m0, bitcount);	
	orbits8_ptr(outputs, outpos, packhigh & 7, 3);
	
	orbits8_ptr(outputs, outpos, m1, bitcount);	
	orbits8_ptr(outputs, outpos, (packhigh >> 3) & 3, 2);
	
	orbits8_ptr(outputs, outpos, m2, bitcount);
	orbits8_ptr(outputs, outpos, (packhigh >> 5) & 3, 2);

}

void bise_endpoints(uint numbers[8], int range, inout uvec4 outputs)
{
	uint bitpos = 0;
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];

#if HAS_ALPHA
	int count = 8;
#else
	int count = 6;
#endif

	if (trits == 1u)
	{
		encode_trits(bits, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], outputs, bitpos);
		encode_trits(bits, numbers[5], numbers[6], numbers[7], 0u, 0u, outputs, bitpos);
		bitpos = ((8 + 5 * bits) * count + 4) / 5;
	}
	else if (quints == 1u)
	{
		encode_quints(bits, numbers[0], numbers[1], numbers[2], outputs, bitpos);
		encode_quints(bits, numbers[3], numbers[4], numbers[5], outputs, bitpos);
		encode_quints(bits, numbers[6], numbers[7], 0u, outputs, bitpos);
		bitpos = ((7 + 3 * bits) * count + 2) / 3;
	}
	else
	{
		for (int i = 0; i < count; ++i)
		{
			orbits8_ptr(outputs, bitpos, numbers[i], bits);
		}
	}

}

void bise_weights(uint numbers[16], int range, inout uvec4 outputs)
{
	uint bitpos = 0;
	uint bits = bits_trits_quints_table[range * 3 + 0];
	uint trits = bits_trits_quints_table[range * 3 + 1];
	uint quints = bits_trits_quints_table[range * 3 + 2];

	if (trits == 1u)
	{
		encode_trits(bits, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], outputs, bitpos);
		encode_trits(bits, numbers[5], numbers[6], numbers[7], numbers[8], numbers[9], outputs, bitpos);
		encode_trits(bits, numbers[10], numbers[11], numbers[12], numbers[13], numbers[14], outputs, bitpos);
		encode_trits(bits, numbers[15], 0, 0, 0u, 0u, outputs, bitpos);
		bitpos = ((8 + 5 * bits) * 16 + 4) / 5;
	}
	else if (quints == 1u)
	{
		encode_quints(bits, numbers[0], numbers[1], numbers[2], outputs, bitpos);
		encode_quints(bits, numbers[3], numbers[4], numbers[5], outputs, bitpos);
		encode_quints(bits, numbers[6], numbers[7], numbers[8], outputs, bitpos);
		encode_quints(bits, numbers[9], numbers[10], numbers[11], outputs, bitpos);
		encode_quints(bits, numbers[12], numbers[13], numbers[14], outputs, bitpos);
		encode_quints(bits, numbers[15], 0u, 0u, outputs, bitpos);
		bitpos = ((7 + 3 * bits) * 16 + 2) / 3;
	}
	else
	{
		for (int i = 0; i < 16; ++i)
		{
			orbits8_ptr(outputs, bitpos, numbers[i], bits);
		}
	}

}




//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// calc the dominant axis
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
void swap(inout vec4 lhs, inout vec4 rhs)
{
	vec4 tmp = lhs;
	lhs = rhs;
	rhs = tmp;
}

vec4 eigen_vector(mat4 m)
{
	// calc the max eigen value by iteration
	vec4 v = vec4(0.26726, 0.80178, 0.53452, 0.0);
	for (int i = 0; i < 8; ++i)
	{
		v = (m * v);
		if (length(v) < SMALL_VALUE) {
			return v;
		}
		v = normalize(m * v);
	}
	return v;
}

void find_min_max(vec4 texels[BLOCK_SIZE], vec4 pt_mean, vec4 vec_k, out vec4 e0, out vec4 e1)
{
	float a = 1e31;
	float b = -1e31;
	for (int i = 0; i < BLOCK_SIZE; ++i)
	{
		vec4 texel = texels[i] - pt_mean;
		float t = dot(texel, vec_k);
		a = min(a, t);
		b = max(b, t);
	}

	e0 = clamp(vec_k * a + pt_mean, 0.0, 255.0);
	e1 = clamp(vec_k * b + pt_mean, 0.0, 255.0);

	// if the direction-vector ends up pointing from light to dark, FLIP IT!
	// this will make the first endpoint the darkest one.
	vec4 e0u = round(e0);
	vec4 e1u = round(e1);
	if (e0u.x + e0u.y + e0u.z > e1u.x + e1u.y + e1u.z)
	{
		swap(e0, e1);
	}

#if !HAS_ALPHA
	e0.a = 255.0;
	e1.a = 255.0;
#endif

}

void principal_component_analysis(vec4 texels[BLOCK_SIZE], out vec4 e0, out vec4 e1)
{
	int i = 0;
	vec4 pt_mean = vec4(0.0);
	for (i = 0; i < BLOCK_SIZE; ++i)
	{
		pt_mean += texels[i];
	}
	pt_mean /= BLOCK_SIZE;

	mat4 cov = mat4(0.0);
	float s = 0;
	for (int k = 0; k < BLOCK_SIZE; ++k)
	{
		vec4 texel = texels[k] - pt_mean;
		for (i = 0; i < 4; ++i)
		{
			for (int j = 0; j < 4; ++j)
			{
				cov[i][j] += texel[i] * texel[j];
			}
		}
	}
	cov /= BLOCK_SIZE - 1;

	vec4 vec_k = eigen_vector(cov);

	find_min_max(texels, pt_mean, vec_k, e0, e1);

}

void max_accumulation_pixel_direction(vec4 texels[BLOCK_SIZE], out vec4 e0, out vec4 e1)
{
	int i = 0;
	vec4 pt_mean = vec4(0.0);
	for (i = 0; i < BLOCK_SIZE; ++i)
	{
		pt_mean += texels[i];
	}
	pt_mean /= BLOCK_SIZE;

	vec4 sum_r = vec4(0.0);
	vec4 sum_g = vec4(0.0);
	vec4 sum_b = vec4(0.0);
	vec4 sum_a = vec4(0.0);
	for (i = 0; i < BLOCK_SIZE; ++i)
	{
		vec4 dt = texels[i] - pt_mean;
		sum_r += (dt.x > 0) ? dt : vec4(0.0);
		sum_g += (dt.y > 0) ? dt : vec4(0.0);
		sum_b += (dt.z > 0) ? dt : vec4(0.0);
		sum_a += (dt.w > 0) ? dt : vec4(0.0);
	}

	float dot_r = dot(sum_r, sum_r);
	float dot_g = dot(sum_g, sum_g);
	float dot_b = dot(sum_b, sum_b);
	float dot_a = dot(sum_a, sum_a);

	float maxdot = dot_r;
	vec4 vec_k = sum_r;

	if (dot_g > maxdot)
	{
		vec_k = sum_g;
		maxdot = dot_g;
	}

	if (dot_b > maxdot)
	{
		vec_k = sum_b;
		maxdot = dot_b;
	}

#if HAS_ALPHA
	if (dot_a > maxdot)
	{
		vec_k = sum_a;
		maxdot = dot_a;
	}
#endif

	// safe normalize
	float lenk = length(vec_k);
	vec_k = (lenk < SMALL_VALUE) ? vec_k : normalize(vec_k);

	find_min_max(texels, pt_mean, vec_k, e0, e1);

}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// quantize & unquantize the endpoints
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// for QUANT_256 quantization
void encode_color(uint qm_index, vec4 e0, vec4 e1, out uint endpoint_quantized[8])
{
	uvec4 e0q = uvec4(round(e0));
	uvec4 e1q = uvec4(round(e1));
	endpoint_quantized[0] = e0q.r;
)GLSL"
R"GLSL(	endpoint_quantized[1] = e1q.r;
	endpoint_quantized[2] = e0q.g;
	endpoint_quantized[3] = e1q.g;
	endpoint_quantized[4] = e0q.b;
	endpoint_quantized[5] = e1q.b;
	endpoint_quantized[6] = e0q.a;
	endpoint_quantized[7] = e1q.a;
}

void decode_color(uint qm_index, uint endpoint_quantized[8], out vec4 e0, out vec4 e1)
{
	e0 = vec4(endpoint_quantized[0], endpoint_quantized[2], endpoint_quantized[4], endpoint_quantized[6]);
	e1 = vec4(endpoint_quantized[1], endpoint_quantized[3], endpoint_quantized[5], endpoint_quantized[7]);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// calculate quantized weights
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
uint quantize_weight(uint weight_range, float weight)
{
	uint q = uint(round(weight * float(weight_range)));
	return clamp(q, 0, weight_range);
}

float unquantize_weight(uint weight_range, uint qw)
{
	float w = 1.0 * qw / weight_range;
	return clamp(w, 0.0, 1.0);
}

const uvec4 idx_grids[16] = {
	uvec4(0, 1, 6, 7),
	uvec4(1, 2, 7, 8),
	uvec4(3, 4, 9, 10),
	uvec4(4, 5, 10, 11),
	uvec4(6, 7, 12, 13),
	uvec4(7, 8, 13, 14),
	uvec4(9, 10, 15, 16),
	uvec4(10, 11, 16, 17),
	uvec4(18, 19, 24, 25),
	uvec4(19, 20, 25, 26),
	uvec4(21, 22, 27, 28),
	uvec4(22, 23, 28, 29),
	uvec4(24, 25, 30, 31),
	uvec4(25, 26, 31, 32),
	uvec4(27, 28, 33, 34),
	uvec4(28, 29, 34, 35),
};

const vec4 wt_grids[16] = {
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.444, 0.222, 0.222, 0.111),
	vec4(0.222, 0.444, 0.111, 0.222),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
	vec4(0.222, 0.111, 0.444, 0.222),
	vec4(0.111, 0.222, 0.222, 0.444),
};


vec4 sample_texel(vec4 texels[BLOCK_SIZE], uvec4 index, vec4 coff)
{
	vec4 sum = texels[index.x] * coff.x;
	sum += texels[index.y] * coff.y;
	sum += texels[index.z] * coff.z;
	sum += texels[index.w] * coff.w;
	return sum;
}

void calculate_normal_weights(vec4 texels[BLOCK_SIZE],
	vec4 ep0,
	vec4 ep1,
	out float projw[X_GRIDS * Y_GRIDS])
{
	int i = 0;
	vec4 vec_k = ep1 - ep0;
	if (length(vec_k) < SMALL_VALUE)
	{
		for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
		{
			projw[i] = 0;
		}
	}
	else
	{
		vec_k = normalize(vec_k);
		float minw = 1e31;
		float maxw = -1e31;
#if BLOCK_6X6

/* bilinear interpolation: GirdSize is 4，BlockSize is 6

	0     1     2     3     4     5
|-----|-----|-----|-----|-----|-----|
|--------|--------|--------|--------|
    0        1        2        3
*/
		for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
		{
			vec4 sum = sample_texel(texels, idx_grids[i], wt_grids[i]);
			float w = dot(vec_k, sum - ep0);
			minw = min(w, minw);
			maxw = max(w, maxw);
			projw[i] = w;
		}
#else
		// ensure "X_GRIDS * Y_GRIDS == BLOCK_SIZE"
		for (i = 0; i < BLOCK_SIZE; ++i)
		{
			vec4 texel = texels[i];
			float w = dot(vec_k, texel - ep0);
			minw = min(w, minw);
			maxw = max(w, maxw);
			projw[i] = w;
		}
#endif

		float invlen = maxw - minw;
		invlen = max(SMALL_VALUE, invlen);
		invlen = 1.0 / invlen;
		for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
		{
			projw[i] = (projw[i] - minw) * invlen;
		}
	}
}

void quantize_weights(float projw[X_GRIDS * Y_GRIDS],
	uint weight_range,
	out uint weights[X_GRIDS * Y_GRIDS])
{
	for (int i = 0; i < X_GRIDS * Y_GRIDS; ++i)
	{
		weights[i] = quantize_weight(weight_range, projw[i]);
	}
}

void calculate_quantized_weights(vec4 texels[BLOCK_SIZE],
	uint weight_range,
	vec4 ep0,
	vec4 ep1,
	out uint weights[X_GRIDS * Y_GRIDS])
{
	float projw[X_GRIDS * Y_GRIDS];
	calculate_normal_weights(texels, ep0, ep1, projw);
	quantize_weights(projw, weight_range, weights);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// encode single partition
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// candidate blockmode uvec4(weights quantmethod, endpoints quantmethod, weights range, endpoints quantmethod index of table)

uvec4 assemble_block(uint blockmode, uint color_endpoint_mode, uint partition_count, uint partition_index, uvec4 ep_ise, uvec4 wt_ise)
{
	uvec4 phy_blk = uvec4(0, 0, 0, 0);
	// weights ise
	phy_blk.w |= reverse_byte(wt_ise.x & 0xFF) << 24;
	phy_blk.w |= reverse_byte((wt_ise.x >> 8) & 0xFF) << 16;
	phy_blk.w |= reverse_byte((wt_ise.x >> 16) & 0xFF) << 8;
	phy_blk.w |= reverse_byte((wt_ise.x >> 24) & 0xFF);

	phy_blk.z |= reverse_byte(wt_ise.y & 0xFF) << 24;
	phy_blk.z |= reverse_byte((wt_ise.y >> 8) & 0xFF) << 16;
	phy_blk.z |= reverse_byte((wt_ise.y >> 16) & 0xFF) << 8;
	phy_blk.z |= reverse_byte((wt_ise.y >> 24) & 0xFF);

	phy_blk.y |= reverse_byte(wt_ise.z & 0xFF) << 24;
	phy_blk.y |= reverse_byte((wt_ise.z >> 8) & 0xFF) << 16;
	phy_blk.y |= reverse_byte((wt_ise.z >> 16) & 0xFF) << 8;
	phy_blk.y |= reverse_byte((wt_ise.z >> 24) & 0xFF);

	// blockmode & partition count
	phy_blk.x = blockmode; // blockmode is 11 bit

	//if (partition_count > 1)
	//{
	//	uint endpoint_offset = 29;
	//	uint cem_bits = 6;
	//	uint bitpos = 13;
	//	orbits8_ptr(phy_blk, bitpos, partition_count - 1, 2);
	//	orbits8_ptr(phy_blk, bitpos, partition_index & 63, 6);
	//	orbits8_ptr(phy_blk, bitpos, partition_index >> 6, 4);
	//  ...
	//}

	// cem: color_endpoint_mode is 4 bit
	phy_blk.x |= (color_endpoint_mode & 0xFu) << 13;

	// endpoints start from ( multi_part ? bits 29 : bits 17 )
	phy_blk.x |= (ep_ise.x & 0x7FFF) << 17;
	phy_blk.y = ((ep_ise.x >> 15) & 0x1FFFF);
	phy_blk.y |= (ep_ise.y & 0x7FFF) << 17;
	phy_blk.z |= ((ep_ise.y >> 15) & 0x1FFFF);

	return phy_blk;

}

uint assemble_blockmode(uint weight_quantmethod)
{
/*
	the first row of "Table C.2.8 - 2D Block Mode Layout".
	------------------------------------------------------------------------
	10  9   8   7   6   5   4   3   2   1   0   Width Height Notes
	------------------------------------------------------------------------
	D   H     B       A     R0  0   0   R2  R1  B + 4   A + 2
*/

	uint a = (Y_GRIDS - 2) & 0x3;
	uint b = (X_GRIDS - 4) & 0x3;

	uint d = 0;  // dual plane

	// more details from "Table C.2.7 - Weight Range Encodings"	
	uint h = (weight_quantmethod < 6) ? 0 : 1;	// "a precision bit H"
	uint r = (weight_quantmethod % 6) + 2;		// "The weight ranges are encoded using a 3 bit value R"

	// block mode
	uint blockmode = (r >> 1) & 0x3;
	blockmode |= (r & 0x1) << 4;
	blockmode |= (a & 0x3) << 5;
	blockmode |= (b & 0x3) << 7;
	blockmode |= h << 9;
	blockmode |= d << 10;
	return blockmode;
}

uvec4 endpoint_ise(uint colorquant_index, vec4 ep0, vec4 ep1, uint endpoint_quantmethod)
{
	// encode endpoints
	uint ep_quantized[8];
	encode_color(colorquant_index, ep0, ep1, ep_quantized);
#if !HAS_ALPHA
	ep_quantized[6] = 0;
	ep_quantized[7] = 0;
#endif

	// endpoints quantized ise encode
	uvec4 ep_ise = uvec4(0u);
	bise_endpoints(ep_quantized, int(endpoint_quantmethod), ep_ise);
	return ep_ise;
}

uvec4 weight_ise(vec4 texels[BLOCK_SIZE], uint weight_range, vec4 ep0, vec4 ep1, uint  weight_quantmethod)
{
	int i = 0;
	// encode weights
	uint wt_quantized[X_GRIDS * Y_GRIDS];
	calculate_quantized_weights(texels, weight_range, ep0, ep1, wt_quantized);

	for (i = 0; i < X_GRIDS * Y_GRIDS; ++i)
	{
		int w = int(weight_quantmethod) * WEIGHT_QUANTIZE_NUM + int(wt_quantized[i]);
		wt_quantized[i] = uint(scramble_table[w]);
	}

	// weights quantized ise encode
	uvec4 wt_ise = uvec4(0u);
	bise_weights(wt_quantized, int(weight_quantmethod), wt_ise);
	return wt_ise;
}

// LDR void-extent / constant-color (coords = all 1s). UNORM16 = byte-replicated 8-bit.
uvec4 pack_void_extent_ldr(uint r, uint g, uint b, uint a)
{
	uint r16 = r | (r << 8);
	uint g16 = g | (g << 8);
	uint b16 = b | (b << 8);
	uint a16 = a | (a << 8);
	return uvec4(0xFFFFFDFCu, 0xFFFFFFFFu, r16 | (g16 << 16), b16 | (a16 << 16));
}

bool block_is_constant(vec4 texels[BLOCK_SIZE], out uvec4 color8)
{
	uvec4 c0 = uvec4(round(clamp(texels[0], vec4(0.0), vec4(255.0))));
#if !HAS_ALPHA
	c0.a = 255u;
#endif
	for (int i = 1; i < BLOCK_SIZE; ++i)
	{
		uvec4 c = uvec4(round(clamp(texels[i], vec4(0.0), vec4(255.0))));
#if !HAS_ALPHA
		c.a = 255u;
#endif
		if (any(notEqual(c, c0)))
			return false;
	}
	color8 = c0;
	return true;
}

uvec4 encode_block(vec4 texels[BLOCK_SIZE])
{
	uvec4 solid;
	if (block_is_constant(texels, solid))
		return pack_void_extent_ldr(solid.r, solid.g, solid.b, solid.a);

	vec4 ep0, ep1;
	principal_component_analysis(texels, ep0, ep1);

	// Fast single-mode: QUANT_12 weights + QUANT_256 endpoints.
#if HAS_ALPHA
	uvec4 best_blockmode = uvec4(QUANT_6, QUANT_256, 6, 7);
#else
	uvec4 best_blockmode = uvec4(QUANT_12, QUANT_256, 12, 7);
#endif

	uint weight_quantmethod = best_blockmode.x;
	uint endpoint_quantmethod = best_blockmode.y;
	uint weight_range = best_blockmode.z;
	uint colorquant_index = best_blockmode.w;

	uint blockmode = assemble_blockmode(weight_quantmethod);
	uvec4 ep_ise = endpoint_ise(colorquant_index, ep0, ep1, endpoint_quantmethod);
	uvec4 wt_ise = weight_ise(texels, weight_range - 1, ep0, ep1, weight_quantmethod);

#if HAS_ALPHA
	uint color_endpoint_mode = CEM_LDR_RGBA_DIRECT;
#else
	uint color_endpoint_mode = CEM_LDR_RGB_DIRECT;
#endif
	return assemble_block(blockmode, color_endpoint_mode, 1, 0, ep_ise, wt_ise);
}



void main()
{
    uint bx = gl_GlobalInvocationID.x;
    uint by = gl_GlobalInvocationID.y;
    if (bx >= u.blocksX) return;
    uint blocksY = (u.height + uint(DIM) - 1u) / uint(DIM);
    if (by >= blocksY) return;

    vec4 texels[BLOCK_SIZE];
    for (int k = 0; k < BLOCK_SIZE; ++k)
    {
        int y = k / DIM;
        int x = k - y * DIM;
        ivec2 pixelPos = ivec2(int(bx) * DIM + x, int(by) * DIM + y);
        pixelPos = clamp(pixelPos, ivec2(0), ivec2(int(u.width) - 1, int(u.height) - 1));
        texels[k] = texelFetch(uSrc, pixelPos, 0) * 255.0;
    }
    uint blockID = by * u.blocksX + bx;
    blocks[blockID] = encode_block(texels);
}

)GLSL";

} // namespace

    BlockKernel getBc7Kernel()
    {
        static const std::string body = std::string(kBc7Locate) + kBc7Mode6;
        return { kBc7Interface, body };
    }

    BlockKernel getBc7HighKernel()
    {
        static const std::string body = std::string(kBc7Locate) + kBc7High;
        return { kBc7Interface, body };
    }

    BlockKernel getBc4Kernel()
    {
        static std::string body;
        static const std::string_view view = makeBc4FamilyBody(body, kBc4Main);
        return { kBc4Interface, view };
    }

    BlockKernel getBc5Kernel()
    {
        static std::string body;
        static const std::string_view view = makeBc4FamilyBody(body, kBc5Main);
        return { kBc5Interface, view };
    }

    BlockKernel getBc3Kernel()
    {
        static std::string body;
        static const std::string_view view = makeBc4FamilyBody(body, kBc3Main);
        return { kBc3Interface, view };
    }

    BlockKernel getAstcFastKernel()
    {
        return { kAstcFastInterface, kAstcFastBody };
    }

} // namespace mango::image
