// Shared by the compute blur shaders of GEVulkanPostProcessing effects (glow
// outline, light scattering and bloom), the wrappers (blur_hdr.comp and
// blur_unorm.comp) only choose the format of the storage image.
//
// The including shader must define BLUR_FORMAT (the format qualifier of the
// storage image) and then calls blurMain() from main(). It defines BLUR_UP_ADD
// if it uses BLUR_MODE_UP_ADD (the descriptor set has u_dst_read too).
//
// Every mode reads only inside m_src_rect, which is the rect of one viewport
// (camera) in the source image: the sample position is clamped to the center
// of the first / last pixel of it, so bilinear filtering never mixes with the
// pixels outside (another viewport, or the stale pixels left by the last
// frame) and nothing wraps around the border.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D u_src;
// Only written, never loaded with imageLoad. A storage image which is read in
// any way of the shader is read_write in the MSL of MoltenVK (a specialization
// constant doesn't remove the access from the SPIR-V), and read_write textures
// need Apple GPUs of the family 4 (A11) or newer, and only some formats of them
layout(set = 0, binding = 1, BLUR_FORMAT) uniform writeonly image2D u_dst;
#ifdef BLUR_UP_ADD
// The same image as u_dst, but sampled (combined image sampler, both of them
// are in the layout GENERAL), only for BLUR_MODE_UP_ADD, which blends with
// what is already in it. Each invocation reads only the pixel which it writes
layout(set = 0, binding = 2) uniform sampler2D u_dst_read;
#endif

const uint BLUR_MODE_DOWN = 0;
const uint BLUR_MODE_UP = 1;
const uint BLUR_MODE_UP_ADD = 2;
const uint BLUR_MODE_GAUSSIAN = 3;
const uint BLUR_MODE_BLOOM_PREFILTER = 4;
const uint BLUR_MODE_BLOOM_DOWN = 5;

// The mode of the pipeline (a specialization constant, so the code of the other
// modes is removed from it, which matters for the shader compiler of MoltenVK)
layout(constant_id = 0) const uint u_blur_mode = BLUR_MODE_DOWN;

layout(push_constant) uniform PushConstants
{
    // x0, y0, x1, y1 (exclusive) in pixels of u_src, samples are clamped
    // inside of it
    ivec4 m_src_rect;
    // Pixels of u_dst to write
    ivec4 m_dst_rect;
    // BLUR_MODE_GAUSSIAN only, (1, 0) = horizontal, (0, 1) = vertical
    ivec2 m_direction;
    // Multiplies the distance of the samples (1.0 at the reference height of
    // the viewport), so the blur has the same width relative to the viewport
    float m_scale;
    // BLUR_MODE_UP_ADD: how much of the upscaled lower level is in the result
    // (the rest is what u_dst has already)
    float m_blend;
} pc;

// pos is in pixels of u_src, bilinear sampling
vec4 sampleSrc(vec2 pos)
{
    vec2 lo = vec2(pc.m_src_rect.xy) + 0.5;
    vec2 hi = max(lo, vec2(pc.m_src_rect.zw) - 0.5);
    return textureLod(u_src, clamp(pos, lo, hi) / vec2(textureSize(u_src, 0)),
        0.0);
}

// ----------------------------------------------------------------------------
// Dual filter ("Bandwidth-Efficient Rendering", Marius Bjorge, ARM, SIGGRAPH
// 2015) downscale, center is in pixels of u_dst (which is half the size of
// u_src)
vec4 dualDown(vec2 center)
{
    vec2 p = center * 2.0;
    vec4 sum = sampleSrc(p) * 4.0;
    sum += sampleSrc(p + vec2(-1.0, -1.0) * pc.m_scale);
    sum += sampleSrc(p + vec2( 1.0,  1.0) * pc.m_scale);
    sum += sampleSrc(p + vec2( 1.0, -1.0) * pc.m_scale);
    sum += sampleSrc(p + vec2(-1.0,  1.0) * pc.m_scale);
    return sum / 8.0;
}

// ----------------------------------------------------------------------------
// Dual filter upscale, center is in pixels of u_dst (which is twice the size
// of u_src)
vec4 dualUp(vec2 center)
{
    vec2 p = center * 0.5;
    vec4 sum = sampleSrc(p + vec2(-1.0,  0.0) * pc.m_scale);
    sum += sampleSrc(p + vec2(-0.5,  0.5) * pc.m_scale) * 2.0;
    sum += sampleSrc(p + vec2( 0.0,  1.0) * pc.m_scale);
    sum += sampleSrc(p + vec2( 0.5,  0.5) * pc.m_scale) * 2.0;
    sum += sampleSrc(p + vec2( 1.0,  0.0) * pc.m_scale);
    sum += sampleSrc(p + vec2( 0.5, -0.5) * pc.m_scale) * 2.0;
    sum += sampleSrc(p + vec2( 0.0, -1.0) * pc.m_scale);
    sum += sampleSrc(p + vec2(-0.5, -0.5) * pc.m_scale) * 2.0;
    return sum / 12.0;
}

// ----------------------------------------------------------------------------
// One direction of a gaussian blur (sigma 5) with 7 taps (the linear sampling
// optimization of the same slides: two neighbor pixels in a bilinear tap),
// same size of u_src and u_dst
const float GAUSSIAN_SIGMA = 5.0;
const float GAUSSIAN_W0 = 1.0 / (sqrt(2.0 * 3.14) * GAUSSIAN_SIGMA);

float gaussianWeight(float i)
{
    return GAUSSIAN_W0 *
        exp(-0.5 * i * i / (GAUSSIAN_SIGMA * GAUSSIAN_SIGMA));
}

vec4 gaussian(vec2 center)
{
    const float w1 = gaussianWeight(1.0), w2 = gaussianWeight(2.0),
        w3 = gaussianWeight(3.0), w4 = gaussianWeight(4.0),
        w5 = gaussianWeight(5.0);
    // Merged taps: the weight is the sum and the offset is in the middle
    // weighted by them
    const float a = w1 + w2, b = w3 + w4;
    const float oa = (1.0 * w1 + 2.0 * w2) / a;
    const float ob = (3.0 * w3 + 4.0 * w4) / b;
    vec2 dir = vec2(pc.m_direction) * pc.m_scale;

    vec4 sum = sampleSrc(center) * GAUSSIAN_W0;
    sum += sampleSrc(center - dir * oa) * a;
    sum += sampleSrc(center + dir * oa) * a;
    sum += sampleSrc(center - dir * ob) * b;
    sum += sampleSrc(center + dir * ob) * b;
    sum += sampleSrc(center - dir * 5.0) * w5;
    sum += sampleSrc(center + dir * 5.0) * w5;
    return sum / (GAUSSIAN_W0 + 2.0 * (a + b + w5));
}

// ----------------------------------------------------------------------------
vec3 karisGroup(vec3 color)
{
    vec3 display = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
    float luma = dot(display, vec3(0.2126, 0.7152, 0.0722));
    return color / (1.0 + 0.25 * luma);
}

vec2 bloomSourcePixel(vec2 center)
{
    vec2 uv = (center - vec2(pc.m_dst_rect.xy)) / vec2(pc.m_dst_rect.zw - pc.m_dst_rect.xy);
    return mix(vec2(pc.m_src_rect.xy), vec2(pc.m_src_rect.zw), uv);
}

vec4 bloomDown(vec2 center)
{
    vec2 p = bloomSourcePixel(center);
    vec3 a = sampleSrc(p + vec2(-2.0, -2.0) * pc.m_scale).rgb;
    vec3 b = sampleSrc(p + vec2( 0.0, -2.0) * pc.m_scale).rgb;
    vec3 c = sampleSrc(p + vec2( 2.0, -2.0) * pc.m_scale).rgb;
    vec3 d = sampleSrc(p + vec2(-1.0, -1.0) * pc.m_scale).rgb;
    vec3 e = sampleSrc(p + vec2( 1.0, -1.0) * pc.m_scale).rgb;
    vec3 f = sampleSrc(p + vec2(-2.0,  0.0) * pc.m_scale).rgb;
    vec3 g = sampleSrc(p).rgb;
    vec3 h = sampleSrc(p + vec2( 2.0,  0.0) * pc.m_scale).rgb;
    vec3 i = sampleSrc(p + vec2(-1.0,  1.0) * pc.m_scale).rgb;
    vec3 j = sampleSrc(p + vec2( 1.0,  1.0) * pc.m_scale).rgb;
    vec3 k = sampleSrc(p + vec2(-2.0,  2.0) * pc.m_scale).rgb;
    vec3 l = sampleSrc(p + vec2( 0.0,  2.0) * pc.m_scale).rgb;
    vec3 m = sampleSrc(p + vec2( 2.0,  2.0) * pc.m_scale).rgb;

    // The middle box has half of the weight and the four corner boxes (which
    // overlap) share the other half. No arrays: whole arrays are a problem for
    // the translation to MSL (MoltenVK)
    vec3 inner = (d + e + i + j) * 0.125;
    if (u_blur_mode == BLUR_MODE_BLOOM_PREFILTER)
    {
        vec3 filtered = karisGroup(inner);
        filtered += karisGroup((a + b + f + g) * 0.03125);
        filtered += karisGroup((b + c + g + h) * 0.03125);
        filtered += karisGroup((f + g + k + l) * 0.03125);
        filtered += karisGroup((g + h + l + m) * 0.03125);
        return vec4(filtered, 1.0);
    }
    vec3 outer = (a + c + k + m) * 0.03125 + (b + f + h + l) * 0.0625;
    return vec4(inner + outer + g * 0.125, 1.0);
}

// ----------------------------------------------------------------------------
#ifdef BLUR_UP_ADD
#include "bloom_tent.glsl"
#endif

void blurMain()
{
    ivec2 dst = pc.m_dst_rect.xy + ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(dst, pc.m_dst_rect.zw)))
        return;
    vec2 center = vec2(dst) + 0.5;
    vec4 result;
    if (u_blur_mode == BLUR_MODE_DOWN)
        result = dualDown(center);
    else if (u_blur_mode == BLUR_MODE_UP)
        result = dualUp(center);
#ifdef BLUR_UP_ADD
    else if (u_blur_mode == BLUR_MODE_UP_ADD)
    {
        vec3 higher = texelFetch(u_dst_read, dst, 0).rgb;
        vec3 lower = bloomTent(u_src, pc.m_src_rect, bloomSourcePixel(center));
        result = vec4(mix(higher, lower, pc.m_blend), 1.0);
    }
#endif
    else if (u_blur_mode == BLUR_MODE_GAUSSIAN)
        result = gaussian(center);
    else
        result = bloomDown(center);
    imageStore(u_dst, dst, result);
}
