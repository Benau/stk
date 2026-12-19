#ifdef SPLIT
layout(binding = 0) uniform sampler2D u_hdr;
// Blurred bloom (half size, the first level of its chain), always bound with a
// transparent texture if it's not enabled, and only used if u_bloom
layout(binding = 1) uniform sampler2D u_bloom_blur;
// The widest level of the same chain (eighth size, same as the 128 texture of
// the OpenGL bloom), only used if u_bloom_blend
layout(binding = 2) uniform sampler2D u_bloom_wide;
// GEConfig::m_bloom_blend_texture (lens dust), mapped on the whole viewport and
// only used if u_bloom_blend
layout(binding = 3) uniform sampler2D u_bloom_blend_tex;
// Half-rate screen-space indirect diffuse light, written after lighting.
layout(binding = 4) uniform sampler2D u_ssil_texture;
#define GE_LOAD_HDR(tex) texelFetch(tex, ivec2(gl_FragCoord.xy), 0)
#else
layout (input_attachment_index = 0, binding = 0) uniform subpassInput u_hdr;
#define GE_LOAD_HDR(tex) subpassLoad(tex)
#endif

#ifdef SPLIT
layout(push_constant) uniform PushConstants
{
    // The viewport (camera) in pixels (x0, y0, x1, y1 exclusive), for the
    // blend texture
    ivec4 m_viewport_rect;
    // The area (x0, y0, x1, y1 exclusive, in pixels of the half size bloom
    // image) of the viewport which has valid bloom this frame, the same one
    // which the blur of GEVulkanBloom stays inside. Empty if it doesn't have
    // any (the image has stale data), only used if u_bloom
    ivec4 m_bloom_rect;
    // Same for the eighth size image, empty if the viewport is too small
    // for it, only used if u_bloom_blend
    ivec4 m_wide_rect;
} pc;
#endif

layout(location = 0) out vec4 o_color;

#include "utils/constants_utils.glsl"

const float LENS_SCATTER_FRACTION = 0.15;

#ifdef SPLIT
bool isEmptyRect(ivec4 rect)
{
    return rect.z <= rect.x || rect.w <= rect.y;
}

#include "utils/bloom_tent.glsl"

vec3 sampleBloom()
{
    vec2 uv = (gl_FragCoord.xy - vec2(pc.m_viewport_rect.xy)) /
        vec2(pc.m_viewport_rect.zw - pc.m_viewport_rect.xy);
    vec2 source = mix(vec2(pc.m_bloom_rect.xy), vec2(pc.m_bloom_rect.zw), uv);
    return bloomTent(u_bloom_blur, pc.m_bloom_rect, source);
}
vec3 sampleBloomBlend(vec3 bloom)
{
    if (isEmptyRect(pc.m_wide_rect) || isEmptyRect(pc.m_viewport_rect))
        return bloom;
    vec3 wide = sampleInside(u_bloom_wide, pc.m_wide_rect,
        gl_FragCoord.xy * 0.125);
    vec2 uv = (gl_FragCoord.xy - vec2(pc.m_viewport_rect.xy)) /
        vec2(pc.m_viewport_rect.zw - pc.m_viewport_rect.xy);
    return mix(bloom, wide, clamp(texture(u_bloom_blend_tex, uv).rgb, 0.0, 1.0));
}
#endif

void main()
{
    vec4 hdr = GE_LOAD_HDR(u_hdr);
#ifdef SPLIT
    if (u_bloom && !isEmptyRect(pc.m_viewport_rect) && !isEmptyRect(pc.m_bloom_rect))
    {
        vec3 scattered = sampleBloom();
        if (u_bloom_blend)
            scattered = sampleBloomBlend(scattered);
        hdr.rgb = mix(hdr.rgb, scattered, LENS_SCATTER_FRACTION);
    }
    if (u_ssao)
        hdr.rgb += texelFetch(u_ssil_texture, ivec2(gl_FragCoord.xy), 0).rgb;
#endif
    vec4 color = vec4(convertColor(hdr.xyz), 1.0);
    // An offscreen RTT can have an HDR attachment with alpha, which is the
    // clear color (transparent) where nothing is drawn, lighting writes 1.0
    // for pixels with geometry (point lights are additive so it can be above
    // 1.0). For a HDR attachment without alpha (like the one of the default
    // framebuffer usually) this is always 1.0
    color.a = clamp(hdr.a, 0.0, 1.0);
    o_color = color;
}
