// Last step of GEVulkanSSAO: the full size ambient occlusion (or indirect light)
// bilinearly upsampled from the half size buffer using shared-memory tile
// loads and depth-aware bilateral weights.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "ssao_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D u_ao;
layout(set = 0, binding = 1) uniform sampler2D u_depth;
#ifdef SSIL_UPSAMPLE
#include "camera.glsl"
#include "constants_utils.glsl"
#include "pbr_utils.glsl"
#include "unproject_position.glsl"
#include "../../utils/decodeNormal.frag"
layout(set = 0, binding = 2, rgba16f) uniform writeonly image2D u_out;
layout(set = 0, binding = 4) uniform sampler2D u_normal;
layout(set = 0, binding = 5) uniform sampler2D u_color;
const vec3 NEUTRAL = vec3(0.0);
#else
layout(set = 0, binding = 2, SSAO_AO_FORMAT) uniform writeonly image2D u_out;
const vec3 NEUTRAL = vec3(1.0);
#endif

// 6x6 half-res tile covers every 2x2 bilinear neighborhood of an 8x8 full-res
// workgroup (even when pc.m_rect.xy is odd).
const int UPSAMPLE_TILE_W = 6;
shared vec4 tile_half[UPSAMPLE_TILE_W * UPSAMPLE_TILE_W];

void main()
{
    const ivec4 half_rect = ssaoHalfRect(pc.m_rect);
    const ivec2 wg_first = pc.m_rect.xy + ivec2(gl_WorkGroupID.xy) * 8;
    const ivec2 tile_origin = wg_first >> 1;
    const int lane = int(gl_LocalInvocationIndex);
    if (lane < UPSAMPLE_TILE_W * UPSAMPLE_TILE_W &&
        all(lessThan(half_rect.xy, half_rect.zw)))
    {
        const ivec2 q = clamp(
            tile_origin + ivec2(lane % UPSAMPLE_TILE_W, lane / UPSAMPLE_TILE_W),
            half_rect.xy, half_rect.zw - 1);
#ifdef SSIL_UPSAMPLE
        tile_half[lane] = texelFetch(u_ao, q, 0);
#else
        const ivec2 depth_pixel = clamp(q * 2, pc.m_rect.xy, pc.m_rect.zw - 1);
        tile_half[lane] = vec4(texelFetch(u_ao, q, 0).rrr, texelFetch(u_depth, depth_pixel, 0).x);
#endif
    }
    barrier();

    const ivec2 pixel = wg_first + ivec2(gl_LocalInvocationID.xy);
    if (any(greaterThanEqual(pixel, pc.m_rect.zw)))
        return;

    float center_z = texelFetch(u_depth, pixel, 0).x;
    float radius = ssaoContactRadius(center_z);
    if (center_z >= 0.5 * SSAO_SKY_Z || radius <= 0.0 ||
        any(lessThanEqual(half_rect.zw, half_rect.xy)))
    {
        imageStore(u_out, pixel, vec4(NEUTRAL, 1.0));
        return;
    }

    const ivec2 base = pixel >> 1;
    const ivec2 local_base = base - tile_origin;
    const vec2 f = vec2(pixel & 1) * 0.5;

    vec3 sum = vec3(0.0);
    float weight_sum = 0.0;
    for (int i = 0; i < 4; i++)
    {
        ivec2 offset = ivec2(i & 1, i >> 1);
        float bilinear = (offset.x == 0 ? 1.0 - f.x : f.x) *
            (offset.y == 0 ? 1.0 - f.y : f.y);
        if (bilinear == 0.0)
            continue;
        ivec2 tc = local_base + offset;
        vec4 tap = tile_half[tc.y * UPSAMPLE_TILE_W + tc.x];
        float w = bilinear * ssaoDepthWeight(center_z, tap.w, radius);
        sum += w * tap.rgb;
        weight_sum += w;
    }
    vec3 result = weight_sum > 1.0e-3 ? sum / weight_sum : NEUTRAL;
#ifdef SSIL_UPSAMPLE
    if (!any(greaterThan(result, vec3(1.0e-5))))
    {
        imageStore(u_out, pixel, vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    vec4 material = texelFetch(u_normal, pixel, 0);
    vec3 albedo = texelFetch(u_color, pixel, 0).rgb;
    vec3 response = albedo * (1.0 - material.w);
    float roughness = 1.0 - material.z;
    if (pc.m_misc.x != 0 && roughness > SPECULAR_GI_TRACE_ONLY_ROUGHNESS)
    {
        vec3 view = getPosFromUVDepth(vec3(vec2(pixel) + 0.5, 1.0),
            u_camera.m_viewport, u_camera.m_inverse_projection_matrix);
        vec3 normal = mat3(u_camera.m_view_matrix) * DecodeNormal(material.xy);
        float NdotV = max(dot(normal, -normalize(view)), 0.0001);
        response += surfelSpecularProbability(roughness) *
            reflectionSpecularAlbedo(albedo, material.w, roughness, NdotV);
    }
    result *= response;
#else
    result = result.rrr;
#endif
    imageStore(u_out, pixel, vec4(result, 1.0));
}
