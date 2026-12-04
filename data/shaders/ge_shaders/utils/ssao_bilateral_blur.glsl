layout(local_size_x = 8, local_size_y = 8) in;

#include "ssao_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D u_input;
layout(set = 0, binding = 1) uniform sampler2D u_depth;
#ifdef SSIL_BLUR
layout(set = 0, binding = 2, rgba16f) uniform writeonly image2D u_out;
const int MAX_TAP_RADIUS = 8;
const float SIGMA_SCALE = 2.5;
#else
layout(set = 0, binding = 2, SSAO_AO_FORMAT) uniform writeonly image2D u_out;
const int MAX_TAP_RADIUS = 6;
const float SIGMA_SCALE = 1.75;
#endif

const int ROW_LENGTH = 8 + 2 * MAX_TAP_RADIUS;
shared vec4 tile[8 * ROW_LENGTH];
shared float radii[8 * ROW_LENGTH];
shared float gaussian[MAX_TAP_RADIUS + 1];

void main()
{
    ivec4 rect = ssaoHalfRect(pc.m_rect);
    ivec2 first = rect.xy + 8 * ivec2(gl_WorkGroupID.xy);
    ivec2 local = ivec2(gl_LocalInvocationID.xy);
    ivec2 axis = pc.m_misc.yz;
    float sigma = max(pc.m_params.w * SIGMA_SCALE, 0.5);
    int reach = min(int(ceil(2.0 * sigma)), MAX_TAP_RADIUS);
    int lane = int(gl_LocalInvocationIndex);
    if (lane <= reach)
        gaussian[lane] = exp(float(lane * lane) * (-0.5 / (sigma * sigma)));
    int width = 8 + 2 * reach;
    for (int index = lane; index < 8 * width; index += 64)
    {
        ivec2 offset = axis * (index % width - reach) + axis.yx * (index / width);
        ivec2 block = clamp(first + offset, rect.xy, rect.zw - 1);
        ivec2 pixel = clamp(2 * block, pc.m_rect.xy, pc.m_rect.zw - 1);
        tile[index] = vec4(texelFetch(u_input, block, 0).rgb, texelFetch(u_depth, pixel, 0).r);
        radii[index] = ssaoContactRadius(pixel);
    }
    barrier();
    ivec2 block = first + local;
    if (any(greaterThanEqual(block, rect.zw)))
        return;
    int center = (local.x * axis.y + local.y * axis.x) * width +
        local.x * axis.x + local.y * axis.y + reach;
    float depth = tile[center].w;
    float radius = radii[center];
    vec3 sum = vec3(0.0);
    float weight_sum = 0.0;
    for (int tap = -reach; tap <= reach; ++tap)
    {
        vec4 sample_value = tile[center + tap];
        float weight = gaussian[abs(tap)] * ssaoDepthWeight(depth, sample_value.w, radius) *
            ssaoContactWeight(radius, radii[center + tap]);
        sum += weight * sample_value.rgb;
        weight_sum += weight;
    }
    vec3 result = sum / weight_sum;
#ifndef SSIL_BLUR
    result = result.rrr;
#endif
    imageStore(u_out, block, vec4(result, 1.0));
}
