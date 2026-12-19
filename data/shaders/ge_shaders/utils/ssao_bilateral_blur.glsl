layout(local_size_x = 16, local_size_y = 8) in;

#include "ssao_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D u_input;
layout(set = 0, binding = 1) uniform sampler2D u_depth;
#ifdef SSIL_BLUR
layout(set = 0, binding = 2, rgba16f) uniform writeonly image2D u_out;
const int MAX_TAP_RADIUS = 6;
const float SIGMA_SCALE = 2.0;
#else
layout(set = 0, binding = 2, SSAO_AO_FORMAT) uniform writeonly image2D u_out;
const int MAX_TAP_RADIUS = 5;
const float SIGMA_SCALE = 1.6;
#endif

const int SPAN = 16;
const int ROW_LENGTH = SPAN + 2 * MAX_TAP_RADIUS;
shared vec4 tile[8 * ROW_LENGTH];
shared float gaussian[MAX_TAP_RADIUS + 1];

void main()
{
    ivec4 rect = ssaoHalfRect(pc.m_rect);
    ivec2 axis = pc.m_misc.yz;
    // Map local x along the blur axis (16 outputs per row, 8 perpendicular rows)
    ivec2 group_span = axis.x != 0 ? ivec2(16, 8) : ivec2(8, 16);
    ivec2 first = rect.xy + group_span * ivec2(gl_WorkGroupID.xy);
    ivec2 local = axis.x != 0 ? ivec2(gl_LocalInvocationID.xy) : ivec2(gl_LocalInvocationID.yx);
    float sigma = max(pc.m_params.w * SIGMA_SCALE, 0.5);
    int reach = min(int(ceil(2.0 * sigma)), MAX_TAP_RADIUS);
    int lane = int(gl_LocalInvocationIndex);
    if (lane <= reach)
        gaussian[lane] = exp(float(lane * lane) * (-0.5 / (sigma * sigma)));
    int width = SPAN + 2 * reach;
    for (int index = lane; index < 8 * width; index += 128)
    {
        ivec2 offset = axis * (index % width - reach) + axis.yx * (index / width);
        ivec2 block = clamp(first + offset, rect.xy, rect.zw - 1);
#ifdef SSIL_BLUR
        tile[index] = texelFetch(u_input, block, 0);
#else
        ivec2 pixel = clamp(2 * block, pc.m_rect.xy, pc.m_rect.zw - 1);
        tile[index] = vec4(texelFetch(u_input, block, 0).rrr, texelFetch(u_depth, pixel, 0).r);
#endif
    }
    barrier();
    ivec2 block = first + local;
    if (any(greaterThanEqual(block, rect.zw)))
        return;
    int center = int(gl_LocalInvocationID.y) * width + int(gl_LocalInvocationID.x) + reach;
    float depth = tile[center].w;
#ifdef SSIL_BLUR
    if (depth >= SSIL_PACKED_SKY_Z - 500.0)
    {
        imageStore(u_out, block, vec4(0.0, 0.0, 0.0, SSIL_PACKED_SKY_Z));
        return;
    }
#else
    if (depth >= 0.5 * SSAO_SKY_Z)
    {
        imageStore(u_out, block, vec4(1.0));
        return;
    }
#endif
    float radius = ssaoContactRadius(depth);
    vec3 sum = vec3(0.0);
    float weight_sum = 0.0;
    for (int tap = -reach; tap <= reach; ++tap)
    {
        vec4 sample_value = tile[center + tap];
        float weight = gaussian[abs(tap)] * ssaoDepthWeight(depth, sample_value.w, radius);
        sum += weight * sample_value.rgb;
        weight_sum += weight;
    }
    vec3 result = sum / max(weight_sum, 1e-6);
#ifdef SSIL_BLUR
    imageStore(u_out, block, vec4(result, depth));
#else
    imageStore(u_out, block, vec4(result.rrr, 1.0));
#endif
}
