#include "golden_ratio.glsl"

struct ProbeWork
{
    uint counts[SURFEL_GI_BANDS];
    uint slots[SURFEL_GI_BANDS * SURFEL_GI_BATCH];
    uint wall_planes[SURFEL_GI_BATCH];
    uint wall_planes2[SURFEL_GI_BATCH];
};

layout(std430, set = SURFEL_SET, binding = 11) buffer ProbeQueue
{
    vec4 ray_results[4u * SURFEL_GI_BATCH * SURFEL_GI_RAYS];
    ProbeWork probe_work[];
};

uint selectedSurfelCount(uint list)
{
    return bitfieldExtract(u_trace_lists.m_selected, int(list * 16u), 16);
}

uint scheduledSurfel(uint list, uint entry, out bool moving)
{
    uint count = u_trace_lists.m_count[list];
    uint first = list * pc.m_surfel_count;
    uint available = selectedSurfelCount(list);
    uint priority = available - min(count, available / 4u);
    uint fresh = list == SURFEL_TRACE_YOUNG ? new_surfels.count : 0u;
    uint motion = u_trace_lists.m_motion_count[list];
    uint moving_slots = min(motion, priority - min(fresh, (priority + 1u) / 2u));
    moving = entry < moving_slots;
    if (moving)
    {
        uint offset = (pc.m_frame * 8191u % motion + entry) % motion;
        return u_trace_lists.m_ids[first + pc.m_surfel_count - 1u - offset];
    }
    entry -= moving_slots;
    uint fresh_slots = min(fresh, priority - moving_slots);
    if (entry < fresh_slots)
        return new_surfels.ids[(pc.m_frame * 8191u % fresh + entry) % fresh];
    entry -= fresh_slots;
    return u_trace_lists.m_ids[first + (pc.m_frame * 8191u % count + entry) % count];
}

uint scheduledProbe(uint camera, uint rank)
{
    for (int band = SURFEL_GI_BANDS - 1; band >= 0; --band)
    {
        uint count = min(probe_work[camera].counts[band], SURFEL_GI_BATCH);
        if (rank < count)
            return probe_work[camera].slots[uint(band) * SURFEL_GI_BATCH + rank];
        rank -= count;
    }
    return ~0u;
}

vec3 probeRay(uint slot, uint lane)
{
    uint seed = pc.m_frame * 1487u + slot * 5323u;
    float azimuth = (getSurfelRandom(seed) + float(lane) * PHI) * 6.283185307;
    float height = 1.0 - 2.0 * (float(lane) + getSurfelRandom(seed)) / float(SURFEL_GI_RAYS);
    vec2 circle = sqrt(max(1.0 - height * height, 0.0)) * vec2(cos(azimuth), sin(azimuth));
    return vec3(circle.x, height, circle.y);
}
