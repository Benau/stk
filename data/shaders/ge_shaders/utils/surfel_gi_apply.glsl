layout(set = SURFEL_SET, binding = 0) uniform sampler2D u_depth;
layout(set = SURFEL_SET, binding = 1) uniform sampler2D u_normal;
#include "camera.glsl"
#include "unproject_position.glsl"
#include "surfel_gi.glsl"
#include "surfel_gi_volume.glsl"
#include "surfel_gi_cache.glsl"
#include "../../utils/decodeNormal.frag"

// A pixel less covered than it gets a new surfel
const float SURFEL_SPAWN_COVERAGE = 0.75;
// Chance of a tile to spawn in a step (1/60 s, the chance of a frame is the
// one of its steps), so the tiles around a hole don't all spawn in the same
// frame (the new surfels are in the grid in the next one)
const float SURFEL_SPAWN_CHANCE = 0.25;
const float SURFEL_SEED_COVERAGE = 0.25;
const float SURFEL_PLACEMENT_SUPPORT = surfel_gi_pixel_stride > 2 ? 0.625 : 0.5;

// The surface of a pixel in the g-buffer
struct SurfelPixel
{
    ivec2 m_pixel;
    vec3 m_position;
    vec3 m_normal;
    // To the closest camera (the level of the grid)
    float m_camera_distance;
    float m_error;
};

// The surfels which touch a pixel
struct SurfelGather
{
    // The irradiance of the surfels weighted by their weight and confidence,
    // and the sum of the weights
    vec3 m_irradiance;
    float m_weight_sum;
    float m_origin_distance_sum;
    // The sum of their weights without the confidence
    float m_coverage;
#ifdef SURFEL_CACHE_DONORS
    uvec2 m_donors;
#else
    uint m_dynamic_seed;
    float m_dynamic_support;
    float m_static_support;
#endif
};

bool hasSurfelPlacement(SurfelGather gathered)
{
    return gathered.m_coverage >= SURFEL_SPAWN_COVERAGE ||
        gathered.m_weight_sum >= SURFEL_PLACEMENT_SUPPORT;
}

vec3 surfelDepthNormal(ivec2 pixel, float depth, vec2 slope, vec3 shading)
{
    vec2 offset = vec2(pixel) + 0.5 - u_camera.m_viewport.xy - 0.5 * u_camera.m_viewport.zw;
    vec4 clip_plane = vec4(-0.5 * u_camera.m_viewport.zw * slope, 1.0, dot(offset, slope) - depth);
    vec3 plane = (clip_plane * u_camera.m_projection_view_matrix).xyz;
    float squared = dot(plane, plane);
    if (squared < 1e-20)
        return shading;
    plane *= inversesqrt(squared);
    float agreement = dot(plane, shading);
    return abs(agreement) >= 0.98 ? shading : (agreement < 0.0 ? -plane : plane);
}

vec3 surfelReceiverNormal(ivec2 pixel, float depth, vec3 shading)
{
    ivec2 low = max(pixel - 1, pc.m_rect.xy);
    ivec2 high = min(pixel + 1, pc.m_rect.zw - 1);
    vec2 previous = vec2(texelFetch(u_depth, ivec2(low.x, pixel.y), 0).x,
        texelFetch(u_depth, ivec2(pixel.x, low.y), 0).x);
    vec2 next = vec2(texelFetch(u_depth, ivec2(high.x, pixel.y), 0).x,
        texelFetch(u_depth, ivec2(pixel.x, high.y), 0).x);
    vec2 backward = mix(vec2(1.0), depth - previous, notEqual(low, pixel));
    vec2 forward = mix(vec2(1.0), next - depth, notEqual(high, pixel));
    vec2 slope = mix(forward, backward, lessThan(abs(backward), abs(forward)));
    return any(greaterThan(abs(slope), vec2(0.03 * depth))) ? shading : surfelDepthNormal(pixel, depth, slope, shading);
}

// ----------------------------------------------------------------------------
// False for the sky (reverse z, depth 0)
bool loadSurfelPixel(ivec2 pixel, out SurfelPixel p)
{
    p.m_pixel = pixel;
    p.m_position = vec3(0.0);
    p.m_normal = vec3(0.0, 1.0, 0.0);
    p.m_camera_distance = 0.0;
    p.m_error = 0.0;
    float depth = texelFetch(u_depth, pixel, 0).x;
    if (depth == 0.0)
        return false;
    vec3 xpos = getPosFromUVDepth(vec3(vec2(pixel) + 0.5, depth),
        u_camera.m_viewport, u_camera.m_inverse_projection_matrix);
    p.m_position = (u_camera.m_inverse_view_matrix * vec4(xpos, 1.0)).xyz;
    p.m_normal = surfelReceiverNormal(pixel, depth, DecodeNormal(texelFetch(u_normal, pixel, 0).xy));
    vec3 camera = u_camera.m_inverse_view_matrix[3].xyz;
    float view_distance = length(p.m_position - camera);
    p.m_camera_distance = pc.m_camera_count == 1u ? view_distance : getSurfelCameraDistance(p.m_position);
    float quantum = max(pc.m_depth_step, uintBitsToFloat(floatBitsToUint(depth) + 1u) - depth);
    p.m_error = view_distance * quantum / max(depth, quantum) +
        (length(p.m_position) + length(camera) + view_distance) * 4.76837e-7;
    return true;
}   // loadSurfelPixel

float surfelPlaneWeight(uint id, vec3 delta, vec3 normal, SurfelPixel surface, float radius, out vec3 ray_offset)
{
    uint bias = lighting[id].ray_bias;
    vec3 plane = DecodeNormal(unpackUnorm4x8(bias).xy);
    ray_offset = plane * unpackHalf2x16(bias).y;
    float signed_height = dot(delta, plane);
    float curvature = 0.5 * sign(dot(plane, normal)) * dot(delta, surface.m_normal - normal);
    float height = max(0.0, min(abs(signed_height), abs(signed_height + clamp(curvature, -0.1 * radius, 0.1 * radius))) - surface.m_error);
    return 1.0 - smoothstep(0.04 * radius, 0.10 * radius, height);
}

float cachedSurfelWeight(uint slot, SurfelPixel surface, out float origin_distance)
{
    origin_distance = 0.0;
    if (slot == 0u || slot > pc.m_surfel_count)
        return 0.0;
    uint id = slot - 1u;
    Surfel donor = u_surfels[id];
    vec3 offset = surface.m_position - donor.m_position;
    float squared = dot(offset, offset);
    float radius_squared = donor.m_radius * donor.m_radius;
    if (donor.m_radius <= 0.0 || squared >= radius_squared || abs(dot(offset, donor.m_normal)) > 0.5 * donor.m_radius || lighting[id].buried != 0u)
        return 0.0;
    float falloff = 1.0 - squared / radius_squared;
    vec3 ray_offset;
    float plane_weight = surfelPlaneWeight(id, offset, donor.m_normal, surface, donor.m_radius, ray_offset);
    origin_distance = length(offset - ray_offset);
    return plane_weight * falloff * falloff * max(0.0, dot(donor.m_normal, surface.m_normal)) *
        min(1.0, donor.m_samples / SURFEL_CONFIDENT_SAMPLES);
}

// ----------------------------------------------------------------------------
// The surfels of the 2x2x2 nearest cells which touch the pixel, they are kept
// alive
SurfelGather gatherSurfels(SurfelPixel p)
{
    SurfelGather g;
    g.m_irradiance = vec3(0.0);
    g.m_weight_sum = 0.0;
    g.m_origin_distance_sum = 0.0;
    g.m_coverage = 0.0;
#ifdef SURFEL_CACHE_DONORS
    vec3 strongest = vec3(0.0);
    uvec3 slots = uvec3(0u);
    g.m_donors = uvec2(0u);
#else
    g.m_dynamic_seed = ~0u;
    g.m_dynamic_support = 0.0;
    g.m_static_support = 0.0;
#endif
    uint level = getSurfelLevel(p.m_camera_distance);
    float cell_size = getSurfelCellSize(level);
    ivec3 first = getSurfelNearestCells(p.m_position, cell_size);
    ivec3 nearest = clamp(surfelGICellAt(p.m_position, cell_size) - first, ivec3(0), ivec3(1));
    int home = nearest.x | (nearest.y << 1) | (nearest.z << 2);
    // The loops are bound by the surfels which they go through (few of them
    // touch the pixel), so the cells which are too far to have one are
    // skipped: near the cameras the surfels are much smaller than half a cell
    float max_radius = getSurfelMaxRadius(p.m_camera_distance);
    for (int c = 0; c < 8; c++)
    {
        int corner = c ^ home;
        ivec3 cell_position = first + ivec3(corner & 1, (corner >> 1) & 1, corner >> 2);
        if (getSurfelCellDistance2(p.m_position, cell_position, cell_size) >=
            max_radius * max_radius)
            continue;
        uint rejected = excludedSurfelBands(p.m_position, cell_position, cell_size, max_radius);
        SurfelCell bucket = u_cells[getSurfelCell(cell_position, level)];
        uint octants = surfelLookupOctants(bucket, cell_position, p.m_position, cell_size, max_radius);
        do
        {
            SurfelCell cell = nextSurfelSpan(bucket, octants);
            uint link = ~0u;
            for (uint i = 0u; i < cell.count; i += 4u)
            {
                // The ids 4 at a time, the loop is bound by the loads which wait
                // for the one before (the id, then the surfel of the id)
                uvec4 ids = cellSurfelBlock(cell, i, link);
                for (uint j = 0u; j < 4u && i + j < cell.count; j++)
                {
                    if ((ids[j] & rejected) != 0u)
                        continue;
                    uint id = ids[j] & SURFEL_ID_MASK;
                    // Most of them don't touch the pixel, the rest of a surfel
                    // is only read if it's close enough
                    vec4 sphere = u_surfels_vec4[id * 3u];
                    vec3 offset = p.m_position - sphere.xyz;
                    float radius = sphere.w;
                    float distance_squared = dot(offset, offset);
                    if (distance_squared >= radius * radius)
                        continue;
                    // The rest together (the normal and the last time seen, the
                    // irradiance and the samples)
                    vec4 normal_seen = u_surfels_vec4[id * 3u + 1u];
                    vec4 irradiance_samples = u_surfels_vec4[id * 3u + 2u];
                    vec3 normal = normal_seen.xyz;
                    float plane_distance = dot(offset, normal);
                    float facing = dot(p.m_normal, normal);
                    // Not on the same side of a thin wall, or on another plane
                    if (facing <= 0.0 || abs(plane_distance) > radius * 0.5 || lighting[id].buried != 0u)
                        continue;
                    vec3 ray_offset;
                    float plane_weight = surfelPlaneWeight(id, offset, normal, p, radius, ray_offset);
                    if (plane_weight == 0.0)
                        continue;
                    facing *= plane_weight;
                    float samples = irradiance_samples.w;
                    float radial_squared = distance_squared / (radius * radius);
                    float placement = 1.0 - sqrt(radial_squared);
                    g.m_coverage += placement * placement * facing;
                    float falloff = 1.0 - radial_squared;
                    float weight = falloff * falloff * facing;
                    // A new surfel has a noisy mean
                    float confidence =
                        min(samples / SURFEL_CONFIDENT_SAMPLES, 1.0);
                    float contribution = weight * confidence;
                    float seed_weight = contribution;
#ifdef SURFEL_SPAWN_GATHER
                    float support = weight * min(confidence, lighting[id].local_irradiance.w / SURFEL_CONFIDENT_SAMPLES);
                    seed_weight = lighting[id].anchor.w == 0u ? support : 0.0;
                    g.m_static_support += seed_weight;
                    if (lighting[id].anchor.w != 0u && support > g.m_dynamic_support)
                    {
                        g.m_dynamic_support = support;
                        g.m_dynamic_seed = id;
                    }
#endif
                    g.m_irradiance += irradiance_samples.xyz * seed_weight;
                    g.m_weight_sum += contribution;
#ifdef SURFEL_CACHE_DONORS
                    if (contribution > strongest.z)
                    {
                        if (contribution > strongest.x)
                        {
                            strongest = vec3(contribution, strongest.xy);
                            slots = uvec3(id + 1u, slots.xy);
                        }
                        else if (contribution > strongest.y)
                        {
                            strongest.yz = vec2(contribution, strongest.y);
                            slots.yz = uvec2(id + 1u, slots.y);
                        }
                        else
                        {
                            strongest.z = contribution;
                            slots.z = id + 1u;
                        }
                    }
#endif
                    g.m_origin_distance_sum += length(offset - ray_offset) *
                        (weight * confidence);
                    // Most surfels are used by many pixels, the ones of the
                    // groups after the first which used it in the frame don't
                    // write it again
                    if (floatBitsToUint(normal_seen.w) != pc.m_time)
                        u_surfels[id].m_last_seen = pc.m_time;
#ifdef SURFEL_SPAWN_GATHER
                    if (hasSurfelPlacement(g))
                        return g;
#endif
                }
            }
        } while (octants != 0u);
    }
#ifdef SURFEL_CACHE_DONORS
    float support = strongest.x + strongest.y + strongest.z;
    if (support >= 0.5)
    {
        uint fraction = uint(clamp(floor(15.0 * support / g.m_weight_sum + 0.0001), 0.0, 15.0));
        g.m_donors = slots.xy | uvec2(slots.z << 20u, ((slots.z >> 12u) << 20u) | (fraction << 28u));
    }
#endif
    return g;
}   // gatherSurfels
