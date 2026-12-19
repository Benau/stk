layout(set = SURFEL_SET, binding = 0) uniform sampler2D u_depth;
layout(set = SURFEL_SET, binding = 1) uniform sampler2D u_normal;
// The normal of the vertices of the triangle of the pixel (GIBS 2024): smooth
// where the shading normal is not (the tangent space of a normal map) and
// without the flat faces of the geometry which the shading normal has
layout(set = SURFEL_SET, binding = 2) uniform sampler2D u_vertex_normal;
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
    vec3 m_shading_normal;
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
    // The sum of their weights without the confidence
    float m_coverage;
#ifdef SURFEL_SPAWN_GATHER
    uint m_dynamic_seed;
    float m_dynamic_support;
    float m_static_support;
#else
    float m_cutout_weight;
#endif
};

bool hasSurfelPlacement(SurfelGather gathered)
{
    return gathered.m_coverage >= SURFEL_SPAWN_COVERAGE ||
        gathered.m_weight_sum >= SURFEL_PLACEMENT_SUPPORT;
}

// ----------------------------------------------------------------------------
// False for the sky (reverse z, depth 0)
bool loadSurfelPixel(ivec2 pixel, out SurfelPixel p)
{
    p.m_pixel = pixel;
    p.m_position = vec3(0.0);
    p.m_normal = vec3(0.0, 1.0, 0.0);
    p.m_shading_normal = vec3(0.0, 1.0, 0.0);
    p.m_camera_distance = 0.0;
    p.m_error = 0.0;
    float depth = texelFetch(u_depth, pixel, 0).x;
    if (depth == 0.0)
        return false;
    vec3 xpos = getPosFromUVDepth(vec3(vec2(pixel) + 0.5, depth),
        u_camera.m_viewport, u_camera.m_inverse_projection_matrix);
    p.m_position = (u_camera.m_inverse_view_matrix * vec4(xpos, 1.0)).xyz;
    p.m_shading_normal = DecodeNormal(texelFetch(u_normal, pixel, 0).xy);
    p.m_normal = DecodeNormal(texelFetch(u_vertex_normal, pixel, 0).xy);
    vec3 camera = u_camera.m_inverse_view_matrix[3].xyz;
    float view_distance = length(p.m_position - camera);
    p.m_camera_distance = pc.m_camera_count == 1u ? view_distance : getSurfelCameraDistance(p.m_position);
    float quantum = max(pc.m_depth_step, uintBitsToFloat(floatBitsToUint(depth) + 1u) - depth);
    p.m_error = view_distance * quantum / max(depth, quantum) +
        (length(p.m_position) + length(camera) + view_distance) * 4.76837e-7;
    return true;
}   // loadSurfelPixel

float surfelPlaneWeight(uint id, vec3 delta, vec3 normal, SurfelPixel surface, float radius, bool cutout)
{
    vec3 plane = DecodeNormal(unpackUnorm4x8(lighting[id].ray_bias).xy);
    float signed_height = dot(delta, plane);
    float plane_error = surface.m_error + 0.017 * length(delta);
    if (cutout)
        return 1.0 - smoothstep(plane_error, plane_error + 0.012 * radius, abs(signed_height));
    float curvature = 0.5 * sign(dot(plane, normal)) * dot(delta, surface.m_normal - normal);
    float height = min(abs(signed_height), abs(signed_height + clamp(curvature, -0.2 * radius, 0.2 * radius)));
    float bend = 1.0 - smoothstep(0.90, 0.99, dot(surface.m_normal, normal));
    return 1.0 - smoothstep(plane_error, plane_error + mix(0.018, 0.16, bend) * radius, height);
}

// ----------------------------------------------------------------------------
// The surfels of the 2x2x2 nearest cells which touch the pixel, they are kept
// alive
SurfelGather gatherSurfels(SurfelPixel p)
{
    SurfelGather g;
    g.m_irradiance = vec3(0.0);
    g.m_weight_sum = 0.0;
    g.m_coverage = 0.0;
#ifdef SURFEL_SPAWN_GATHER
    g.m_dynamic_seed = ~0u;
    g.m_dynamic_support = 0.0;
    g.m_static_support = 0.0;
#else
    g.m_cutout_weight = 0.0;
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
                    // Check facing and plane distance before reading irradiance or SurfaceCache
                    vec4 normal_seen = u_surfels_vec4[id * 3u + 1u];
                    vec3 normal = normal_seen.xyz;
                    bool cutout = lighting[id].alpha_sample.w > 0.0;
                    float facing = dot(cutout ? p.m_shading_normal : p.m_normal, normal);
                    // Not on the same side of a thin wall, or on another plane
                    if (facing <= 0.0 || (!cutout && abs(dot(offset, normal)) > radius * 0.55) || lighting[id].buried != 0u)
                        continue;
                    float plane_weight = surfelPlaneWeight(id, offset, normal, p, radius, cutout) *
                        surfelWallsWeight(id, offset);
                    if (plane_weight == 0.0)
                        continue;
                    vec4 irradiance_samples = u_surfels_vec4[id * 3u + 2u];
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
                    // Only the surfels which traced seed a new one (the
                    // samples of the others are the ones of their own seed)
                    float support = lighting[id].frame == 0u ? 0.0 :
                        weight * min(confidence, lighting[id].local_irradiance.w / SURFEL_CONFIDENT_SAMPLES);
                    seed_weight = lighting[id].anchor.w == 0u ? support : 0.0;
                    g.m_static_support += seed_weight;
                    if (lighting[id].anchor.w != 0u && support > g.m_dynamic_support)
                    {
                        g.m_dynamic_support = support;
                        g.m_dynamic_seed = id;
                    }
#else
                    g.m_cutout_weight += cutout ? contribution : 0.0;
#endif
                    g.m_irradiance += irradiance_samples.xyz * seed_weight;
                    g.m_weight_sum += contribution;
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
#ifndef SURFEL_SPAWN_GATHER
    // Crossed leaf cards can occlude nearly the entire front hemisphere.
    // Compare the two means, then weight the transmitted light by the
    // cutout contribution before the caller normalizes the whole gather.
    if (g.m_cutout_weight > 0.0)
    {
        vec4 back = lookupVolume(p.m_position, -p.m_shading_normal, true);
        vec3 front = g.m_irradiance / g.m_weight_sum;
        vec3 excess = max(back.rgb - front, vec3(0.0));
        g.m_irradiance += 0.25 * back.a * g.m_cutout_weight * excess;
    }
#endif
    return g;
}   // gatherSurfels
