#define SURFEL_SET 2
#define MESH_TEXTURES_SET 3

layout(set = 2, binding = 0) uniform sampler2D u_depth;
layout(set = 2, binding = 1) uniform sampler2D u_normal;
layout(set = 2, binding = 2, rgba16f) uniform writeonly image2D u_out;
// The history of the last frame and the one of this frame (the next frame
// reads it), the irradiance (packSurfelIrradiance) and the surface
// (packHistorySurface of utils/prev_camera.glsl) of a pixel, 0 if it can't be
// reused
layout(set = 2, binding = 12, rg32ui) uniform readonly uimage2D u_history_in;
layout(set = 2, binding = 13, rg32ui) uniform writeonly uimage2D u_history_out;

// The pixels which surfel_gi_apply.comp couldn't reuse (packSurfelPixel), for
// surfel_gi_gather.comp, which is dispatched with m_dispatch (it's the number
// of groups of 64 of them)
layout(std430, set = 2, binding = 9) buffer SurfelMissList
{
    uint m_count;
    // The indirect dispatch (x, y, z groups)
    uint m_dispatch[3];
    uint m_pixels[];
} u_misses;

// The spawn of every 8x8 tile of the viewport (getSurfelSpawnKey), the least
// covered pixel of the tile which needs a surfel, 0xFFFFFFFF for none, for
// surfel_gi_spawn.comp
layout(std430, set = 2, binding = 10) buffer SurfelTileSpawns
{
    uint u_tile_spawns[];
};

#include "camera.glsl"
#include "constants_utils.glsl"
#include "unproject_position.glsl"
#include "../../utils/decodeNormal.frag"
#include "get_vertex_color.glsl"
#include "sample_mesh_texture.glsl"
#include "rt_utils.glsl"
#include "rt_scene.glsl"
#include "surfel_gi.glsl"
#include "prev_camera.glsl"

// The camera of every viewport in the last frame (GEVulkanPrevCamera), which
// rendered the history
layout(std430, set = SURFEL_SET, binding = 8) readonly buffer SurfelPrevCameras
{
    PrevCamera u_prev_cameras[];
};

// A pixel less covered than it gets a new surfel
const float SURFEL_SPAWN_COVERAGE = 0.5;
// Chance of a tile to spawn in a step (1/60 s, the chance of a frame is the
// one of its steps), so the tiles around a hole don't all spawn in the same
// frame (the new surfels are in the grid in the next one)
const float SURFEL_SPAWN_CHANCE = 0.25;
// With the frame cache, the steps of samples which all the surfels of a pixel
// need before its irradiance is in the history: it changes little after them
// (a pixel which reuses it looks for its surfels again in
// SURFEL_HISTORY_PERIOD frames)
const float SURFEL_CACHE_MIN_SAMPLES = 64.0;
// With the frame cache, the coverage of the surfels with enough samples around
// a new surfel which it starts with their samples, see spawnSurfel()
const float SURFEL_SEED_COVERAGE = 0.25;

// The surface of a pixel in the g-buffer
struct SurfelPixel
{
    vec3 m_position;
    vec3 m_normal;
    // As it's stored in the g-buffer (for the history)
    vec2 m_encoded_normal;
    // To the closest camera (the level of the grid)
    float m_camera_distance;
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
    // The fewest steps of samples of them
    float m_min_samples;
    // The cell of the pixel is full
    bool m_cell_full;
};

// ----------------------------------------------------------------------------
// False for the sky (reverse z, depth 0)
bool loadSurfelPixel(ivec2 pixel, out SurfelPixel p)
{
    p.m_position = vec3(0.0);
    p.m_normal = vec3(0.0, 1.0, 0.0);
    p.m_encoded_normal = vec2(0.0);
    p.m_camera_distance = 0.0;
    float depth = texelFetch(u_depth, pixel, 0).x;
    if (depth == 0.0)
        return false;
    vec3 xpos = getPosFromUVDepth(vec3(vec2(pixel) + 0.5, depth),
        u_camera.m_viewport, u_camera.m_inverse_projection_matrix);
    p.m_position = (u_camera.m_inverse_view_matrix * vec4(xpos, 1.0)).xyz;
    p.m_encoded_normal = texelFetch(u_normal, pixel, 0).xy;
    p.m_normal = DecodeNormal(p.m_encoded_normal);
    p.m_camera_distance = getSurfelCameraDistance(p.m_position);
    return true;
}   // loadSurfelPixel

// ----------------------------------------------------------------------------
// The surfels of the 2x2x2 nearest cells which touch the pixel, they are kept
// alive
SurfelGather gatherSurfels(SurfelPixel p)
{
    SurfelGather g;
    g.m_irradiance = vec3(0.0);
    g.m_weight_sum = 0.0;
    g.m_coverage = 0.0;
    g.m_min_samples = SURFEL_CACHED_MAX_SAMPLES;
    uint level = getSurfelLevel(p.m_camera_distance);
    float cell_size = getSurfelCellSize(level);
    g.m_cell_full = false;
    // The cell of the pixel is one of the nearest ones, and never skipped
    ivec3 pixel_cell = ivec3(floor(p.m_position / cell_size));
    ivec3 first = getSurfelNearestCells(p.m_position, cell_size);
    // The loops are bound by the surfels which they go through (few of them
    // touch the pixel), so the cells which are too far to have one are
    // skipped: near the cameras the surfels are much smaller than half a cell
    float max_radius = getSurfelMaxRadius(p.m_camera_distance);
    for (int c = 0; c < 8; c++)
    {
        ivec3 cell_position = first + ivec3(c & 1, (c >> 1) & 1, c >> 2);
        if (getSurfelCellDistance2(p.m_position, cell_position, cell_size) >=
            max_radius * max_radius)
            continue;
        uint cell = getSurfelCell(cell_position, level);
        uint count = min(u_cell_count[cell], SURFEL_CELL_CAPACITY);
        if (all(equal(cell_position, pixel_cell)))
            g.m_cell_full = count >= SURFEL_CELL_CAPACITY;
        uint list = cell * (SURFEL_CELL_CAPACITY / 4u);
        for (uint i = 0u; i < count; i += 4u)
        {
            // The ids 4 at a time, the loop is bound by the loads which wait
            // for the one before (the id, then the surfel of the id)
            uvec4 ids = u_cell_surfels4[list + i / 4u];
            // And their positions and radii together (the ids past the
            // count are not used, they can be anything)
            vec4 spheres[4];
            for (uint j = 0u; j < 4u; j++)
            {
                spheres[j] = u_surfels_vec4[
                    min(ids[j], pc.m_surfel_count - 1u) * 3u];
            }
            for (uint j = 0u; j < 4u && i + j < count; j++)
            {
                uint id = ids[j];
                // Most of them don't touch the pixel, the rest of a surfel
                // is only read if it's close enough
                vec3 offset = p.m_position - spheres[j].xyz;
                float radius = spheres[j].w;
                float offset_distance = length(offset);
                if (offset_distance >= radius)
                    continue;
                // The rest together (the normal and the last time seen, the
                // irradiance and the samples)
                vec4 normal_seen = u_surfels_vec4[id * 3u + 1u];
                vec4 irradiance_samples = u_surfels_vec4[id * 3u + 2u];
                vec3 normal = normal_seen.xyz;
                float plane_distance = dot(offset, normal);
                float facing = dot(p.m_normal, normal);
                // Not on the same side of a thin wall, or on another plane
                if (facing <= 0.0 || abs(plane_distance) > radius * 0.5)
                    continue;
                float samples = irradiance_samples.w;
                float falloff = 1.0 - offset_distance / radius;
                float weight = falloff * falloff * facing;
                g.m_coverage += weight;
                g.m_min_samples = min(g.m_min_samples, samples);
                // A new surfel has a noisy mean
                float confidence =
                    min(samples / SURFEL_CONFIDENT_SAMPLES, 1.0);
                g.m_irradiance += irradiance_samples.xyz *
                    (weight * confidence);
                g.m_weight_sum += weight * confidence;
                // Most surfels are used by many pixels, the ones of the
                // groups after the first which used it in the frame don't
                // write it again
                if (floatBitsToUint(normal_seen.w) != pc.m_time)
                    u_surfels[id].m_last_seen = pc.m_time;
            }
        }
    }
    return g;
}   // gatherSurfels
