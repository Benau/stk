// The surfels of the diffuse global illumination (GEVulkanSurfelGI), shared by
// its compute shaders:
//
// surfel_gi_clear.comp:  clears the cells of the grid (and the whole pool when
//                        the static scene is built again)
// surfel_gi_update.comp: recycles the surfels which were not seen for a while,
//                        sizes the others by their distance to the cameras and
//                        puts them in the cells of the grid they touch
// surfel_gi_trace.comp:  traces a few cosine weighted rays from every surfel
//                        in the static scene and adds them to its irradiance
// surfel_gi_share.comp:  mixes the irradiance of every surfel with the one of
//                        its neighbors, as much as its own rays are noisy
// surfel_gi_apply.comp:  the irradiance of every pixel from the surfels of its
//                        cell, and a new surfel where the surfels don't cover
//                        the static scene enough
//
// A surfel is a disk on a surface of the static scene (the static BLAS of
// GEVulkanRTScene, RT_MASK_STATIC), it never moves. The grid is a hash of the
// cells of nested levels around the cameras: the cells of a level are twice
// the size of the previous one, and the level of a position is the one of its
// distance to the closest camera, like the radius of a surfel, so a far surface
// has fewer bigger surfels. The irradiance is the mean of the cosine weighted
// radiance of the rays, the same as the irradiance of the diffuse environment
// map which the lighting pass replaces with it.
//
// The shader which includes this file must define SURFEL_SET (the set of the
// buffers and the images of the pass) before it, the constants here are the
// same as the ones of GEVulkanSurfelGI.

// Same as SurfelPushConstants of GEVulkanSurfelGI, all the passes have them
layout(push_constant) uniform SurfelPushConstants
{
    // The world positions of the cameras of all the viewports
    vec4 m_cameras[4];
    // x0, y0, x1, y1 (exclusive) in pixels of the viewport of
    // surfel_gi_apply.comp
    ivec4 m_rect;
    // Incremented every frame (random seeds)
    uint m_frame;
    uint m_camera_count;
    // The env set (surfel_gi_trace.comp) has the skybox, not the dummy one
    uint m_has_skybox;
    // Milliseconds since the start (wraps), for the life of the surfels
    uint m_time;
    // Time of the frame in steps of 1/60 s (SURFEL_STEPS_PER_SECOND), so
    // the surfels fill in and follow the lighting in the same time at any
    // frame rate
    float m_steps;
    // The surfels of the pool in use: SURFELS_PER_CAMERA for every viewport
    // (the buffers have room for the most viewports), so the budget of a
    // camera doesn't depend on how many players share the screen
    uint m_surfel_count;
    // SURFEL_GI_* bits
    uint m_cache;
    // The active RT geometries (the moving ones are the last)
    uint m_geometry_count;
    float m_depth_step;
} pc;

const uint SURFEL_GI_RESET_CACHE = 16u;

// Same as Surfel of GEVulkanSurfelGI (std430, 48 bytes), a free surfel has a
// radius of 0
struct Surfel
{
    vec3 m_position;
    float m_radius;
    vec3 m_normal;
    // m_time of the push constants when a pixel last used it
    uint m_last_seen;
    vec3 m_irradiance;
    // Effective sample weight of the irradiance, in batches of SURFEL_RAYS
    float m_samples;
};

layout(std430, set = SURFEL_SET, binding = 3) buffer SurfelBuffer
{
    Surfel u_surfels[];
};

// The same as u_surfels, 16 bytes at a time: the position and the radius of
// surfel i are at 3 * i, the normal and the last time seen (its bits) at
// 3 * i + 1, the irradiance and the samples at 3 * i + 2, so the loops which
// test many surfels can read the first of many together and the rest only for
// the ones which are close enough
layout(std430, set = SURFEL_SET, binding = 3) buffer SurfelBufferVec4
{
    vec4 u_surfels_vec4[];
};

// The stack of the free surfels, m_free_count is signed so a pop which finds it
// empty can be undone
layout(std430, set = SURFEL_SET, binding = 4) buffer SurfelPool
{
    int m_free_count;
    uint m_free[];
} u_pool;

layout(std430, set = SURFEL_SET, binding = 8) buffer SpawnQueue
{
    uint count;
    uint ids[];
} new_surfels;

const uint SURFEL_CELL_COUNT = 65536u;
const uint SURFEL_CELL_INLINE_CAPACITY = 16u;
const uint SURFEL_DENSE_IDS = SURFEL_CELL_COUNT * SURFEL_CELL_INLINE_CAPACITY;

struct SurfelCell
{
    uint count;
    uint first;
    uint capacity;
    uint head;
};

layout(std430, set = SURFEL_SET, binding = 5) buffer SurfelCells
{
    SurfelCell u_cells[SURFEL_CELL_COUNT];
    uint u_dense_id_count;
    uint u_pool_dispatch[3];
};

layout(std430, set = SURFEL_SET, binding = 6) buffer SurfelCellSurfels
{
    uint u_cell_surfels[];
};

// The same, 4 surfels at a time
layout(std430, set = SURFEL_SET, binding = 6) buffer SurfelCellSurfels4
{
    uvec4 u_cell_surfels4[];
};

// The surfels spawned in every cell in this frame (cleared with the cells),
// see trySpawnSurfelInCell()
layout(std430, set = SURFEL_SET, binding = 7) buffer SurfelCellSpawns
{
    uint u_cell_spawns[SURFEL_CELL_COUNT];
};

// The surfels which surfel_gi_trace.comp traces in the frame, put in 2 lists
// by surfel_gi_update.comp: the ones which didn't converge (they trace
// SURFEL_YOUNG_RAY_SCALE times the rays) and the converged ones whose turn it
// is. A group of threads takes as long as its slowest one, so mixed in one
// dispatch every group would trace the rays of a surfel which didn't converge,
// and the converged ones which don't trace in the frame would still take a
// thread. Each list occupies whole workgroups within the combined dispatch.
// List i starts at i * pc.m_surfel_count.
layout(std430, set = SURFEL_SET, binding = 9) buffer SurfelTraceLists
{
    uint m_dispatch[3];
    uint m_count[2];
    uint m_selected;
    uint m_motion_count[2];
    uint m_ids[];
} u_trace_lists;

layout(constant_id = 20) const int surfel_gi_pixel_stride = 2;
layout(constant_id = 21) const float surfel_gi_level_distance = 16.0;
layout(constant_id = 22) const uint surfel_gi_cell_capacity = 64u;
layout(constant_id = 23) const uint surfel_gi_primary_budget = 100000u;

const uint SURFEL_TRACE_YOUNG = 0u;
const uint SURFEL_TRACE_CONVERGED = 1u;

const uint SURFEL_CELL_CAPACITY = 64u;
const uint SURFEL_ID_MASK = (1u << 20u) - 1u;

uint surfelOverflowLinks()
{
    return SURFEL_DENSE_IDS + 2u * pc.m_surfel_count;
}

uint surfelOctantBase(SurfelCell cell)
{
    return SURFEL_DENSE_IDS + 4u * pc.m_surfel_count + 4u * (cell.first - SURFEL_DENSE_IDS);
}

uint surfelOctantCapacity(SurfelCell cell)
{
    return (cell.capacity / 2u - 1u) & ~3u;
}

uint surfelLookupOctants(SurfelCell cell, ivec3 coords, vec3 position, float spacing, float reach)
{
    if (cell.first < SURFEL_DENSE_IDS)
        return 0u;
    vec3 offset = position - (vec3(coords) + 0.5) * spacing;
    uint mask = offset.x < -reach ? 0x55u : offset.x > reach ? 0xaau : 0xffu;
    mask &= offset.y < -reach ? 0x33u : offset.y > reach ? 0xccu : 0xffu;
    mask &= offset.z < -reach ? 0x0fu : offset.z > reach ? 0xf0u : 0xffu;
    if (mask == 0xffu)
        return 0u;
    uint base = surfelOctantBase(cell);
    uint capacity = surfelOctantCapacity(cell);
    for (uint bits = mask; bits != 0u; bits &= bits - 1u)
        if (u_cell_surfels[base + uint(findLSB(bits))] > capacity)
            return 0u;
    return mask;
}

SurfelCell nextSurfelSpan(SurfelCell cell, inout uint octants)
{
    if (octants == 0u)
        return cell;
    uint octant = uint(findLSB(octants));
    octants &= octants - 1u;
    uint base = surfelOctantBase(cell);
    uint capacity = surfelOctantCapacity(cell);
    return SurfelCell(u_cell_surfels[base + octant], base + 8u + octant * capacity, capacity, ~0u);
}

uint nextCellSurfel(SurfelCell cell, uint index, inout uint link)
{
    if (index < cell.capacity)
        return u_cell_surfels[cell.first + index] & SURFEL_ID_MASK;
    link = index == cell.capacity ? cell.head : u_cell_surfels[surfelOverflowLinks() + link];
    return link / 2u;
}

uvec4 cellSurfelBlock(SurfelCell cell, uint first, inout uint link)
{
    if (first < cell.capacity)
        return u_cell_surfels4[(cell.first + first) / 4u];
    uvec4 ids = uvec4(0u);
    for (uint entry = 0u; entry < min(cell.count - first, 4u); ++entry)
        ids[entry] = nextCellSurfel(cell, first + entry, link);
    return ids;
}

// New surfels of a cell in a step (1/60 s), see trySpawnSurfelInCell()
const float SURFEL_CELL_SPAWNS_PER_STEP = 8.0;
// The constants of time are in steps of 1/60 s (pc.m_steps is the time of the
// frame in them), not in frames: a slower GPU has fewer frames in a second
const float SURFEL_STEPS_PER_SECOND = 60.0;
// A batch of SURFEL_RAYS fully accepted rays adds one unit of sample weight.
const uint SURFEL_RAYS = 4u;
const float SURFEL_MAX_SAMPLES = 64.0;
// Sample weight needed for a surfel to contribute at full strength
const float SURFEL_CONFIDENT_SAMPLES = 8.0;
// Converged surfels take turns tracing across frames.
const uint SURFEL_CACHED_TRACE_PERIOD = 4u;
// A surfel with fewer than SURFEL_MAX_SAMPLES traces this many times
// SURFEL_RAYS in a frame, see surfel_gi_trace.comp
const uint SURFEL_YOUNG_RAY_SCALE = 4u;

// The threads of a surfel of a list of u_trace_lists in surfel_gi_trace.comp
uint getSurfelTraceThreads(uint list)
{
    return list == SURFEL_TRACE_YOUNG ?
        SURFEL_RAYS * SURFEL_YOUNG_RAY_SCALE : SURFEL_RAYS;
}

// Milliseconds a surfel which no pixel uses is kept, when the pool has enough
// free surfels (a quarter of the active pool)
const uint SURFEL_MAX_LIFE = 5000u;
// With fewer than a quarter of the active pool free, the
// life is shorter, down to SURFEL_MIN_LIFE when the pool is empty: the surfels
// which nothing used for the longest are recycled first, so a fast camera
// which keeps seeing new surfaces (a tunnel after a valley) doesn't wait for
// the old ones to expire
const uint SURFEL_MIN_LIFE = 500u;
// The cells of the first level are SURFEL_CELL_SIZE wide, up to
// SURFEL_LEVEL_DISTANCE from the cameras, every next level doubles both
#include "surfel_gi_grid.glsl"
const float SURFEL_LEVEL_DISTANCE = 16.0;
const uint SURFEL_LEVELS = 8u;

// The cameras of all the viewports are in the push constants
float getSurfelCameraDistance(vec3 position)
{
    if (pc.m_camera_count == 1u)
        return distance(position, pc.m_cameras[0].xyz);
    float d = 1.0e10;
    for (uint i = 0u; i < pc.m_camera_count; i++)
        d = min(d, distance(position, pc.m_cameras[i].xyz));
    return d;
}

uint getSurfelLevel(float camera_distance)
{
    float level = floor(log2(max(camera_distance, surfel_gi_level_distance) /
        surfel_gi_level_distance));
    return uint(min(level, float(SURFEL_LEVELS - 1u)));
}

// At most half a cell of its level, so the 2x2x2 cells nearest to a position
// (getSurfelNearestCells) have the centers of the surfels which touch it
float getSurfelRadius(float camera_distance)
{
    float radius = max(camera_distance, surfel_gi_level_distance) *
        (SURFEL_CELL_SIZE / (4.0 * surfel_gi_level_distance));
    return min(radius, getSurfelCellSize(SURFEL_LEVELS - 1u) * 0.5);
}

float getSurfelBoxCameraDistance(vec3 box_min, vec3 box_max)
{
    float best = 1.0e10;
    for (uint i = 0u; i < pc.m_camera_count; ++i)
    {
        vec3 camera = pc.m_cameras[i].xyz;
        vec3 closest = clamp(camera, box_min, box_max);
        best = min(best, distance(camera, closest));
    }
    return best;
}

float getDynamicSurfelRadius(vec3 box_min, vec3 box_max, float camera_distance)
{
    vec3 extent = box_max - box_min;
    float longest = max(extent.x, max(extent.y, extent.z));
    return min(getSurfelRadius(camera_distance), max(0.25, 0.35 * longest));
}

float getSurfelContactRadius(float surfel_radius)
{
    return 2.0 * surfel_radius;
}

// The largest radius of a surfel which can touch a position at a distance from
// the closest camera: the distance of the surfel to it is at most its radius
// more or less (the distance to the closest camera can't change faster than
// the position), and its radius grows with that distance like
// getSurfelRadius(), so a cell farther than it from the position has no
// surfel which touches it (with a little margin for the rounding)
float getSurfelMaxRadius(float camera_distance)
{
    float scale = SURFEL_CELL_SIZE / (4.0 * surfel_gi_level_distance);
    return max(camera_distance * (scale / (1.0 - scale)),
        surfel_gi_level_distance * scale) * 1.01 + 0.001;
}

// The squared distance of a position to a cell of the grid (0 inside)
float getSurfelCellDistance2(vec3 position, ivec3 cell, float cell_size)
{
    vec3 cell_min = vec3(cell) * cell_size;
    vec3 gap = max(max(cell_min - position,
        position - (cell_min + cell_size)), vec3(0.0));
    return dot(gap, gap);
}

uint excludedSurfelBands(vec3 position, ivec3 cell, float cell_size, float reach)
{
    vec3 local = (position / cell_size - vec3(cell)) * 4.0;
    float extent = reach * (4.0 / cell_size) + 0.001;
    uvec3 first = uvec3(clamp(floor(local - extent), 0.0, 4.0));
    uvec3 end = uvec3(clamp(floor(local + extent) + 1.0, 0.0, 4.0));
    uvec3 rejected = 15u & ~((uvec3(1u) << end) - (uvec3(1u) << first));
    return (rejected.x << 20u) | (rejected.y << 24u) | (rejected.z << 28u);
}

// The cells of the levels are in one hash table, a collision only puts surfels
// of another cell in a list (they are too far to be used)
uint surfelCellHash(ivec3 cell, uint level)
{
    uvec3 v = uvec3(cell) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    return v.x ^ v.y ^ v.z ^ (level * 0x9E3779B9u);
}

uint getSurfelCell(ivec3 cell, uint level)
{
    return surfelCellHash(cell, level) & (SURFEL_CELL_COUNT - 1u);
}

uint getSurfelCell(vec3 position, uint level)
{
    return getSurfelCell(surfelGICellAt(position, getSurfelCellSize(level)), level);
}

// A surfel is in the cell of its center in every level which can use it: the
// one of the pixels which it touches, and the one of the surfels which share
// their irradiance with it (surfel_gi_share.comp), up to this many times its
// radius from it
const float SURFEL_SHARING_RADIUS_SCALE = 1.75;

void binSurfel(uint id, vec3 position, float camera_distance, float radius)
{
    float reach = SURFEL_SHARING_RADIUS_SCALE * radius;
    uint first_level = getSurfelLevel(max(camera_distance - reach, 0.0));
    uint last_level = getSurfelLevel(camera_distance + reach);
    uint previous_cell = ~0u;
    for (uint level = first_level; level <= last_level; ++level)
    {
        uint cell = getSurfelCell(position, level);
        if (cell != previous_cell)
        {
            uint slot = atomicAdd(u_cells[cell].count, 1u);
            SurfelCell bucket = SurfelCell(0u, u_cells[cell].first, u_cells[cell].capacity, ~0u);
            uvec3 band = min(uvec3(fract(position / getSurfelCellSize(level)) * 4.0), uvec3(3u));
            uint record = id;
            if (first_level == last_level)
                record |= (1u << (20u + band.x)) | (1u << (24u + band.y)) | (1u << (28u + band.z));
            if (bucket.first >= SURFEL_DENSE_IDS)
            {
                uint base = surfelOctantBase(bucket);
                uint capacity = surfelOctantCapacity(bucket);
                uint octant = (band.x >> 1u) | (band.y & 2u) | ((band.z & 2u) << 1u);
                uint entry = atomicAdd(u_cell_surfels[base + octant], 1u);
                if (entry < capacity)
                    u_cell_surfels[base + 8u + octant * capacity + entry] = record;
            }
            if (slot < bucket.capacity)
                u_cell_surfels[bucket.first + slot] = record;
            else
            {
                uint link = 2u * id + (level & 1u);
                u_cell_surfels[surfelOverflowLinks() + link] =
                    atomicExchange(u_cells[cell].head, link);
            }
        }
        else if (u_cells[cell].first >= SURFEL_DENSE_IDS)
        {
            uint base = surfelOctantBase(u_cells[cell]);
            for (uint octant = 0u; octant < 8u; ++octant)
                atomicOr(u_cell_surfels[base + octant], 0x80000000u);
        }
        previous_cell = cell;
    }
}

// The first of the 2x2x2 cells of a level nearest to a position (it's at least
// half a cell from their sides)
ivec3 getSurfelNearestCells(vec3 position, float cell_size)
{
    return ivec3(floor(surfelGICenterGrid(position, cell_size)));
}

bool trySpawnSurfelInCell(uint cell, uint capacity)
{
    uint limit = uint(ceil(SURFEL_CELL_SPAWNS_PER_STEP * pc.m_steps));
    limit = min(limit, capacity - min(u_cells[cell].count, capacity));
    uint reserved = atomicAdd(u_cell_spawns[cell], 0u);
    while (reserved < limit)
    {
        uint previous = atomicCompSwap(u_cell_spawns[cell], reserved, reserved + 1u);
        if (previous == reserved)
            return true;
        reserved = previous;
    }
    return false;
}

// A random number in [0, 1) of a seed
float getSurfelRandom(inout uint seed)
{
    seed = seed * 747796405u + 2891336453u;
    uint word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word >> 8u) * (1.0 / 16777216.0);
}
