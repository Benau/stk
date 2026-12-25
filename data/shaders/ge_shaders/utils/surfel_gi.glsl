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
// surfel_gi_probe.comp:  sums the surfels of every cell into its ambient cube,
//                        for the pixels which the surfels don't cover
// surfel_gi_apply.comp:  the irradiance of every pixel from the surfels of its
//                        cell, and a new surfel where the surfels don't cover
//                        the static scene enough
//
// The scene, the sun and the sky don't change, so the irradiance doesn't
// either once the surfels converged. With the frame cache (SURFEL_CACHE_FRAME)
// it's reused: a converged surfel traces a few rays only every
// SURFEL_CACHED_TRACE_PERIOD frames (its mean has more samples, so it's not
// noisier), and a pixel whose surfels converged and cover it fully keeps its
// irradiance in the next frames while its surface stays on the screen (the
// history of surfel_gi_apply.comp), only every SURFEL_HISTORY_PERIOD frames it
// looks for its surfels again.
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
    // The pool is cleared (surfel_gi_clear.comp)
    uint m_reset;
    // The env set (surfel_gi_trace.comp) has the skybox, not the dummy one
    uint m_has_skybox;
    // Milliseconds since the start (wraps), for the life of the surfels
    uint m_time;
    // Time of the frame in steps of 1/60 s (SURFEL_STEPS_PER_SECOND), so
    // the surfels fill in and follow the lighting in the same time at any
    // frame rate
    float m_steps;
    // The surfels of the pool in use: SURFEL_PER_CAMERA for every viewport
    // (the buffers have room for the most viewports), so the budget of a
    // camera doesn't depend on how many players share the screen
    uint m_surfel_count;
    // SURFEL_CACHE_* bits
    uint m_cache;
    // The viewport of surfel_gi_apply.comp (its u_prev_cameras)
    uint m_viewport_index;
    // The list of u_trace_lists which surfel_gi_trace.comp traces with the
    // frame cache (SURFEL_TRACE_*)
    uint m_trace_list;
    // SURFEL_OPTION_* bits
    uint m_options;
} pc;

// The frame cache, the irradiance which doesn't change anymore is reused (see
// above)
const uint SURFEL_CACHE_FRAME = 1u;

// Bits of pc.m_options
// A new surfel is moved along its normal by getSurfelSpawnBias()
const uint SURFEL_OPTION_SPAWN_BIAS = 1u;
// What the hits of surfel_gi_trace.comp don't have, to measure the cost of it
// (GERayTracingConfig::m_gi_trace_experiment)
const uint SURFEL_OPTION_HIT_NO_TEXTURES = 2u;
const uint SURFEL_OPTION_HIT_NO_SHADOW = 4u;
const uint SURFEL_OPTION_HIT_NO_SHADING = 8u;
// The reasons of the misses are counted in u_misses.m_stats (the profile)
const uint SURFEL_OPTION_STATS = 16u;
// Bits 16 to 23 are the history period, this is the next one
// GERayTracingConfig::m_gi_skip_nearby
const uint SURFEL_OPTION_SKIP_NEARBY = 1u << 24u;
// The part of its radius, so it still covers the pixels of its surface (they
// are in the plane of the surfel up to half of the radius)
const float SURFEL_SPAWN_BIAS = 0.04;
// The history of surfel_gi_apply.comp was written by the last frame, with the
// cameras of u_prev_cameras
const uint SURFEL_CACHE_HISTORY = 2u;
// The pixels which can't be reused are in a list for surfel_gi_gather.comp
// (see surfel_gi_apply.comp)
const uint SURFEL_CACHE_DEFER = 4u;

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
    // Steps (m_steps of the push constants) of the samples in the mean of the
    // irradiance, up to SURFEL_MAX_SAMPLES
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

// Number of surfels in every cell of the grid of the frame, a surfel is in the
// cell of its center (it can be more than SURFEL_CELL_CAPACITY, the others are
// not in the cell then, and no surfel spawns in it)
layout(std430, set = SURFEL_SET, binding = 5) buffer SurfelCellCount
{
    uint u_cell_count[];
};

// SURFEL_CELL_CAPACITY surfels of every cell
layout(std430, set = SURFEL_SET, binding = 6) buffer SurfelCellSurfels
{
    uint u_cell_surfels[];
};

// The same, 4 surfels at a time (SURFEL_CELL_CAPACITY is a multiple of 4)
layout(std430, set = SURFEL_SET, binding = 6) buffer SurfelCellSurfels4
{
    uvec4 u_cell_surfels4[];
};

// Number of surfels spawned in every cell in this frame (cleared with the
// cells), see trySpawnSurfelInCell()
layout(std430, set = SURFEL_SET, binding = 7) buffer SurfelCellSpawns
{
    uint u_cell_spawns[];
};

// The ambient cube of the surfels of a cell of the grid (see
// surfel_gi_probe.comp and getNearbyIrradiance of utils/surfel_gi_apply.glsl):
// the surfels around a pixel are averaged once per cell, not once per pixel,
// so the pixels which the surfels don't cover (a kart, the grass) are cheap
struct SurfelProbe
{
    // The cell it is for: the bits of its position and its level + 1 (0 if no
    // surfel is in the slot in the frame, or another cell hashed to it)
    ivec4 m_key;
    // The 6 faces (+x, -x, +y, -y, +z, -z) of the mean of the irradiance of
    // the surfels of the cell weighted by their facing and confidence, and
    // the mean of those weights (not their sums, so the coverage which a
    // pixel reads doesn't change with the number of surfels of the cell, nor
    // when one of them spawns or is recycled)
    vec4 m_faces[6];
};

layout(std430, set = SURFEL_SET, binding = 12) buffer SurfelProbes
{
    SurfelProbe u_probes[];
};

// The key of the probe of a cell, the position and the level of the cell
ivec4 getSurfelProbeKey(ivec3 cell_position, uint level)
{
    return ivec4(cell_position, int(level) + 1);
}

// The direction of a face of a SurfelProbe
vec3 getSurfelProbeFaceDir(uint face)
{
    vec3 dir = vec3(0.0);
    dir[face >> 1u] = (face & 1u) == 0u ? 1.0 : -1.0;
    return dir;
}

// With the frame cache, the surfels which surfel_gi_trace.comp traces in the
// frame, put in 2 lists by surfel_gi_update.comp: the ones which didn't
// converge (they trace SURFEL_YOUNG_RAY_SCALE times the rays) and the
// converged ones whose turn it is. A group of threads takes as long as its
// slowest one, so mixed in one dispatch every group would trace the rays of a
// surfel which didn't converge, and the converged ones which don't trace in
// the frame would still take a thread. Every list has its indirect dispatch
// (x, y, z groups of 64) and its count, the ids of list i start at
// i * pc.m_surfel_count
layout(std430, set = SURFEL_SET, binding = 11) buffer SurfelTraceLists
{
    uint m_dispatch[2][3];
    uint m_count[2];
    uint m_ids[];
} u_trace_lists;

const uint SURFEL_TRACE_YOUNG = 0u;
const uint SURFEL_TRACE_CONVERGED = 1u;

// Surfels of the pool for every viewport, they are shared by the cameras (a
// surface seen by two of them has the same surfels), see pc.m_surfel_count
const uint SURFEL_PER_CAMERA = 32768u;
const uint SURFEL_CELL_COUNT = 65536u;
const uint SURFEL_CELL_CAPACITY = 64u;
// New surfels of a cell in a step (1/60 s), see trySpawnSurfelInCell()
const float SURFEL_CELL_SPAWNS_PER_STEP = 8.0;
// The constants of time are in steps of 1/60 s (pc.m_steps is the time of the
// frame in them), not in frames: a slower GPU has fewer frames in a second
const float SURFEL_STEPS_PER_SECOND = 60.0;
// Rays of a surfel in a frame and the steps of the samples of the mean of the
// irradiance: the irradiance follows a change of the lighting in about 64
// steps (a frame of a slower GPU is a sample which weighs more)
const uint SURFEL_RAYS = 4u;
const float SURFEL_MAX_SAMPLES = 64.0;
// Steps of samples a surfel needs to count fully, a new surfel has a noisy
// mean
const float SURFEL_CONFIDENT_SAMPLES = 8.0;
// With the frame cache, a surfel with SURFEL_MAX_SAMPLES converged: it only
// traces in one of SURFEL_CACHED_TRACE_PERIOD frames (they take turns), and its
// mean has up to SURFEL_CACHED_MAX_SAMPLES steps, so the same number of rays
// (it follows a change of the lighting slower, which only happens when the
// static scene is built again, and the pool is cleared then)
const uint SURFEL_CACHED_TRACE_PERIOD = 8u;
const float SURFEL_CACHED_MAX_SAMPLES =
    SURFEL_MAX_SAMPLES * float(SURFEL_CACHED_TRACE_PERIOD);
// With the frame cache, a surfel with fewer than SURFEL_MAX_SAMPLES traces
// this many times SURFEL_RAYS in a frame, see surfel_gi_trace.comp
const uint SURFEL_YOUNG_RAY_SCALE = 4u;
// With the frame cache, the rays of a surfel in surfel_gi_trace.comp are
// traced by SURFEL_RAYS_PER_THREAD each of several threads (the threads of a
// surfel in the lists, see getSurfelTraceThreads()): the lists only have a
// few thousand surfels, one thread per surfel is so few waves that the gpu
// mostly waits for the rays one after another
const uint SURFEL_RAYS_PER_THREAD = 1u;

// The threads of a surfel of a list of u_trace_lists in surfel_gi_trace.comp
uint getSurfelTraceThreads(uint list)
{
    uint rays = list == SURFEL_TRACE_YOUNG ?
        SURFEL_RAYS * SURFEL_YOUNG_RAY_SCALE : SURFEL_RAYS;
    return rays / SURFEL_RAYS_PER_THREAD;
}

// With the frame cache, a pixel which reuses its irradiance looks for its
// surfels again in one of SURFEL_HISTORY_PERIOD frames at least: it keeps them
// alive (8 frames are less than SURFEL_MIN_LIFE above 16 FPS), and it follows
// their radius, which changes with the distance to the camera
const uint SURFEL_HISTORY_PERIOD = 8u;
// The period of the tiles of the config (bits 16 to 23 of pc.m_options), 0 is
// SURFEL_HISTORY_PERIOD
uint getSurfelHistoryPeriod()
{
    uint period = (pc.m_options >> 16u) & 255u;
    return period == 0u ? SURFEL_HISTORY_PERIOD : period;
}
// Milliseconds a surfel which no pixel uses is kept, when the pool has enough
// free surfels (a quarter of the pool, SURFEL_LOW_POOL_PER_CAMERA per camera)
const uint SURFEL_MAX_LIFE = 5000u;
// With fewer free surfels than SURFEL_LOW_POOL_PER_CAMERA of every camera the
// life is shorter, down to SURFEL_MIN_LIFE when the pool is empty: the surfels
// which nothing used for the longest are recycled first, so a fast camera
// which keeps seeing new surfaces (a tunnel after a valley) doesn't wait for
// the old ones to expire
const uint SURFEL_MIN_LIFE = 500u;
const int SURFEL_LOW_POOL_PER_CAMERA = 8192;
// A surfel farther than it from all the cameras is recycled
const float SURFEL_MAX_DISTANCE = 1000.0;
#include "surfel_gi_scale.glsl"

// The cameras of all the viewports are in the push constants
float getSurfelCameraDistance(vec3 position)
{
    float d = 1.0e10;
    for (uint i = 0u; i < pc.m_camera_count; i++)
        d = min(d, distance(position, pc.m_cameras[i].xyz));
    return d;
}

// How far a new surfel is moved along the normal of its surface
float getSurfelSpawnBias(float radius)
{
    return radius * SURFEL_SPAWN_BIAS;
}

// The largest radius of a surfel which can touch a position at a distance from
// the closest camera: the distance of the surfel to it is at most its radius
// more or less (the distance to the closest camera can't change faster than
// the position), and its radius grows with that distance like
// getSurfelRadius(), so a cell farther than it from the position has no
// surfel which touches it (with a little margin for the rounding)
float getSurfelMaxRadius(float camera_distance)
{
    const float scale = SURFEL_CELL_SIZE / (4.0 * SURFEL_LEVEL_DISTANCE);
    return max(camera_distance * (scale / (1.0 - scale)),
        SURFEL_LEVEL_DISTANCE * scale) * 1.01 + 0.001;
}

// The squared distance of a position to a cell of the grid (0 inside)
float getSurfelCellDistance2(vec3 position, ivec3 cell, float cell_size)
{
    vec3 cell_min = vec3(cell) * cell_size;
    vec3 gap = max(max(cell_min - position,
        position - (cell_min + cell_size)), vec3(0.0));
    return dot(gap, gap);
}

// The cells of the levels are in one hash table, a collision only puts surfels
// of another cell in a list (they are too far to be used)
uint getSurfelCell(ivec3 cell, uint level)
{
    uvec3 v = uvec3(cell) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    return (v.x ^ v.y ^ v.z ^ (level * 0x9E3779B9u)) &
        (SURFEL_CELL_COUNT - 1u);
}

uint getSurfelCell(vec3 position, uint level)
{
    return getSurfelCell(ivec3(floor(position / getSurfelCellSize(level))),
        level);
}

// The first of the 2x2x2 cells of a level nearest to a position (it's at least
// half a cell from their sides)
ivec3 getSurfelNearestCells(vec3 position, float cell_size)
{
    return ivec3(floor(position / cell_size - 0.5));
}

// The new surfels of a frame are only in the grid in the next one, so every
// group of pixels which sees an empty cell would spawn in it in the same
// frame: a cell gets at most SURFEL_CELL_CAPACITY surfels with the ones
// spawned in this frame. And only SURFEL_CELL_SPAWNS_PER_STEP of them in a
// step: a cell comes into view as a thin strip at the side of the screen (the
// floor behind a camera which moves back), which is the least covered pixel
// of many groups, they would fill the whole cell on the strip and the rest of
// it would never get a surfel. The next frames spawn where the surfels of
// this one don't cover it. Returns false if it's full
bool trySpawnSurfelInCell(uint cell)
{
    if (u_cell_count[cell] >= SURFEL_CELL_CAPACITY)
        return false;
    uint spawned = atomicAdd(u_cell_spawns[cell], 1u);
    return spawned < uint(ceil(SURFEL_CELL_SPAWNS_PER_STEP * pc.m_steps)) &&
        u_cell_count[cell] + spawned < SURFEL_CELL_CAPACITY;
}

// A random number in [0, 1) of a seed
float getSurfelRandom(inout uint seed)
{
    seed = seed * 747796405u + 2891336453u;
    uint word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word >> 8u) * (1.0 / 16777216.0);
}
