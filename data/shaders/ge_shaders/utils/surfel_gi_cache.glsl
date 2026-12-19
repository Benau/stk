// Same as SurfaceLighting of GEVulkanSurfelGI (std430, 96 bytes): the data of
// every surfel which its rays need and which survives between frames
struct SurfaceLighting
{
    // The mean of the irradiance of the rays of the surfel, and the samples
    // (steps of 1/60 s) in it. A new surfel starts with the light of its
    // neighbors and of the probes, which counts as one trace at most
    vec4 local_irradiance;
    // The multi-scale mean estimator of the luminance of the rays (Frostbite
    // GIBS, the same as the one of the probes, see adaptiveBlend()): the
    // short term mean, the long term mean, the short term variance and the
    // traces in them
    vec4 statistics;
    // See packSurfelBias()
    uint ray_bias;
    // m_frame of the last trace (0 = it never traced)
    uint frame;
    // Every ray hit the back face of a thin surface: the surfel is inside
    // something and other surfels ignore it until a ray escapes
    uint buried;
    // The packed direction of the most light from the probes, see
    // surfel_gi_trace.comp (the high byte is unused)
    uint guide;
    // The triangle of the static or dynamic geometry of the surface (see
    // GEVulkanSurfelGI and surfel_gi_anchor.glsl), and its owner
    uvec4 anchor;
    // The alpha test sample of the triangle, for the cutouts
    vec4 alpha_sample;
    // The nearest and second nearest walls, see surfelWallsWeight()
    uint wall_plane;
    uint wall_plane2;
};

layout(std430, set = SURFEL_SET, binding = 12) buffer SurfaceCache
{
    SurfaceLighting lighting[];
};

// The variance of a surfel in GIBS: the deviation of the light of its traces
// around their short term mean, relative to its light. Below
// SURFEL_QUIET_NOISE the surfel is quiet: its own mean is good enough, so it
// isn't mixed with the ones of its neighbors (surfel_gi_share.comp) and it
// traces less often (surfel_gi_update.comp). At SURFEL_NOISY_NOISE and above
// its rays alone are too few
const float SURFEL_QUIET_NOISE = 0.1;
const float SURFEL_NOISY_NOISE = 0.5;

float surfelNoise(uint id)
{
    vec4 statistics = lighting[id].statistics;
    return sqrt(max(statistics.z, 0.0)) / (0.02 + statistics.y);
}

const float SURFEL_WALL_MAX_DIST = 3.0;

float surfelWallSide(uint wall, vec3 offset)
{
    if (wall == ~0u)
        return 1.0;
    float dist = float(wall >> 24u) * (SURFEL_WALL_MAX_DIST / 254.0);
    float beyond = dot(offset, unpackSnorm4x8(wall).xyz) - dist;
    return 1.0 - smoothstep(-0.015, 0.008, beyond);
}

float surfelWallsWeight(uint id, vec3 offset)
{
    return surfelWallSide(lighting[id].wall_plane, offset) *
        surfelWallSide(lighting[id].wall_plane2, offset);
}
