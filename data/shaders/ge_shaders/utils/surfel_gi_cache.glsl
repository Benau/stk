struct SurfelVertexBinding
{
    vec3 coordinates;
    uint joint;
};

const uint SURFEL_MOTION_CORRECTION = ~1u;

struct SurfaceLighting
{
    vec4 local_irradiance;
    uint short_irradiance;
    float variance;
    uint ray_tail;
    uint ray_bias;
    uint frame;
    uint buried;
    uint guide;
    uint previous_local;
    uvec4 anchor;
    SurfelVertexBinding surface_binding;
    uint neighbor_rgb;
    uint neighbor_support;
    uint prior_rgb;
    uint neighbor_frame;
};

layout(std430, set = SURFEL_SET, binding = 12) buffer SurfaceCache
{
    SurfaceLighting lighting[];
};

uint surfelMotionSurface(uint id)
{
    vec3 normal = u_surfels[id].m_normal;
    vec3 axes = abs(normal);
    uint axis = axes.x > axes.y ? 0u : 1u;
    if (axes.z > axes[axis]) axis = 2u;
    uint owner = lighting[id].anchor.w;
    uint surface = owner != 0u ? owner : lighting[id].anchor.x;
    uint face = axis * 2u + uint(normal[axis] < 0.0);
    return max(1u, surfelCellHash(surfelGICellAt(u_surfels[id].m_position, getSurfelCellSize(1u)), 6u * surface + face));
}
