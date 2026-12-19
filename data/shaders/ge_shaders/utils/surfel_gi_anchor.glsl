#include "../../utils/get_world_location.vert"

struct SurfelAttachment
{
    vec3 position;
    vec3 normal;
    vec3 plane_normal;
    float bias;
    vec4 alpha_sample;
};

mat3 surfelAbsMatrix(mat3 transform)
{
    return mat3(abs(transform[0]), abs(transform[1]), abs(transform[2]));
}

uvec3 surfelTriangle(RTGeometry geometry, uint primitive)
{
    uint first = primitive * 3u;
    return uvec3(getRTIndex(geometry, first), getRTIndex(geometry, first + 1u),
        getRTIndex(geometry, first + 2u));
}

uint packSurfelBarycentrics(vec2 bary)
{
    uint packed = packUnorm2x16(bary);
    uint first = packed & 0xffffu;
    return first | (min(packed >> 16u, 0xffffu - first) << 16u);
}

vec3 surfelVertexNormal(RTGeometry geometry, uvec3 vertices, vec2 bary, mat3 world_to_object)
{
    vec3 normal = getRTVertexNormal(geometry, vertices.x) * (1.0 - bary.x - bary.y) +
        getRTVertexNormal(geometry, vertices.y) * bary.x + getRTVertexNormal(geometry, vertices.z) * bary.y;
    if ((geometry.m_flags & RT_GEOMETRY_CACHE_VERTEX) != 0u)
        return rotateVector(geometry.m_draw_rotation, normal);
    return normal * world_to_object;
}

bool reconstructSurfel(RTGeometry geometry, uvec4 anchor, mat4x3 object_to_world,
    mat3 world_to_object, out SurfelAttachment surface)
{
    uvec3 vertices = surfelTriangle(geometry, anchor.y);
    vec2 bary = unpackUnorm2x16(anchor.z);
    vec3 base = getRTVertexPosition(geometry, vertices.x);
    vec3 edge1 = getRTVertexPosition(geometry, vertices.y) - base;
    vec3 edge2 = getRTVertexPosition(geometry, vertices.z) - base;
    vec3 local_plane = cross(edge1, edge2);
    precise vec3 local = base + fma(edge1, vec3(bary.x), edge2 * bary.y);
    precise vec3 position = mat3(object_to_world) * local + object_to_world[3];
    vec3 normal = surfelVertexNormal(geometry, vertices, bary, world_to_object);
    vec3 world_plane = local_plane * world_to_object;
    float area2 = dot(world_plane, world_plane);
    if (area2 <= 1e-24 || dot(normal, normal) <= 1e-12)
        return false;
    surface.position = position;
    surface.alpha_sample = vec4(0.0);
    vec3 vertex_normal = normalize(normal);
    float inv_area = inversesqrt(area2);
    surface.plane_normal = world_plane * inv_area;
    float agreement = dot(surface.plane_normal, vertex_normal);
    surface.normal = hasRTAlphaTest(geometry.m_shading_type) || abs(agreement) >= 0.98 ? vertex_normal :
        (agreement < 0.0 ? -surface.plane_normal : surface.plane_normal);
    vec3 edges = max(abs(edge1), abs(edge2));
    float extent = max(edges.x, max(edges.y, edges.z));
    vec3 translation = abs(object_to_world[3]);
    vec3 local_span = abs(base) + 3.0 * extent +
        surfelAbsMatrix(world_to_object) * (abs(position) + translation);
    vec3 world_span = abs(position) + translation + surfelAbsMatrix(mat3(object_to_world)) * abs(local);
    const float float_epsilon = 1.1920929e-7;
    surface.bias = max(1e-6, 2.0 * float_epsilon * (dot(abs(local_plane) * inv_area, local_span) +
        dot(abs(surface.plane_normal), world_span)));
    return true;
}

uint packSurfelBias(vec3 plane_normal, float signed_distance)
{
    return packUnorm4x8(vec4(octUV(plane_normal), 0.0, 0.0)) |
        packHalf2x16(vec2(0.0, signed_distance));
}

vec3 surfelRayOffset(uint packed_bias)
{
    return DecodeNormal(unpackUnorm4x8(packed_bias).xy) * unpackHalf2x16(packed_bias).y;
}

bool orientSurfelRay(uint id, vec3 direction, inout vec3 offset)
{
    if (dot(direction, offset) > 0.0)
        return true;
    if (lighting[id].alpha_sample.w == 0.0)
        return false;
    offset = -offset;
    return true;
}
