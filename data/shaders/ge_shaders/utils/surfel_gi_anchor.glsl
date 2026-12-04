#include "../../utils/get_world_location.vert"
#include "skin_influences.glsl"

layout(std430, set = RT_SCENE_SET, binding = 5) readonly buffer SurfelJointPoses
{
    mat4 u_surfel_joint_poses[];
};

const uint SURFEL_NO_JOINT = ~0u;
const uint SURFEL_TWO_SIDED = ~1u;

struct SurfelAttachment
{
    vec3 position;
    vec3 normal;
    vec3 plane_normal;
    float bias;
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

SurfelVertexBinding bindSurfelVertex(RTGeometry geometry, uvec4 anchor, vec3 position)
{
    SurfelVertexBinding binding = SurfelVertexBinding(vec3(0.0), SURFEL_NO_JOINT);
    uint joint_count = geometry.m_joint_range >> 16u;
    bool cutout = hasRTAlphaTest(geometry.m_shading_type);
    if (joint_count == 0u && !cutout)
        return binding;
    uvec3 vertices = surfelTriangle(geometry, anchor.y);
    vec2 bary = unpackUnorm2x16(anchor.z);
    if (cutout)
    {
        binding.coordinates = getRTAlphaSample(geometry, vertices, vec3(1.0 - bary.x - bary.y, bary));
        if (geometry.m_shading_type != RT_SHADING_UNLIT)
            binding.joint = SURFEL_TWO_SIDED;
        return binding;
    }
    vec3 factors = vec3(max(0.0, 1.0 - bary.x - bary.y), bary);
    ivec4 joints[3];
    vec4 weights[3];
    for (int corner = 0; corner < 3; ++corner)
    {
        readSkinInfluences(geometry.m_skin_word, vertices[corner], joints[corner], weights[corner]);
        weights[corner] *= factors[corner];
    }
    float best = 0.0;
    for (int corner = 0; corner < 3; ++corner)
    for (int lane = 0; lane < 4; ++lane)
    {
        uint joint = uint(joints[corner][lane]);
        if (weights[corner][lane] <= 0.0 || joint >= joint_count)
            continue;
        float influence = 0.0;
        for (int vertex = 0; vertex < 3; ++vertex)
            influence += dot(weights[vertex], vec4(equal(joints[vertex], ivec4(joint))));
        if (influence > best || (influence == best && joint < binding.joint))
        {
            best = influence;
            binding.joint = joint;
        }
    }
    if (binding.joint != SURFEL_NO_JOINT)
    {
        mat4 pose = u_surfel_joint_poses[(geometry.m_joint_range & 0xffffu) + binding.joint];
        if (abs(determinant(mat3(pose))) < 1e-12)
            binding.joint = SURFEL_NO_JOINT;
        else
            binding.coordinates = inverse(mat3(pose)) * (position - pose[3].xyz);
    }
    return binding;
}

vec3 surfelVertexNormal(RTGeometry geometry, uvec3 vertices, vec2 bary, mat3 world_to_object)
{
    vec3 normal = getRTVertexNormal(geometry, vertices.x) * (1.0 - bary.x - bary.y) +
        getRTVertexNormal(geometry, vertices.y) * bary.x + getRTVertexNormal(geometry, vertices.z) * bary.y;
    if (geometry.m_owner != 0u && geometry.m_joint_range == 0u)
        return rotateVector(geometry.m_draw_rotation, normal);
    return normal * world_to_object;
}

bool reconstructSurfel(RTGeometry geometry, uvec4 anchor, mat4x3 object_to_world,
    mat3 world_to_object, SurfelVertexBinding binding, out SurfelAttachment surface)
{
    uvec3 vertices = surfelTriangle(geometry, anchor.y);
    vec2 bary = unpackUnorm2x16(anchor.z);
    vec3 base = getRTVertexPosition(geometry, vertices.x);
    vec3 edge1 = getRTVertexPosition(geometry, vertices.y) - base;
    vec3 edge2 = getRTVertexPosition(geometry, vertices.z) - base;
    vec3 local_plane = cross(edge1, edge2);
    if (binding.joint < (geometry.m_joint_range >> 16u))
    {
        mat4 pose = u_surfel_joint_poses[(geometry.m_joint_range & 0xffffu) + binding.joint];
        vec3 target = (pose * vec4(binding.coordinates, 1.0)).xyz;
        vec3 relative = world_to_object * (target - object_to_world[3]) - base;
        float area = dot(local_plane, local_plane);
        if (area > 1e-24 && abs(determinant(mat3(pose))) >= 1e-12)
        {
            vec2 projected = vec2(dot(cross(relative, edge2), local_plane),
                dot(cross(edge1, relative), local_plane)) / area;
            vec2 delta = projected - bary;
            vec3 step = vec3(-delta.x - delta.y, delta);
            vec3 start = vec3(1.0 - bary.x - bary.y, bary);
            vec3 limits = max(start, vec3(0.0)) / max(-step, vec3(1e-20));
            float fraction = 1.0;
            for (int corner = 0; corner < 3; ++corner)
                if (step[corner] < 0.0) fraction = min(fraction, limits[corner]);
            float distance_to_camera = getSurfelCameraDistance(target);
            float travel = length(mat3(object_to_world) * (edge1 * delta.x + edge2 * delta.y));
            fraction = min(fraction, 0.25 * getSurfelRadius(distance_to_camera) / max(travel, 1e-20));
            bary += fraction * delta;
        }
    }
    precise vec3 local = base + fma(edge1, vec3(bary.x), edge2 * bary.y);
    precise vec3 position = mat3(object_to_world) * local + object_to_world[3];
    vec3 normal = surfelVertexNormal(geometry, vertices, bary, world_to_object);
    vec3 world_plane = local_plane * world_to_object;
    float area2 = dot(world_plane, world_plane);
    if (area2 <= 1e-24 || dot(normal, normal) <= 1e-12)
        return false;
    surface.position = position;
    surface.normal = normalize(normal);
    float inv_area = inversesqrt(area2);
    surface.plane_normal = world_plane * inv_area;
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
    if (lighting[id].surface_binding.joint != SURFEL_TWO_SIDED)
        return false;
    offset = -offset;
    return true;
}
