#define MESH_TEXTURES_SET 3
layout(set = 4, binding = 3) uniform sampler2DArrayShadow u_shadow_map;
#include "camera.glsl"
#include "constants_utils.glsl"
#include "pbr_utils.glsl"
#include "get_vertex_color.glsl"
#include "sample_mesh_texture.glsl"
#include "global_light_data.glsl"
#include "pbr_light.glsl"
#include "rt_utils.glsl"
#include "rt_scene.glsl"

float surfelGIShadowRandom(uint seed)
{
    seed = seed * 747796405u + 2891336453u;
    uint word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word >> 8u) * (1.0 / 16777216.0);
}

float surfelGIShadowVisibility(int index, vec3 position, vec3 origin, vec3 sun, bool has_map,
                               uint source_owner, uint ray_seed)
{
    vec3 segment;
    if (index < 0)
    {
        bool mapped = (u_shadow_type & GST_SUN) != 0 && u_shadow_size > 0;
        if (!mapped && (u_rt_shadow_type & GST_SUN) == 0)
            return 1.0;
        if (mapped && has_map)
        {
            for (int cascade = 0; cascade < SUN_CASCADES; ++cascade)
            {
                vec4 clip = u_global_light.m_shadow_projection_view_matrix[cascade] * vec4(position, 1.0);
                vec3 ndc = clip.xyz / clip.w;
                if (clip.w > 0.0 && all(lessThan(abs(ndc.xy), vec2(1.0 - 4.0 / float(u_shadow_size)))) &&
                    ndc.z > 0.0 && ndc.z < 1.0)
                    return getShadowPCF(u_shadow_map, ndc.xy * 0.5 + 0.5, cascade, ndc.z);
            }
        }
        segment = sun * RT_SHADOW_MAX;
    }
    else
    {
        vec3 source = u_global_light.m_lights[index].m_position_radius.xyz;
        if (has_map && (u_shadow_type & GST_POINTLIGHT) != 0 &&
            u_shadow_size > 0 && index < int(u_point_shadow_limit))
            return sampleOmniShadow(index, source, position);
        segment = source - origin;
    }
    float range = length(segment);
    if (range <= 0.0001)
        return 1.0;
    rayQueryEXT shadow;
    rayQueryInitializeEXT(shadow, u_tlas, gl_RayFlagsTerminateOnFirstHitEXT,
        RT_MASK_STATIC | RT_MASK_DYNAMIC, origin, 0.0001, segment / range, range);
    while (rayQueryProceedEXT(shadow))
    {
        if (rayQueryGetIntersectionTypeEXT(shadow, false) !=
            gl_RayQueryCandidateIntersectionTriangleEXT)
            continue;
        uint slot = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(shadow, false)) +
            uint(rayQueryGetIntersectionGeometryIndexEXT(shadow, false));
        RTGeometry candidate = u_rt_geometries[slot];
        if ((candidate.m_flags & RT_GEOMETRY_GROUND_GRASS) != 0u)
            continue;
        if ((candidate.m_flags & RT_GEOMETRY_STATIC) == 0u &&
            candidate.m_shading_type != RT_SHADING_GRASS &&
            candidate.m_owner != source_owner &&
            candidate.m_gi_influence < 0.999)
        {
            if (candidate.m_gi_influence <= 0.02 ||
                surfelGIShadowRandom(ray_seed ^ (slot * 1664525u + uint(index + 2))) >= candidate.m_gi_influence)
                continue;
        }
        if (passesAlphaTest(slot,
            uint(rayQueryGetIntersectionPrimitiveIndexEXT(shadow, false)),
            rayQueryGetIntersectionBarycentricsEXT(shadow, false),
            rayQueryGetIntersectionTEXT(shadow, false)))
            rayQueryConfirmIntersectionEXT(shadow);
    }
    return rayQueryGetIntersectionTypeEXT(shadow, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}

float surfelGIShadowVisibilityVolume(int index, vec3 position, vec3 sun, bool has_map)
{
    vec3 segment;
    if (index < 0)
    {
        bool mapped = (u_shadow_type & GST_SUN) != 0 && u_shadow_size > 0;
        if (!mapped && (u_rt_shadow_type & GST_SUN) == 0)
            return 1.0;
        if (mapped && has_map)
        {
            float margin = 1.0 - 2.0 / float(u_shadow_size);
            for (int cascade = 0; cascade < SUN_CASCADES; ++cascade)
            {
                vec4 clip = u_global_light.m_shadow_projection_view_matrix[cascade] * vec4(position, 1.0);
                vec3 ndc = clip.xyz / clip.w;
                if (clip.w > 0.0 && all(lessThan(abs(ndc.xy), vec2(margin))) &&
                    ndc.z > 0.0 && ndc.z < 1.0)
                    return texture(u_shadow_map, vec4(ndc.xy * 0.5 + 0.5, float(cascade), ndc.z));
            }
        }
        segment = sun * RT_SHADOW_MAX;
    }
    else
    {
        vec3 source = u_global_light.m_lights[index].m_position_radius.xyz;
        if (has_map && (u_shadow_type & GST_POINTLIGHT) != 0 &&
            u_shadow_size > 0 && index < int(u_point_shadow_limit))
        {
            vec3 to_light = source - position;
            float dist = length(to_light);
            vec3 biased = position + to_light * (0.08 / max(dist, 0.0001));
            float sscale = u_global_light.m_lights[index].m_direction_scale_offset.z;
            int face = (sscale != 0.0) ? 0 : getFaceIndex(biased - source);
            int layer = index * OMNI_FACES_PER_LIGHT + face;
            if (u_shadow_type == GST_COMBINED)
                layer += SUN_CASCADES;
            vec4 clip = u_global_light.m_lights[index].m_shadow_projection_view_matrix[face] * vec4(biased, 1.0);
            vec3 ndc = clip.xyz / clip.w;
            vec2 uv = ndc.xy * 0.5 + 0.5;
            if (clip.w <= 0.0 || uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0)
                return 1.0;
            return texture(u_shadow_map, vec4(uv, float(layer), ndc.z));
        }
        segment = source - position;
    }
    float range = length(segment);
    if (range <= 0.0001)
        return 1.0;
    rayQueryEXT shadow;
    rayQueryInitializeEXT(shadow, u_tlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT,
        RT_MASK_STATIC, position, 0.0001, segment / range, range);
    while (rayQueryProceedEXT(shadow)) {}
    return rayQueryGetIntersectionTypeEXT(shadow, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}
