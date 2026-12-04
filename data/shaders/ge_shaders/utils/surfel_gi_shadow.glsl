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

float surfelGIShadowVisibility(int index, vec3 position, vec3 origin, vec3 sun, bool has_map)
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
    RT_PROCEED(shadow)
    return rayQueryGetIntersectionTypeEXT(shadow, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}
