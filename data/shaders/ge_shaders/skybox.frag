layout(location = 0) in vec2 f_uv;
layout(binding = 2) uniform samplerCube f_skybox_texture;

layout(location = 0) out vec4 o_color;

#include "utils/camera.glsl"
#include "utils/constants_utils.glsl"
#if defined(RAY_QUERY_ENABLED) && defined(SPLIT)
#define SURFEL_GI_FORWARD
#include "utils/surfel_gi_volume.glsl"
#include "utils/global_light_data.glsl"
#include "utils/surfel_gi_fog.glsl"
#endif

void main()
{
    vec2 uv = 2.0f * f_uv - 1.0f;
    vec4 front = u_camera.m_inverse_projection_view_matrix * vec4(uv, -1.0, 1.0);
    vec4 back = u_camera.m_inverse_projection_view_matrix * vec4(uv, 1.0, 1.0);
    vec3 dir = back.xyz / back.w - front.xyz / front.w;
    o_color = texture(f_skybox_texture, dir);
#ifdef SURFEL_GI_FORWARD
    if (u_surfel_gi && u_global_light.m_fog_density > 0.0)
    {
        vec4 far_view = u_camera.m_inverse_projection_matrix * vec4(uv, 0.0, 1.0);
        float distance_to_eye = length(far_view.xyz / far_view.w);
        float opacity = trackFogOpacity(fogOpacity(u_global_light.m_fog_density * distance_to_eye));
        o_color.rgb += opacity * trackFogColor(distance_to_eye, true);
    }
#endif
}
