layout(location = 0) in vec2 f_uv;
layout(binding = 2) uniform samplerCube f_skybox_texture;

layout(location = 0) out vec4 o_color;

#include "utils/camera.glsl"
#include "utils/constants_utils.glsl"
#ifdef PBR_ENABLED
#if defined(RAY_QUERY_ENABLED) && defined(SPLIT)
#define SURFEL_GI_FORWARD
#include "utils/surfel_gi_volume.glsl"
#endif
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
#ifdef PBR_ENABLED
    if (hasFog())
    {
        vec4 far_view = u_camera.m_inverse_projection_matrix * vec4(uv, 0.0, 1.0);
        o_color.rgb = handleFog(o_color.rgb, far_view.xyz / far_view.w);
    }
#endif
}
