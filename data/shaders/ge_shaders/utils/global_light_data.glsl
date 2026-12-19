#include "../../utils/fog_scatter.glsl"

struct LightData
{
    vec4  m_position_radius;
    vec4  m_color_inverse_square_range;
    vec4  m_direction_scale_offset; // Spotlight only
    vec4  m_gi_params;              // x: GI influence weight in [0, 1]
    mat4  m_shadow_projection_view_matrix[OMNI_FACES_PER_LIGHT];
};

layout(std140, set = 1, binding = 3) uniform GlobalLightBuffer
{
    mat4  m_shadow_projection_view_matrix[SUN_CASCADES];
    mat4  m_shadow_view_matrix;
    vec3  m_ambient_color;
    float m_fog_asymmetry;
    vec3  m_sun_color;
    float m_sun_angle_tan_half;
    vec3  m_sun_direction;
    float m_fog_inv_range;
    vec3  m_fog_albedo;
    float m_fog_coverage;
    vec3  m_skytop_color;
    int   m_light_count;
    vec3  m_fog_emission;
    float m_fog_start;
    vec4  m_fog_volumetric;
    vec3  m_sun_disk_position;
    float m_fog_scatter_ratio;
    vec3  m_sun_disk_radiance;
    float m_sun_disk_chord;
    LightData m_lights[MAX_RENDERING_LIGHT];
} u_global_light;

bool hasFog()
{
    return u_global_light.m_fog_inv_range > 0.0 && u_global_light.m_fog_coverage > 0.0;
}

float fogProgress(float distance_to_eye)
{
    float depth = (distance_to_eye - u_global_light.m_fog_start) * u_global_light.m_fog_inv_range;
    return smoothstep(0.0, 1.0, depth);
}

float fogDistanceFromProgress(float progress)
{
    float depth = 0.5 - sin(asin(clamp(1.0 - 2.0 * progress, -1.0, 1.0)) / 3.0);
    return u_global_light.m_fog_start + depth / u_global_light.m_fog_inv_range;
}

float fogProgressDensity(float travel)
{
    float depth = clamp(travel * u_global_light.m_fog_inv_range, 0.0, 1.0);
    return 6.0 * depth * (1.0 - depth) * u_global_light.m_fog_inv_range;
}

float fogPathOpacity(float distance_to_eye)
{
    return u_global_light.m_fog_coverage * fogProgress(distance_to_eye);
}

float fogAsymmetry()
{
    return u_global_light.m_fog_asymmetry;
}

float fogAmbientIntensity()
{
    return u_global_light.m_fog_volumetric.x;
}

float fogJitter()
{
    return u_global_light.m_fog_volumetric.y;
}

int fogStepCount()
{
    return max(int(u_global_light.m_fog_volumetric.z), 1);
}

float fogCoreRadiusSq()
{
    return max(u_global_light.m_fog_volumetric.w, 1e-4);
}

float fogSunPhase(vec3 world_ray)
{
    return fogPhase(dot(world_ray, u_global_light.m_sun_direction), fogAsymmetry());
}
