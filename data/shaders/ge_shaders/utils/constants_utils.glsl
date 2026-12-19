const uint GST_SUN = 1;
const uint GST_POINTLIGHT = 1 << 1;
const uint GST_COMBINED = GST_SUN | GST_POINTLIGHT;

layout (constant_id = 0) const bool u_ibl = true;
layout (constant_id = 1) const float u_specular_levels_minus_one = 0.0;
layout (constant_id = 2) const bool u_deferred = false;
// Of GESolidReflectionType, FAST samples the depth buffer, HIZ* the hiz depth
// (the number is its iteration limit)
const uint SOLID_REFLECTION_DISABLED = 0;
const uint SOLID_REFLECTION_SSR_FAST = 1;
const uint SOLID_REFLECTION_SSR_HIZ100 = 2;
const uint SOLID_REFLECTION_SSR_HIZ200 = 3;
const uint SOLID_REFLECTION_SSR_HIZ400 = 4;
// Of GEDisplaceReflectionType
const uint DISPLACE_REFLECTION_DISABLED = 0;
const uint DISPLACE_REFLECTION_SSR_FAST = 1;
const uint DISPLACE_REFLECTION_SSR_HIZ100 = 2;
const uint DISPLACE_REFLECTION_SSR_HIZ200 = 3;
const uint DISPLACE_REFLECTION_SSR_HIZ400 = 4;
// Ray traced, the displace mask is rendered by displace_mask_rt.frag
const uint DISPLACE_REFLECTION_RT = 5;
layout (constant_id = 3) const uint u_solid_reflection = 0;
layout (constant_id = 4) const uint u_displace_reflection = 0;
layout (constant_id = 5) const uint u_shadow_size = 0;
layout (constant_id = 6) const uint u_shadow_type = 0;
layout (constant_id = 7) const uint u_point_shadow_limit = 0;
// Of the split deferred FBO (see lighting_composite.frag)
layout (constant_id = 8) const bool u_glow_outline = false;
layout (constant_id = 9) const bool u_light_scatter = false;
// Of deferred_convert_color.frag, bloom is added to hdr before tonemap
layout (constant_id = 10) const bool u_bloom = false;
// The blend texture (lens dust) of the bloom is also added (needs u_bloom)
layout (constant_id = 11) const bool u_bloom_blend = false;
// Of deferred_pbr.frag, the ambient light is multiplied by the ambient
// occlusion (GEVulkanSSAO)
layout (constant_id = 12) const bool u_ssao = false;
// The GST_* shadows which are ray traced (getRTShadowType()), they have no
// shadow map so u_shadow_type doesn't have them
layout (constant_id = 13) const uint u_rt_shadow_type = 0;
// Of deferred_pbr.frag, the scale of the image of the ray traced shadow
// (GEVulkanRTShadow::getScale())
layout (constant_id = 14) const float u_rt_shadow_scale = 1.0;
// Of lighting_composite.frag, the light shafts (GEVulkanGodRays) are added
layout (constant_id = 15) const bool u_god_rays = false;
// Of deferred_pbr.frag, the irradiance of the surfels (GEVulkanSurfelGI) is mixed
// with the one of the environment map by its coverage
layout (constant_id = 16) const bool u_surfel_gi = false;
// Of deferred_pbr.frag, the reflection of the glossy solid materials
// (GEVulkanSolidReflection) is added to the lit color
layout (constant_id = 17) const bool u_solid_reflection_image = false;
// Of deferred_pbr.frag, the reflection of GEVulkanSolidReflection is the
// stochastic one (utils/stochastic_reflection.glsl): a half size target of
// the radiance premultiplied by its coverage, which is upsampled and mixed
// with the specular IBL by the coverage (needs u_solid_reflection_image)
layout (constant_id = 18) const bool u_stochastic_reflection = false;
// Gloss (specval of the OpenGL renderer) of a pixel which reflects, see
// SSRIsReflective
const float SOLID_REFLECTION_MIN_GLOSS = 0.5;
#include "golden_ratio.glsl"
const float SPECULAR_GI_TRACE_ONLY_ROUGHNESS = PHI * PHI;
const float SPECULAR_GI_MAX_TRACE_ROUGHNESS =
    !u_surfel_gi && u_solid_reflection != SOLID_REFLECTION_DISABLED ?
    PHI : 1.0 - SOLID_REFLECTION_MIN_GLOSS;

bool tracesSpecularGI(float gloss)
{
    return gloss >= 1.0 - SPECULAR_GI_MAX_TRACE_ROUGHNESS;
}

float surfelSpecularProbability(float perceptual_roughness)
{
    return smoothstep(SPECULAR_GI_TRACE_ONLY_ROUGHNESS,
        1.0 - SOLID_REFLECTION_MIN_GLOSS, perceptual_roughness);
}

vec3 convertColor(vec3 input_color)
{
    if (u_ibl)
    {
        return (input_color * (6.5 * input_color + 0.45)) /
            (input_color * (5.0 * input_color + 1.75) + 0.05);
    }
    else
    {
        return (input_color * (7.0 * input_color + 0.75)) /
            (input_color * (5.0 * input_color + 1.75) + 0.05);
    }
}

// Inverse of convertColor (for each channel y = x * (a * x + b) /
// (x * (5 * x + 1.75) + 0.05), so (5 * y - a) * x^2 + (1.75 * y - b) * x +
// 0.05 * y = 0, which has a single positive root), used to read hdr back from
// a tonemapped color. The curve is clamped by an 8 bit unorm output (1.0 is
// reached with x = 0.55 or 0.90 if u_ibl), anything brighter is lost, it needs
// a float output to reach the asymptote of the curve (a / 5)
vec3 inverseConvertColor(vec3 y)
{
    float a = u_ibl ? 6.5 : 7.0;
    float b = u_ibl ? 0.45 : 0.75;
    // The asymptote can't be reached, this keeps the result finite (about
    // 1000 at most) if the output has a higher range than unorm
    y = clamp(y, vec3(0.0), vec3(a * 0.2 - 0.0004));
    vec3 qa = 5.0 * y - a;
    vec3 qb = 1.75 * y - b;
    vec3 qc = 0.05 * y;
    vec3 d = sqrt(max(qb * qb - 4.0 * qa * qc, vec3(0.0)));
    return (2.0 * qc) / max(d - qb, vec3(1e-20));
}

int getFaceIndex(vec3 d)
{
    vec3 a = abs(d);
    int face;
    if(a.x > a.y && a.x > a.z)
        face = d.x > 0 ? 0 : 1;
    else if(a.y > a.z)
        face = d.y > 0 ? 2 : 3;
    else
        face = d.z > 0 ? 4 : 5;
    return face;
}
