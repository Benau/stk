#include "../../utils/fog_scatter.glsl"

#if defined(SURFEL_GI_FORWARD) || defined(SURFEL_SET)
float fogSliceDistance(int boundary)
{
    return SURFEL_CELL_SIZE * (exp2(float(boundary) / 3.0) - 1.0);
}

int fogColumnOffset(ivec2 column)
{
    return (column.y * SURFEL_GI_FOG_GRID.x + column.x) * SURFEL_GI_FOG_SLICES;
}
#endif

#ifndef SURFEL_SET
vec3 trackFogColor(float distance_to_eye, bool sunlight_only)
{
    vec3 albedo = u_global_light.m_fog_color.rgb;
#ifdef SURFEL_GI_FORWARD
    if (u_surfel_gi && distance_to_eye > 0.0 && any(greaterThan(albedo, vec3(0.0))))
    {
        uint views = min(volume_info.x, min(4u, uint(probe_layers.length())));
        for (uint view = 0u; view < views; ++view)
        {
            if (probe_layers[view].fog_viewport != u_camera.m_viewport)
                continue;
            float density = u_global_light.m_fog_density;
            int slice = min(int(3.0 * log2(1.0 + distance_to_eye / SURFEL_CELL_SIZE)), SURFEL_GI_FOG_SLICES - 1);
            float begin = fogSliceDistance(slice);
            float end = fogSliceDistance(slice + 1);
            float covered = fogOpacity(density * min(end, distance_to_eye));
            float fraction = fogOpacity(density * (min(end, distance_to_eye) - begin)) /
                fogOpacity(density * (end - begin)) * fogOpacity(density * end) / covered;
            vec2 uv = (gl_FragCoord.xy - u_camera.m_viewport.xy) / u_camera.m_viewport.zw;
            vec2 grid = clamp(uv * vec2(SURFEL_GI_FOG_GRID) - 0.5, vec2(0.0), vec2(SURFEL_GI_FOG_GRID - 1));
            int field = sunlight_only ? 1 : 0;
            vec3 light = vec3(0.0);
            for (int tap = 0; tap < 4; ++tap)
            {
                ivec2 corner = ivec2(tap & 1, tap >> 1);
                int offset = fogColumnOffset(min(ivec2(grid) + corner, SURFEL_GI_FOG_GRID - 1));
                vec3 before = unpackSurfelGIRGB(probe_layers[view].fog[offset + max(slice - 1, 0)][field]);
                vec3 after = unpackSurfelGIRGB(probe_layers[view].fog[offset + slice][field]);
                vec2 weights = mix(1.0 - fract(grid), fract(grid), vec2(corner));
                light += weights.x * weights.y * mix(before, after, clamp(fraction, 0.0, 1.0));
            }
            return albedo * light;
        }
        return vec3(0.0);
    }
#endif
    return sunlight_only ? vec3(0.0) : albedo;
}

vec3 handleFog(vec3 hdr, vec3 view_position)
{
    float density = u_global_light.m_fog_density;
    if (density > 0.0)
    {
        float distance_to_eye = length(view_position);
        float opacity = trackFogOpacity(fogOpacity(density * distance_to_eye));
#ifdef SURFEL_GI_FORWARD
        if (u_surfel_gi)
            return mix(hdr, trackFogColor(distance_to_eye, false), opacity);
#endif
        hdr += u_global_light.m_fog_color.rgb * opacity;
    }
    return hdr;
}

vec3 applyTransparentFog(vec3 color, vec3 world_position)
{
    if (u_global_light.m_fog_density <= 0.0)
        return color;
    float distance_to_eye = distance(u_camera.m_inverse_view_matrix[3].xyz, world_position);
    float opacity = trackFogOpacity(smoothstep(u_global_light.m_fog_range.x,
        u_global_light.m_fog_range.y, distance_to_eye));
    return opacity > 0.0 ? mix(color, trackFogColor(distance_to_eye, false), opacity) : color;
}
#endif
