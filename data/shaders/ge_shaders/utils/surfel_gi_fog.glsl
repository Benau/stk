#if defined(SURFEL_GI_FORWARD) || defined(SURFEL_SET)
float fogSliceDistance(int boundary)
{
    return SURFEL_CELL_SIZE * (exp2(float(boundary) / 6.0) - 1.0);
}

float fogSliceCenter(int slice)
{
    return SURFEL_CELL_SIZE * (exp2((float(slice) + 0.5) / 6.0) - 1.0);
}

int fogHistoryOffset(ivec2 column, int slice)
{
    return (slice * SURFEL_GI_FOG_GRID.y + column.y) * SURFEL_GI_FOG_GRID.x + column.x;
}

int fogColumnOffset(ivec2 column)
{
    return (column.y * SURFEL_GI_FOG_GRID.x + column.x) * SURFEL_GI_FOG_SLICES;
}
#endif

#ifndef SURFEL_SET
// Samples pre-integrated Beer-Lambert in-scattered radiance from the froxel
// fog volume up to distance_to_eye, scaled cleanly for track fog opacity caps
// and distances beyond the froxel far plane.
vec3 sampleFogInscattering(float distance_to_eye, float opacity)
{
#ifdef SURFEL_GI_FORWARD
    if (u_surfel_gi && distance_to_eye > 0.0 && opacity > 0.0)
    {
        uint views = min(min(volume_info.x, volume_info.w), 4u);
        for (uint view = 0u; view < views; ++view)
        {
            if (fog_viewports[view] != u_camera.m_viewport)
                continue;
            uint fog_base = surfelGIFogOffset(view);
            float far_end = fogSliceDistance(SURFEL_GI_FOG_SLICES);
            float d_clamped = min(distance_to_eye, far_end);
            int slice = min(int(6.0 * log2(1.0 + d_clamped / SURFEL_CELL_SIZE)), SURFEL_GI_FOG_SLICES - 1);
            float begin = fogSliceDistance(slice);
            float end = fogSliceDistance(slice + 1);
            float lower = fogProgress(begin);
            float alpha = clamp((fogProgress(d_clamped) - lower) /
                max(fogProgress(end) - lower, 1e-30), 0.0, 1.0);
            vec2 uv = (gl_FragCoord.xy - u_camera.m_viewport.xy) / u_camera.m_viewport.zw;
            vec2 grid = clamp(uv * vec2(SURFEL_GI_FOG_GRID) - 0.5, vec2(0.0), vec2(SURFEL_GI_FOG_GRID - 1));
            vec3 inscatter = vec3(0.0);
            for (int tap = 0; tap < 4; ++tap)
            {
                ivec2 corner = ivec2(tap & 1, tap >> 1);
                int offset = fogColumnOffset(min(ivec2(grid) + corner, SURFEL_GI_FOG_GRID - 1));
                vec3 before = slice == 0 ? vec3(0.0) :
                    unpackSurfelGIRGB(fog_data[fog_base + uint(offset + slice - 1)]);
                vec3 after = unpackSurfelGIRGB(fog_data[fog_base + uint(offset + slice)]);
                vec2 weights = mix(1.0 - fract(grid), fract(grid), vec2(corner));
                inscatter += weights.x * weights.y * mix(before, after, alpha);
            }
            if (distance_to_eye > far_end)
                inscatter *= opacity / max(fogPathOpacity(d_clamped), 1e-30);
            return inscatter;
        }
    }
#endif
    return u_global_light.m_ambient_color * (fogAmbientIntensity() * opacity);
}

vec3 handleFog(vec3 hdr, vec3 view_position)
{
    if (!hasFog())
        return hdr;
    float distance_to_eye = length(view_position);
    float opacity = fogPathOpacity(distance_to_eye);
    vec3 incident = sampleFogInscattering(distance_to_eye, opacity);
    return hdr * (1.0 - opacity) + u_global_light.m_fog_albedo * incident +
        u_global_light.m_fog_emission * opacity;
}

vec3 applyTransparentFog(vec3 color, vec3 world_position)
{
    if (!hasFog())
        return color;
    vec3 view_position = world_position - u_camera.m_inverse_view_matrix[3].xyz;
    if (length(view_position) <= u_global_light.m_fog_start)
        return color;
    return convertColor(handleFog(inverseConvertColor(color), view_position));
}
#endif
