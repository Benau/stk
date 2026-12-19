// The specular light of a rough surface from the surfels (the surfaces too
// rough to trace, see surfelSpecularProbability()).
//
// The surfels have the irradiance of the pixel: the radiance around it
// filtered by the cosine lobe of its normal, E(n). Its specular light is the
// radiance filtered by the lobe of its specular BRDF, S(r, alpha), which the
// surfels don't have, and E(n) alone is only S for the roughest surface seen
// from its normal. The probes have the radiance around them by direction (8x8
// texels) and filtered by the cosine lobe of every direction (4x4), with less
// detail in space than the surfels. The estimate is the ratio estimator of
// both:
//
//     S ~ E_surfels(n) * S_probes(r, alpha) / E_probes(n)
//
// the irradiance of the surfels (which has the detail in space, the contact
// shadows and the bounces) times how much brighter or darker, and of which
// color, the probes say that the lobe of the reflection is than the cosine
// lobe of the normal. Both lobes of the probes come from the same probes with
// the same weights, so the errors of the probes which don't depend on the
// direction (a leak, a probe in the dark) cancel out. It's E_surfels(n) when
// both lobes are the same one (alpha 1) and where there are no probes.
//
// S_probes is the prefiltered radiance of the split sum of Karis 2013 (the
// lighting pass applies the other half, the BRDF, to the result like to the
// traced reflection), with what the probes store as its levels:
//   - the lobe is around the dominant direction of GGX, between the mirror
//     reflection and the normal (the off specular peak, Lagarde and de
//     Rousiers 2014, "Moving Frostbite to PBR", 4.9.3),
//   - its width is the one of the Phong lobe of the same variance,
//     n = 2 / alpha^2 - 2: the cosine lobe is n = 1 (alpha^2 = 2 / 3), and a
//     bilinear tap of the 8x8 radiance is about n = 13 (alpha^2 = 2 / 15), in
//     between it's the mix of both.

#ifdef SURFEL_GI_FORWARD
// The light of the probes around a position of a surface in the lobe of a
// direction (lobe, width is 0 for the radiance texels and 1 for the cosine
// lobe) and in the cosine lobe of the normal (cosine). Returns how much of the
// position the probes cover. It's the lookup of lookupVolume() without the
// visibility test of the probes: what it would remove is in both lobes
float surfelSpecularLobes(vec3 position, vec3 normal, vec3 direction, float width,
                          out vec3 lobe, out vec3 cosine)
{
    lobe = vec3(0.0);
    cosine = vec3(0.0);
    if (volume_info.x == 0u || surfelGIProbeCount() == 0u)
        return 0.0;
    uint camera = closestGICamera(position);
    vec2 oct = octUV(direction);
    vec2 lobe_light = oct * float(SURFEL_GI_LIGHT_INTERIOR) + 0.5;
    vec2 lobe_radiance = oct * float(SURFEL_GI_RADIANCE_INTERIOR) + 0.5;
    vec2 normal_light = octUV(normal) * float(SURFEL_GI_LIGHT_INTERIOR) + 0.5;
    float remaining = 1.0;
    uint levels = clipLevels(camera);
    for (uint level = 0u; level < levels; ++level)
    {
        float spacing = clipSpacing(camera, level);
        vec3 receiver = surfelGICenterGrid(position, spacing);
        vec3 grid = receiver + min(0.06, 0.12 / spacing) * normal;
        // Fade within the cells resident for both positions of the snapped clipmap.
        vec3 local = grid - vec3(clipOrigin(camera, level)) -
            fract(volume_cameras[camera].xyz / spacing);
        vec3 border = min(local, vec3(SURFEL_GI_CLIP_SIZE - 2) - local);
        float edge = min(border.x, min(border.y, border.z));
        if (edge <= 0.0)
            continue;
        ivec3 base_cell = ivec3(floor(grid));
        vec3 fraction = fract(grid);
        float weights = 0.0;
        vec3 level_lobe = vec3(0.0);
        vec3 level_cosine = vec3(0.0);
        for (int tap = 0; tap < 8; ++tap)
        {
            ivec3 corner = ivec3(tap & 1, (tap >> 1) & 1, tap >> 2);
            ivec3 cell = base_cell + corner;
            uint slot = probeSlot(cell, level, camera);
            if (SURFEL_GI_PROBE(slot).frame == 0u || SURFEL_GI_PROBE(slot).cell != cell ||
                unpackHalf2x16(SURFEL_GI_PROBE(slot).depth_bounds).x < 0.0)
                continue;
            vec3 center = vec3(cell) + SURFEL_GI_PROBE(slot).offset;
            vec3 delta = grid - center;
            // Not a probe behind a wall of the surface, nor behind it
            uint plane = SURFEL_GI_ROW(slot).wall_plane[slot % 16u];
            float beyond_wall = dot(unpackSnorm4x8(plane).xyz, receiver - center) - float(plane >> 24u) / 127.0;
            uint plane2 = SURFEL_GI_ROW(slot).wall_plane2[slot % 16u];
            beyond_wall = max(beyond_wall, dot(unpackSnorm4x8(plane2).xyz, receiver - center) - float(plane2 >> 24u) / 127.0);
            float side = (1.0 - smoothstep(-0.008, 0.005, beyond_wall)) *
                smoothstep(-0.06, 0.0, -dot(delta, normal));
            if (side == 0.0)
                continue;
            vec3 tri = mix(1.0 - fraction, fraction, vec3(corner));
            // New and relocated probes have very few directions sampled.
            // Fade in their weight first, then the narrower radiance lobe.
            float visits = SURFEL_GI_PROBE(slot).statistics.w;
            float support = tri.x * tri.y * tri.z * side * smoothstep(0.0, 8.0, visits);
            float distance_cells = length(delta);
            vec3 axis = distance_cells > 1e-5 ? delta / distance_cells : normal;
            float facing = 0.5 - 0.5 * dot(axis, normal);
            float weight = support * (0.01 + 0.99 * facing * facing);
            vec3 wide = probeBilinear(slot, lobe_light, false);
            float detail = (1.0 - width) * smoothstep(8.0, 64.0, visits);
            vec3 filtered = detail > 0.0 ? mix(wide, probeRadiance(slot, lobe_radiance), detail) : wide;
            level_lobe += weight * filtered;
            level_cosine += weight * probeBilinear(slot, normal_light, false);
            weights += weight;
        }
        // An isolated probe contributes only its share. Coarser probes and
        // the isotropic surfel estimate fill the remaining weight.
        float blend = remaining * smoothstep(0.0, 1.0, edge);
        lobe += blend * level_lobe;
        cosine += blend * level_cosine;
        remaining -= blend * weights;
        if (remaining < 0.001)
            break;
    }
    float confidence = 1.0 - remaining;
    lobe /= max(confidence, 1e-6);
    cosine /= max(confidence, 1e-6);
    return confidence;
}
#endif

// irradiance is the one of the surfels with its coverage, position, normal
// and view (from the surface to the eye) are in world space
vec4 getSurfelSpecularGI(vec4 irradiance, float ao, float NdotV, float perceptual_roughness,
                         vec3 position, vec3 normal, vec3 view)
{
    float coverage = clamp(irradiance.a, 0.0, 1.0);
    float visibility = ao < 1.0 ? specularVisibility(ao, NdotV, perceptual_roughness) : 1.0;
    vec3 ratio = vec3(1.0);
#ifdef SURFEL_GI_FORWARD
    float alpha = clamp(perceptual_roughness * perceptual_roughness, 0.0, 1.0);
    if (u_surfel_gi && coverage > 0.0 && alpha < 0.999)
    {
        float lobe_shift = (1.0 - alpha) * (sqrt(1.0 - alpha) + alpha);
        vec3 direction = normalize(mix(normal, reflect(-view, normal), lobe_shift));
        float width = clamp((alpha * alpha - 2.0 / 15.0) / (2.0 / 3.0 - 2.0 / 15.0), 0.0, 1.0);
        vec3 lobe, cosine;
        float confidence = surfelSpecularLobes(position, normal, direction, width, lobe, cosine);
        if (confidence > 0.0)
        {
            // The ratio of the lobes, with a floor relative to their light
            // (the ratio of two dark lobes is noise) and bounded: the probes
            // only move the light of the surfels, they don't replace it
            const vec3 luminance = vec3(0.2126, 0.7152, 0.0722);
            float noise_floor = 0.0005 + 0.05 * max(dot(cosine, luminance), dot(lobe, luminance));
            vec3 estimate = clamp((lobe + noise_floor) / (cosine + noise_floor), 0.0, 4.0);
            ratio = mix(vec3(1.0), estimate, confidence);
        }
    }
#endif
    return vec4(irradiance.rgb * ratio * (coverage * visibility), coverage);
}

vec3 resolveSpecularGISky(vec3 sky, vec3 position, vec3 normal, vec3 direction)
{
#ifdef SURFEL_GI_FORWARD
    if (u_surfel_gi)
    {
        float visibility;
        lookupVolume(position, normal, true, direction, visibility);
        return sky * clamp(visibility, 0.0, 1.0);
    }
#endif
    return sky;
}
