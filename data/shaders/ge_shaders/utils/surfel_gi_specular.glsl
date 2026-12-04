vec4 getSurfelSpecularGI(vec4 irradiance, float ao, float NdotV, float perceptual_roughness)
{
    float coverage = clamp(irradiance.a, 0.0, 1.0);
    float visibility = ao < 1.0 ? specularVisibility(ao, NdotV, perceptual_roughness) : 1.0;
    return vec4(irradiance.rgb * (coverage * visibility), coverage);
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
