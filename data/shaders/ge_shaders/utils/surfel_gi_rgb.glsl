uint packSurfelGIRGB(vec3 light)
{
    light = clamp(light, 0.0, 65408.0);
    float peak = max(light.x, max(light.y, light.z));
    uint exponent = max(floatBitsToUint(peak) >> 23u, 111u) - 111u;
    float scale = uintBitsToFloat((151u - exponent) << 23u);
    if (round(peak * scale) >= 512.0)
    {
        ++exponent;
        scale *= 0.5;
    }
    uvec3 mantissa = uvec3(round(light * scale));
    return mantissa.r | (mantissa.g << 9u) | (mantissa.b << 18u) | (exponent << 27u);
}

vec3 unpackSurfelGIRGB(uint bits)
{
    float scale = uintBitsToFloat(((bits >> 27u) + 103u) << 23u);
    return vec3(uvec3(bits, bits >> 9u, bits >> 18u) & 511u) * scale;
}
