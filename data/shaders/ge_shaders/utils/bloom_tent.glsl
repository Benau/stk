vec3 sampleInside(sampler2D tex, ivec4 rect, vec2 pos)
{
    vec2 lower = vec2(rect.xy) + 0.5;
    vec2 upper = vec2(rect.zw) - 0.5;
    vec2 uv = clamp(pos, lower, upper) / vec2(textureSize(tex, 0));
    return textureLod(tex, uv, 0.0).rgb;
}

vec3 bloomTent(sampler2D tex, ivec4 rect, vec2 center)
{
    vec3 result = vec3(0.0);
    for (int row = -1; row <= 1; ++row)
    {
        for (int col = -1; col <= 1; ++col)
        {
            float weight = float((2 - abs(row)) * (2 - abs(col)));
            result += weight * sampleInside(tex, rect, center + vec2(col, row));
        }
    }
    return result * (1.0 / 16.0);
}
