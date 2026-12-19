void getRTCutoutMaterial(RTGeometry geometry, int base, vec2 uv, float lod,
                         vec3 vertex_color, out vec3 albedo, out vec3 pbr)
{
    albedo = sampleHitTexture(base, 0, uv, lod).rgb;
    if (geometry.m_hue > 0.0)
    {
        vec3 hsv = rgbToHsv(albedo);
        albedo = hsvToRgb(vec3(geometry.m_hue, hsv.yz));
    }
    if (geometry.m_shading_type != RT_SHADING_GRASS)
        albedo *= vertex_color;
    pbr = geometry.m_shading_type == RT_SHADING_UNLIT ? vec3(0.0, 0.0, 0.4) :
        sampleHitTexture(base, 2, uv, lod).xyz;
}
