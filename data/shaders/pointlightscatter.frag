uniform sampler2D dtex;
uniform float density;
uniform vec3 fogcol;

flat in vec3 center;
flat in float energy;
flat in vec3 col;
flat in float radius;
flat in vec4 direction_scale_offset;

out vec4 Fog;

#stk_include "utils/getPosFromUVDepth.frag"
#stk_include "utils/fog_scatter.glsl"

void main()
{
    vec4 pseudocenter = u_view_matrix * vec4(center.xyz, 1.0);
    pseudocenter /= pseudocenter.w;
    vec3 light_pos = pseudocenter.xyz;
    vec3 light_col = col.xyz;

    // Compute pixel position
    vec2 texc = 2. * gl_FragCoord.xy / u_screen;
    float z = texture(dtex, texc).x;
    vec4 pixelpos = getPosFromUVDepth(vec3(texc, z), u_inverse_projection_matrix);
    vec3 ray_dir = normalize(pixelpos.xyz);
    FogLightSegment segment;
    const int steps = 16;
    if (!intersectFogLight(light_pos, ray_dir, radius, length(pixelpos.xyz), steps, segment))
    {
        Fog = vec4(0.0);
        return;
    }

    // Spotlight direction calculation
    float sscale = direction_scale_offset.z;
    vec3 sdir = vec3(0.0);
    if (sscale != 0.)
    {
        sdir = vec3(direction_scale_offset.xy, 0.);
        sdir.z = sqrt(max(1. - dot(sdir, sdir), 0.)) * sign(sscale);
        sdir = (u_view_matrix * vec4(sdir, 0.0)).xyz;
    }

    float sum = 0.0;
    for (int step = 0; step < steps; ++step)
    {
        float travel, light_distance;
        sum += sampleFogLight(segment, float(step) + 0.5, ray_dir, light_pos,
            radius, sdir, direction_scale_offset.zw, density, travel, light_distance);
    }
    Fog = vec4(fogcol * light_col * (20.0 * energy * density * segment.angle_step / segment.height * sum), 0.0);
}
