// Composes the views of the eyes (the places of the render target, in
// texture coordinates) to the swapchain image.
layout(location = 0) in vec2 f_uv;

layout(binding = 0) uniform sampler2D f_tex;

layout(push_constant) uniform FragmentConstants
{
    // (left, top, right, bottom) of the views in the render target
    layout(offset = 16) vec4 rect_left;
    layout(offset = 32) vec4 rect_right;
    // 0: the left rectangle only (side by side, every eye is drawn alone)
    // 1: red-cyan anaglyph
    // 2: green-magenta anaglyph
    layout(offset = 48) int mode;
} u_fragment;

layout(location = 0) out vec4 o_color;

vec3 sampleView(vec4 rect)
{
    // The views are next to each other in the render target, so the filter
    // must not take pixels of the other one at the border
    vec2 half_texel = 0.5 / vec2(textureSize(f_tex, 0));
    vec2 uv = mix(rect.xy, rect.zw, f_uv);
    uv = clamp(uv, rect.xy + half_texel, rect.zw - half_texel);
    return texture(f_tex, uv).rgb;
}

void main()
{
    vec3 left = sampleView(u_fragment.rect_left);
    vec3 color = left;
    if (u_fragment.mode == 1)
    {
        vec3 right = sampleView(u_fragment.rect_right);
        color = vec3(left.r, right.g, right.b);
    }
    else if (u_fragment.mode == 2)
    {
        vec3 right = sampleView(u_fragment.rect_right);
        color = vec3(right.r, left.g, right.b);
    }
    o_color = vec4(color, 1.0);
}
