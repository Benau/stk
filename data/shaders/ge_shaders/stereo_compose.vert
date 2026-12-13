// A quad (triangle strip) of the viewport, the viewport is the place of the
// image in the window. The rotation is the pre-rotation of the swapchain
// (identity if the surface is not rotated), like the 2D renderer applies it
// to its vertices.
layout(push_constant) uniform VertexConstants
{
    // The 2x2 matrix, column by column (x column, y column)
    vec4 rotation;
} u_vertex;

layout(location = 0) out vec2 f_uv;

void main()
{
    f_uv = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    vec2 p = f_uv * 2.0 - 1.0;
    gl_Position = vec4(
        p.x * u_vertex.rotation.x + p.y * u_vertex.rotation.z,
        p.x * u_vertex.rotation.y + p.y * u_vertex.rotation.w,
        0.0, 1.0);
}
