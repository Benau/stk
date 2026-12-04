mat4 getSkinningMatrix(ivec4 joints, vec4 weights, int offset)
{
    ivec4 indices = max(joints + offset, ivec4(0));
    return weights.x * u_skinning_matrices.m_mat[indices.x] +
        weights.y * u_skinning_matrices.m_mat[indices.y] +
        weights.z * u_skinning_matrices.m_mat[indices.z] +
        weights.w * u_skinning_matrices.m_mat[indices.w];
}

vec3 getSkinnedVertexPosition(mat4 pose, vec3 position)
{
    return (pose * vec4(position, 1.0)).xyz;
}
