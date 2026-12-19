void readSkinInfluences(uint first_word, uint vertex, out ivec4 joints, out vec4 weights)
{
    uint start = first_word + vertex * 4u;
    uint low = u_mesh_cache[start];
    uint high = u_mesh_cache[start + 1u];
    joints = ivec4(bitfieldExtract(int(low), 0, 16), int(low) >> 16,
        bitfieldExtract(int(high), 0, 16), int(high) >> 16);
    weights = vec4(unpackHalf2x16(u_mesh_cache[start + 2u]),
        unpackHalf2x16(u_mesh_cache[start + 3u]));
}
