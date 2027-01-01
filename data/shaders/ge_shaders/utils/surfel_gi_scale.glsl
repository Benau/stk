// The size of the surfels and of the cells of the hash grid at a distance from
// the cameras (GEVulkanSurfelGI), no push constants so that the passes which
// don't have the ones of the surfels (ssao.comp) can use them too. Included
// by utils/surfel_gi.glsl

// The cells of the first level are SURFEL_CELL_SIZE wide, up to
// SURFEL_LEVEL_DISTANCE from the cameras, every next level doubles both
const float SURFEL_CELL_SIZE = 2.0;
const float SURFEL_LEVEL_DISTANCE = 16.0;
const uint SURFEL_LEVELS = 8u;

uint getSurfelLevel(float camera_distance)
{
    float level = floor(log2(max(camera_distance, SURFEL_LEVEL_DISTANCE) /
        SURFEL_LEVEL_DISTANCE));
    return uint(min(level, float(SURFEL_LEVELS - 1u)));
}

float getSurfelCellSize(uint level)
{
    return SURFEL_CELL_SIZE * exp2(float(level));
}

// At most half a cell of its level, so the 2x2x2 cells nearest to a position
// (getSurfelNearestCells) have the centers of the surfels which touch it
float getSurfelRadius(float camera_distance)
{
    float radius = max(camera_distance, SURFEL_LEVEL_DISTANCE) *
        (SURFEL_CELL_SIZE / (4.0 * SURFEL_LEVEL_DISTANCE));
    return min(radius,
        getSurfelCellSize(getSurfelLevel(camera_distance)) * 0.5);
}
