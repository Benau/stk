#include "surfel_gi_grid.glsl"

const ivec3 SURFEL_GI_CLIP_SIZE = ivec3(16, 8, 16);
const uint SURFEL_GI_LAYER = 2048u;
const uint SURFEL_GI_BATCH = 256u;
const uint SURFEL_GI_RAYS = 16u;
const uint SURFEL_GI_PRIMARY_BUDGET = 100000u;
const int SURFEL_GI_BANDS = 8;
const uint SURFEL_GI_LIGHT_INTERIOR = 4u;
const uint SURFEL_GI_DEPTH_INTERIOR = 12u;
const uint SURFEL_GI_LIGHT_WIDTH = SURFEL_GI_LIGHT_INTERIOR + 2u;
const uint SURFEL_GI_DEPTH_WIDTH = SURFEL_GI_DEPTH_INTERIOR + 2u;

struct IrradianceProbe
{
    ivec3 cell;
    uint frame;
    vec4 statistics;
    vec3 offset;
    uint depth_bounds;
    vec4 sky_visibility;
};

struct ProbeRow
{
    IrradianceProbe states[SURFEL_GI_CLIP_SIZE.x];
    uint mean_radiance[SURFEL_GI_CLIP_SIZE.x];
    uint wall_plane[SURFEL_GI_CLIP_SIZE.x];
    uint light[SURFEL_GI_LIGHT_WIDTH * SURFEL_GI_LIGHT_WIDTH][SURFEL_GI_CLIP_SIZE.x];
    uint depth[SURFEL_GI_CLIP_SIZE.x][SURFEL_GI_DEPTH_WIDTH * SURFEL_GI_DEPTH_WIDTH];
};

const ivec2 SURFEL_GI_FOG_GRID = ivec2(32, 16);
const int SURFEL_GI_FOG_SLICES = 32;

struct ProbeLayer
{
    vec4 fog_viewport;
    uvec2 fog[SURFEL_GI_FOG_GRID.x * SURFEL_GI_FOG_GRID.y * SURFEL_GI_FOG_SLICES];
    ProbeRow rows[SURFEL_GI_LAYER / 16u];
};

#ifdef SURFEL_GI_FORWARD
layout(std430, set = 1, binding = 5) readonly buffer ProbeField
#else
layout(std430, set = SURFEL_SET, binding = 10) buffer ProbeField
#endif
{
    vec4 volume_cameras[4];
    uvec4 volume_info;
    ProbeLayer probe_layers[];
};

#define SURFEL_GI_ROW(slot) probe_layers[(slot) / SURFEL_GI_LAYER].rows[((slot) % SURFEL_GI_LAYER) / 16u]
#define SURFEL_GI_PROBE(slot) SURFEL_GI_ROW(slot).states[(slot) % 16u]
#define SURFEL_GI_PROBE_LIGHT(slot, texel) SURFEL_GI_ROW(slot).light[texel][(slot) % 16u]
#define SURFEL_GI_PROBE_DEPTH(slot, texel) SURFEL_GI_ROW(slot).depth[(slot) % 16u][texel]

uint surfelGIProbeCount()
{
    return uint(probe_layers.length()) * SURFEL_GI_LAYER;
}

uint clipLevels(uint camera)
{
    return min(uint(volume_cameras[camera].w), volume_info.y);
}

float clipSpacing(uint camera, uint level)
{
    if (level + 1u == volume_info.y)
        level = max(level, uint(volume_cameras[camera].w) - 1u);
    return SURFEL_CELL_SIZE * exp2(2.0 * float(level));
}

ivec3 clipOrigin(uint camera, uint level)
{
    return surfelGICellAt(volume_cameras[camera].xyz, clipSpacing(camera, level)) - SURFEL_GI_CLIP_SIZE / 2;
}

float intersectingClipSpacing(vec3 box_min, vec3 box_max)
{
    float best = 0.0;
    for (uint camera = 0u; camera < volume_info.x; ++camera)
    {
        for (uint level = 0u; level < clipLevels(camera); ++level)
        {
            float spacing = clipSpacing(camera, level);
            if (best > 0.0 && spacing >= best)
                break;
            ivec3 origin = clipOrigin(camera, level);
            vec3 clip_min = vec3(origin) * spacing;
            vec3 clip_max = vec3(origin + SURFEL_GI_CLIP_SIZE) * spacing;
            if (any(greaterThan(box_min, clip_max)) || any(lessThan(box_max, clip_min)))
                continue;
            if (spacing == SURFEL_CELL_SIZE)
                return spacing;
            best = spacing;
            break;
        }
    }
    return best;
}

float dynamicSurfelSpacing(vec3 box_min, vec3 box_max)
{
    vec3 extent = box_max - box_min;
    float longest = max(extent.x, max(extent.y, extent.z));
    if (longest <= 2.0 * SURFEL_CELL_SIZE)
        return 0.0;
    float spacing = intersectingClipSpacing(box_min, box_max);
    return longest > 2.0 * spacing ? spacing : 0.0;
}

uint probeSlot(ivec3 cell, uint level, uint camera)
{
    ivec3 ring = cell & (SURFEL_GI_CLIP_SIZE - 1);
    return (level * volume_info.x + camera) * SURFEL_GI_LAYER +
        uint((ring.z * SURFEL_GI_CLIP_SIZE.y + ring.y) * SURFEL_GI_CLIP_SIZE.x + ring.x);
}

ivec3 slotCell(uint slot)
{
    uint layer = slot / SURFEL_GI_LAYER;
    ivec3 origin = clipOrigin(layer % volume_info.x, layer / volume_info.x);
    ivec3 ring = ivec3(slot, slot >> 4u, slot >> 7u);
    return origin + ((ring - origin) & (SURFEL_GI_CLIP_SIZE - 1));
}

vec2 octSign(vec2 value)
{
    return mix(vec2(-1.0), vec2(1.0), greaterThanEqual(value, vec2(0.0)));
}

vec2 octUV(vec3 direction)
{
    vec3 oct = direction / max(dot(abs(direction), vec3(1.0)), 1e-8);
    return 0.5 + 0.5 * (oct.z < 0.0 ? (1.0 - abs(oct.yx)) * octSign(oct.xy) : oct.xy);
}

vec3 octDirection(uint index, uint width)
{
    vec2 coord = (vec2(index % width, index / width) + 0.5) * (2.0 / float(width)) - 1.0;
    vec3 direction = vec3(coord, 1.0 - dot(abs(coord), vec2(1.0)));
    direction.xy -= octSign(coord) * max(-direction.z, 0.0);
    return normalize(direction);
}

uint octInterior(uint index, uint pitch)
{
    int width = int(pitch) - 2;
    ivec2 coord = ivec2(index % pitch, index / pitch) - 1;
    if (coord.x < 0 || coord.x >= width)
        coord = ivec2(clamp(coord.x, 0, width - 1), width - 1 - coord.y);
    if (coord.y < 0 || coord.y >= width)
        coord = ivec2(width - 1 - coord.x, clamp(coord.y, 0, width - 1));
    return uint(coord.y * width + coord.x);
}

#include "surfel_gi_rgb.glsl"

vec3 probeBilinear(uint slot, vec2 coord, bool moments)
{
    uint pitch = moments ? SURFEL_GI_DEPTH_WIDTH : SURFEL_GI_LIGHT_WIDTH;
    uvec2 first = uvec2(coord);
    uint index = first.y * pitch + first.x;
    vec2 fraction = fract(coord);
    if (moments)
    {
        vec2 first_row = mix(unpackHalf2x16(SURFEL_GI_PROBE_DEPTH(slot, index)), unpackHalf2x16(SURFEL_GI_PROBE_DEPTH(slot, index + 1u)), fraction.x);
        vec2 last_row = mix(unpackHalf2x16(SURFEL_GI_PROBE_DEPTH(slot, index + pitch)), unpackHalf2x16(SURFEL_GI_PROBE_DEPTH(slot, index + pitch + 1u)), fraction.x);
        return vec3(mix(first_row, last_row, fraction.y), 0.0);
    }
    vec3 first_row = mix(unpackSurfelGIRGB(SURFEL_GI_PROBE_LIGHT(slot, index)), unpackSurfelGIRGB(SURFEL_GI_PROBE_LIGHT(slot, index + 1u)), fraction.x);
    vec3 last_row = mix(unpackSurfelGIRGB(SURFEL_GI_PROBE_LIGHT(slot, index + pitch)), unpackSurfelGIRGB(SURFEL_GI_PROBE_LIGHT(slot, index + pitch + 1u)), fraction.x);
    return mix(first_row, last_row, fraction.y);
}

uint closestGICamera(vec3 position)
{
    if (volume_info.x == 1u)
        return 0u;
    uint best = 0u;
    float best_distance = 1e30;
    for (uint camera = 0u; camera < volume_info.x; ++camera)
    {
        vec3 delta = volume_cameras[camera].xyz - position;
        float distance_squared = dot(delta, delta);
        if (distance_squared < best_distance)
        {
            best = camera;
            best_distance = distance_squared;
        }
    }
    return best;
}

vec4 lookupVolume(vec3 position, vec3 direction, bool surface, vec3 light_direction, out float sky_visibility, bool tetrahedral)
{
    sky_visibility = 1.0;
    if (volume_info.x == 0u || surfelGIProbeCount() == 0)
        return vec4(0.0);
#ifdef SURFEL_GI_FOG_LOOKUP
    uint camera = fog_view.index;
#else
    uint camera = closestGICamera(position);
#endif
    vec2 light_coord = octUV(light_direction) * float(SURFEL_GI_LIGHT_INTERIOR) + 0.5;
    vec3 sum = vec3(0.0);
    float total = 0.0;
    uint levels = clipLevels(camera);
    uint scheduled_levels = min(levels, volume_info.z);
    for (uint level = 0u; level < scheduled_levels; ++level)
    {
        float spacing = clipSpacing(camera, level);
        vec3 receiver = surfelGICenterGrid(position, spacing);
        vec3 grid = receiver + (surface ? 0.06 : 0.0) * direction;
        ivec3 origin = clipOrigin(camera, level);
        vec3 local = grid - vec3(origin);
        vec3 border = min(local, vec3(SURFEL_GI_CLIP_SIZE - 1) - local);
        float edge = min(border.x, min(border.y, border.z));
        if (edge <= 0.0)
            continue;
        vec3 fraction = fract(grid);
        int largest = fraction.x >= fraction.y ? 0 : 1;
        int smallest = fraction.x < fraction.y ? 0 : 1;
        if (fraction.z > fraction[largest]) largest = 2;
        if (fraction.z <= fraction[smallest]) smallest = 2;
        int middle = 3 - largest - smallest;
        ivec4 corners = ivec4(0, 1 << largest, 7 ^ (1 << smallest), 7);
        vec4 tetra_weights = vec4(1.0 - fraction[largest], fraction[largest] - fraction[middle],
            fraction[middle] - fraction[smallest], fraction[smallest]);
        vec3 light = vec3(0.0);
        float weights = 0.0;
        float coverage = 0.0;
        float blocked = 0.0;
        for (int tap = 0; tap < (tetrahedral ? 4 : 8); ++tap)
        {
            int index = tetrahedral ? corners[tap] : tap;
            ivec3 corner = ivec3(index & 1, (index >> 1) & 1, index >> 2);
            ivec3 cell = ivec3(floor(grid)) + corner;
            uint slot = probeSlot(cell, level, camera);
            vec2 bounds = unpackHalf2x16(SURFEL_GI_PROBE(slot).depth_bounds);
            if (SURFEL_GI_PROBE(slot).frame == 0u || SURFEL_GI_PROBE(slot).cell != cell || bounds.x < 0.0)
                continue;
            vec3 center = vec3(cell) + SURFEL_GI_PROBE(slot).offset;
            vec3 delta = grid - center;
            uint plane = SURFEL_GI_ROW(slot).wall_plane[slot % 16u];
            float beyond_wall = dot(unpackSnorm4x8(plane).xyz, receiver - center) - float(plane >> 24u) / 127.0;
            float side = 1.0 - smoothstep(0.0, 0.025, beyond_wall);
            if (surface)
                side *= smoothstep(-0.06, 0.0, -dot(delta, direction));
            if (side == 0.0)
                continue;
            float distance_cells = length(delta);
            vec3 axis = distance_cells > 1e-5 ? delta / distance_cells : direction;
            float visibility = 1.0;
            if (distance_cells > bounds.y)
            {
                vec2 depth = probeBilinear(slot, octUV(axis) * float(SURFEL_GI_DEPTH_INTERIOR) + 0.5, true).xy;
                float variance = max(depth.y - depth.x * depth.x, 0.0004);
                float gap = max(distance_cells - depth.x, 0.0);
                visibility = variance / (variance + gap * gap);
            }
            vec3 tri = mix(1.0 - fraction, fraction, vec3(corner));
            float spatial_weight = tetrahedral ? tetra_weights[tap] : tri.x * tri.y * tri.z;
            float support = spatial_weight * visibility * visibility * visibility * side;
            float weight = support * (surface ? pow(max(0.5 - 0.5 * dot(axis, direction), 0.0), 2.0) : 1.0);
#ifdef SURFEL_GI_FOG_LOOKUP
            light += weight * unpackSurfelGIRGB(SURFEL_GI_ROW(slot).mean_radiance[slot % 16u]);
#else
            light += weight * probeBilinear(slot, light_coord, false);
#endif
            float sky = dot(SURFEL_GI_PROBE(slot).sky_visibility, vec4(light_direction, 1.0));
            blocked += weight * (1.0 - clamp(sky, 0.0, 1.0));
            weights += weight;
            coverage += support;
        }
        if (weights <= 1e-6)
            continue;
        float blend = (1.0 - total) * smoothstep(0.0, surface ? 0.175 : 0.35, coverage) *
            (level + 1u == levels ? 1.0 : smoothstep(0.0, 1.5, edge));
        sum += blend * light / weights;
        sky_visibility -= blend * blocked / weights;
        total += blend;
        if (total >= 0.999)
            break;
    }
    return vec4(sum / max(total, 1e-6), total);
}

vec4 lookupVolume(vec3 position, vec3 direction, bool surface, vec3 light_direction, out float sky_visibility)
{
    return lookupVolume(position, direction, surface, light_direction, sky_visibility, false);
}

vec4 lookupVolume(vec3 position, vec3 direction, bool surface)
{
    float sky_visibility;
    return lookupVolume(position, direction, surface, direction, sky_visibility);
}

vec4 fillSurfelGI(vec4 light, vec3 world, vec3 normal)
{
    vec4 probe = lookupVolume(world, normal, true);
    float fill = (1.0 - light.a) * probe.a;
    return vec4((light.rgb * light.a + probe.rgb * fill) / max(light.a + fill, 1e-6), light.a + fill);
}

float adaptiveBlend(float value, float base, inout vec4 history)
{
    if (history.w < 1.0)
    {
        history = vec4(value, value, 0.0, 1.0);
        return 1.0;
    }
    float delta = value - history.x;
    history.x += 0.22 * delta;
    history.z = mix(history.z, 0.78 * delta * delta, 0.22);
    float change = abs(history.x - history.y) / (0.02 + sqrt(max(history.z, 0.0)));
    history.w = min(history.w + 1.0, 128.0);
    float blend = max(max(base, 1.0 / history.w), 0.45 * smoothstep(0.3, 1.6, change));
    history.y = mix(history.y, value, blend);
    return blend;
}
