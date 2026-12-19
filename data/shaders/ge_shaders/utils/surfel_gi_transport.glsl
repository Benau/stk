#define SURFEL_SET 2
layout(set = 4, binding = 2) uniform samplerCube u_skybox;
#include "surfel_gi_shadow.glsl"
#include "../../utils/rgb_conversion.frag"
#include "rt_cutout_material.glsl"
#include "surfel_gi.glsl"
#include "surfel_gi_volume.glsl"
#include "surfel_gi_cache.glsl"
#include "../../utils/decodeNormal.frag"
#include "surfel_gi_anchor.glsl"
#include "surfel_gi_ray_work.glsl"

layout(set = RT_SCENE_SET, binding = 4, std430) readonly buffer SurfelGIMaterials
{
    uvec2 u_surfel_gi_materials[];
};

vec3 surfelGIPointIrradiance(int index, vec3 delta, out vec3 direction, out float distance_to_light)
{
    vec4 source = u_global_light.m_lights[index].m_position_radius;
    vec4 color = u_global_light.m_lights[index].m_color_inverse_square_range;
    float squared = dot(delta, delta);
    float radius = max(source.w, 1e-4);
    direction = vec3(0.0);
    distance_to_light = 0.0;
    float inv_range_sq = color.w > 0.0 ? color.w : 1.0 / (radius * radius);
    float factor = squared * inv_range_sq;
    if (factor >= 1.0 || squared >= radius * radius)
        return vec3(0.0);
    distance_to_light = sqrt(squared);
    direction = delta / max(distance_to_light, 1e-6);
    vec4 spot = u_global_light.m_lights[index].m_direction_scale_offset;
    float cone = 1.0;
    if (spot.z != 0.0)
    {
        vec3 axis = vec3(spot.xy, sign(spot.z) * sqrt(max(1.0 - dot(spot.xy, spot.xy), 0.0)));
        cone = clamp(spot.w - abs(spot.z) * dot(axis, direction), 0.0, 1.0);
    }
    float smooth_factor = clamp(1.0 - factor * factor, 0.0, 1.0);
    float attenuation = smooth_factor * smooth_factor / max(squared, 0.0001);
    return color.rgb * (cone * cone * attenuation);
}

vec3 surfelGILocalLight(int index, vec3 position, vec3 normal, out vec3 direction)
{
    direction = vec3(0.0);
    float gi_weight = u_global_light.m_lights[index].m_gi_params.x;
    if (gi_weight <= 0.001)
        return vec3(0.0);
    float distance_to_light;
    vec3 light = surfelGIPointIrradiance(index, u_global_light.m_lights[index].m_position_radius.xyz - position,
        direction, distance_to_light);
    return light * (gi_weight * max(dot(normal, direction), 0.0));
}

// The direct light of the sun and of the local lights at a hit, with one
// shadow ray (the reservoir sampling of Frostbite GIBS): every light is a
// candidate whose weight is its light without its shadow, one of them is
// picked with the chance of its share of the weights, and its shadowed light
// over that chance is the light of all of them. Its shadow map is sampled
// when it has one, so most of the hits don't trace anything
vec3 surfelGIDirect(vec3 position, vec3 normal, vec3 offset, bool two_sided, uint source_owner, uint ray_seed)
{
    vec3 sun = u_global_light.m_sun_direction;
    sun *= inversesqrt(max(dot(sun, sun), 1e-12));
    const vec3 luminance = vec3(0.2126, 0.7152, 0.0722);
    uint seed = ray_seed ^ 0x9e3779b9u;
    vec3 picked_light = vec3(0.0);
    vec3 picked_direction = sun;
    float picked_weight = 0.0;
    float total_weight = 0.0;
    int picked = -1;
    for (int index = -1; index < u_global_light.m_light_count; ++index)
    {
        vec3 direction = sun;
        vec3 light;
        if (index < 0)
            light = u_global_light.m_sun_color * max(dot(sun, normal), 0.0);
        else
            light = surfelGILocalLight(index, position, normal, direction);
        float weight = dot(light, luminance);
        if (weight <= 0.0)
            continue;
        total_weight += weight;
        // Always the first candidate, then each one replaces the picked one
        // with the chance of its weight in the sum until now
        if (getSurfelRandom(seed) * total_weight < weight)
        {
            picked = index;
            picked_light = light;
            picked_weight = weight;
            picked_direction = direction;
        }
    }
    if (picked_weight <= 0.0)
        return vec3(0.0);
    vec3 origin = position + offset;
    if (two_sided && dot(offset, picked_direction) < 0.0)
        origin = position - offset;
    float visibility = surfelGIShadowVisibility(picked, position, origin, sun,
        pc.m_has_skybox != 0u, source_owner, ray_seed);
    return picked_light * (visibility * total_weight / picked_weight * (1.0 / 3.14159265));
}

vec3 surfelGISky(vec3 direction)
{
    return getAmbientColor(u_global_light.m_ambient_color) + (pc.m_has_skybox != 0u ?
        textureLod(u_skybox, direction, 0.0).rgb : getAmbientIrradiance());
}

vec4 bounceDonor(uint id, vec3 delta, float radius, float dist2, vec3 normal, uint owner)
{
    if (radius <= 0.0 || dist2 >= radius * radius || lighting[id].anchor.w != owner)
        return vec4(0.0);
    vec3 donor_normal = u_surfels_vec4[id * 3u + 1u].xyz;
    float separation = max(abs(dot(delta, normal)), abs(dot(delta, donor_normal)));
    float facing = dot(normal, donor_normal);
    if (separation >= 0.12 * radius || facing <= 0.8)
        return vec4(0.0);
    float wall_weight = surfelWallsWeight(id, delta);
    if (wall_weight <= 0.0)
        return vec4(0.0);
    float support = 1.0 - dist2 / (radius * radius);
    vec4 donor = u_surfels_vec4[id * 3u + 2u];
    float weight = support * support * smoothstep(0.8, 1.0, facing) *
        (1.0 - smoothstep(0.0, 0.12 * radius, separation)) * wall_weight *
        min(donor.w / SURFEL_CONFIDENT_SAMPLES, 1.0);
    return vec4(donor.rgb, 1.0) * weight;
}

void gatherBounceCell(SurfelCell bucket, ivec3 coords, vec3 position, vec3 normal,
                      float cell_size, float reach, uint owner, inout vec4 sum)
{
    uint rejected = excludedSurfelBands(position, coords, cell_size, reach);
    uint octants = surfelLookupOctants(bucket, coords, position, cell_size, reach);
    do
    {
    SurfelCell cell = nextSurfelSpan(bucket, octants);
    uint link = ~0u;
    for (uint first = 0u; first < cell.count; first += 4u)
    {
        uvec4 ids = cellSurfelBlock(cell, first, link);
        for (uint entry = 0u; entry < min(cell.count - first, 4u); ++entry)
        {
            if ((ids[entry] & rejected) != 0u)
                continue;
            uint id = ids[entry] & SURFEL_ID_MASK;
            vec4 sphere = u_surfels_vec4[id * 3u];
            vec3 delta = position - sphere.xyz;
            float dist2 = dot(delta, delta);
            if (dist2 < sphere.w * sphere.w && surfelGICellAt(sphere.xyz, cell_size) == coords)
                sum += bounceDonor(id, delta, sphere.w, dist2, normal, owner);
        }
        if (sum.w >= 1.25)
            return;
    }
    } while (octants != 0u);
}

vec3 surfelGIHitBounce(vec3 position, vec3 normal, uint owner)
{
    float camera_distance = getSurfelCameraDistance(position);
    uint level = getSurfelLevel(camera_distance);
    float cell_size = getSurfelCellSize(level);
    float reach = getSurfelMaxRadius(camera_distance);
    ivec3 first = getSurfelNearestCells(position, cell_size);
    ivec3 nearest = clamp(surfelGICellAt(position, cell_size) - first, ivec3(0), ivec3(1));
    int home = nearest.x | (nearest.y << 1) | (nearest.z << 2);
    vec4 sum = vec4(0.0);
    for (int corner = 0; corner < 8; ++corner)
    {
        int index = corner ^ home;
        ivec3 coords = first + ivec3(index & 1, (index >> 1) & 1, index >> 2);
        if (getSurfelCellDistance2(position, coords, cell_size) >= reach * reach)
            continue;
        SurfelCell bucket = u_cells[getSurfelCell(coords, level)];
        if (bucket.count > 0u)
            gatherBounceCell(bucket, coords, position, normal, cell_size, reach, owner, sum);
        if (sum.w >= 1.25)
            break;
    }
    vec3 estimate = sum.rgb / max(sum.w, 1e-6);
    if (sum.w >= 0.5)
        return estimate;
    vec4 bounce = lookupVolume(position, normal, true);
    return mix(bounce.rgb * bounce.a, estimate, smoothstep(0.0, 0.5, sum.w));
}

const float SURFEL_TRACE_EPSILON = 1e-6;

vec4 surfelGISegment(vec3 origin, vec3 direction, float t_min, float limit,
                     float min_dynamic_extent, bool skip_grass, uint source_owner,
                     uint ray_seed, out float direct_luminance)
{
    rayQueryEXT query;
    rayQueryInitializeEXT(query, u_tlas, gl_RayFlagsNoneEXT, RT_MASK_STATIC | RT_MASK_DYNAMIC,
        origin, t_min, direction, limit);
    while (rayQueryProceedEXT(query))
    {
        if (rayQueryGetIntersectionTypeEXT(query, false) !=
            gl_RayQueryCandidateIntersectionTriangleEXT)
            continue;
        uint slot = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false)) +
            uint(rayQueryGetIntersectionGeometryIndexEXT(query, false));
        RTGeometry candidate = u_rt_geometries[slot];
        if ((candidate.m_flags & RT_GEOMETRY_GROUND_GRASS) != 0u)
            continue;
        if ((candidate.m_flags & RT_GEOMETRY_STATIC) == 0u)
        {
            if (candidate.m_shading_type == RT_SHADING_GRASS)
            {
                if (skip_grass && (min_dynamic_extent > 16.0 ||
                    rayQueryGetIntersectionTEXT(query, false) > 16.0))
                    continue;
            }
            else
            {
                if (min_dynamic_extent > 0.0)
                {
                    vec3 extent = candidate.m_bounds_max - candidate.m_bounds_min;
                    float longest = max(extent.x, max(extent.y, extent.z));
                    if (longest <= min_dynamic_extent)
                        continue;
                }
                if (candidate.m_owner != source_owner && candidate.m_gi_influence < 0.999)
                {
                    uint cand_seed = ray_seed ^ (slot * 2654435761u);
                    if (candidate.m_gi_influence <= 0.02 ||
                        getSurfelRandom(cand_seed) >= candidate.m_gi_influence)
                        continue;
                }
            }
        }
        if (passesAlphaTest(slot,
            uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, false)),
            rayQueryGetIntersectionBarycentricsEXT(query, false),
            rayQueryGetIntersectionTEXT(query, false)))
            rayQueryConfirmIntersectionEXT(query);
    }
    const vec3 luminance = vec3(0.2126, 0.7152, 0.0722);
    direct_luminance = 0.0;
    if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT)
        return vec4(0.0);
    float hit = rayQueryGetIntersectionTEXT(query, true);
    uint material = rayQueryGetIntersectionInstanceCustomIndexEXT(query, true) +
        rayQueryGetIntersectionGeometryIndexEXT(query, true);
    RTGeometry geometry = u_rt_geometries[material];
    bool two_sided = hasRTAlphaTest(geometry.m_shading_type);
    if (!rayQueryGetIntersectionFrontFaceEXT(query, true) && !two_sided)
        return vec4(0.0, 0.0, 0.0, -hit);
    uvec2 cached = u_surfel_gi_materials[material];
    vec3 outgoing = unpackSurfelGIRGB(cached.y);
    if (!two_sided && cached.x == 0u)
    {
        direct_luminance = dot(clamp(outgoing, 0.0, 64.0), luminance);
        return vec4(clamp(outgoing, 0.0, 64.0), hit);
    }
    uvec3 vertices = surfelTriangle(geometry, rayQueryGetIntersectionPrimitiveIndexEXT(query, true));
    mat3 transform = mat3(rayQueryGetIntersectionWorldToObjectEXT(query, true));
    vec3 first_position = getRTVertexPosition(geometry, vertices.x);
    vec3 normal = cross(getRTVertexPosition(geometry, vertices.y) - first_position,
                        getRTVertexPosition(geometry, vertices.z) - first_position) * transform;
    normal = dot(normal, normal) > 1e-16 ? normalize(normal) : -direction;
    if (dot(normal, direction) > 0.0)
        normal = -normal;
    vec3 position = origin + hit * direction;
    vec3 offset = normal * max(0.0002, dot(abs(position), abs(normal)) * 2.38419e-7);
    vec3 diffuse = unpackSurfelGIRGB(cached.x);
    if (two_sided)
    {
        vec2 hit_bary = rayQueryGetIntersectionBarycentricsEXT(query, true);
        vec3 bary = vec3(1.0 - hit_bary.x - hit_bary.y, hit_bary);
        vec3 shading = surfelVertexNormal(geometry, vertices, hit_bary, transform);
        if (dot(shading, shading) > 1e-12)
            normal = normalize(shading);
        vec2 uv = getRTAlphaSample(geometry, vertices, bary).xy + vec2(geometry.m_uv_shift_x, geometry.m_uv_shift_y);
        vec3 tint = vec3(1.0);
        if (geometry.m_shading_type != RT_SHADING_GRASS)
            tint = getVertexColor(geometry.m_vertex_color).rgb * (bary.x * getRTVertexColor(geometry, vertices.x).rgb +
                bary.y * getRTVertexColor(geometry, vertices.y).rgb + bary.z * getRTVertexColor(geometry, vertices.z).rgb);
        vec3 albedo, pbr;
        getRTCutoutMaterial(geometry, int(geometry.m_material_id) * TOTAL_MESH_TEXTURE_LAYER, uv,
            clamp(log2(1.0 + 0.5 * hit), 0.0, 1.0), tint, albedo, pbr);
        diffuse = albedo * (1.0 - pbr.y);
        outgoing = 4.0 * albedo * pbr.z;
    }
    outgoing += diffuse * surfelGIDirect(position, normal, offset, two_sided, geometry.m_owner, ray_seed);
    direct_luminance = dot(clamp(outgoing, 0.0, 64.0), luminance);
    outgoing += diffuse * surfelGIHitBounce(position, normal, geometry.m_owner);
    return vec4(clamp(outgoing, 0.0, 64.0), hit);
}

vec3 cosineDirection(vec3 axis, float radius_squared, float angle)
{
    vec3 side = normalize(cross(axis, abs(axis.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
    return sqrt(radius_squared) * (side * cos(angle) + cross(axis, side) * sin(angle)) +
        axis * sqrt(1.0 - radius_squared);
}

// The ray of a surfel is short (4 cells of the coarsest level of the probes,
// Frostbite GIBS 2024): a miss samples the probes at its end along its
// direction instead of the scene up to the horizon, which has fewer
// intersections and less variance. Only where the probes don't cover its end
// the ray goes on to the horizon, and then to the sky
vec4 gameOfGoRule(vec3 origin, vec3 direction, uint source_owner, uint ray_seed, out float direct_luminance)
{
    uint camera = closestGICamera(origin);
    uint levels = clipLevels(camera);
    uint top_level = levels > 0u ? levels - 1u : 0u;
    float cell_size = clipSpacing(camera, top_level);
    float limit = 4.0 * cell_size;
    float t_min = SURFEL_TRACE_EPSILON;
    float t_max = limit;
    for (int pass = 0; pass < 2; ++pass)
    {
        vec4 result = surfelGISegment(origin, direction, t_min, t_max,
            2.0 * SURFEL_CELL_SIZE, false, source_owner, ray_seed ^ uint(pass * 1597334677), direct_luminance);
        if (result.w != 0.0)
            return result;
        if (pass == 0)
        {
            float sky_visibility;
            vec4 probe = lookupVolume(origin + direction * (3.0 * cell_size), direction, false,
                direction, sky_visibility, false, top_level);
            if (probe.a >= 0.35)
            {
                direct_luminance = dot(probe.rgb, vec3(0.2126, 0.7152, 0.0722));
                return vec4(probe.rgb, 0.0);
            }
            if (limit >= 1000.0)
                break;
            t_min = max(SURFEL_TRACE_EPSILON, limit - 0.01);
            t_max = 1000.0;
        }
    }
    vec3 sky = surfelGISky(direction);
    direct_luminance = dot(sky, vec3(0.2126, 0.7152, 0.0722));
    return vec4(sky, 0.0);
}
