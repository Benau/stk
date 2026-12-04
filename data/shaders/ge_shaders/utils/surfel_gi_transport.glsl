#define SURFEL_SET 2
#define MESH_TEXTURES_SET 3
layout(set = 4, binding = 2) uniform samplerCube u_skybox;
layout(set = 4, binding = 3) uniform sampler2DArrayShadow u_shadow_map;
#include "camera.glsl"
#include "constants_utils.glsl"
#include "pbr_utils.glsl"
#include "get_vertex_color.glsl"
#include "sample_mesh_texture.glsl"
#include "global_light_data.glsl"
#include "pbr_light.glsl"
#include "rt_utils.glsl"
#include "rt_scene.glsl"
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

float surfelGISunMap(vec3 position, vec3 direction, out vec3 segment)
{
    segment = vec3(0.0);
    bool mapped = (u_shadow_type & GST_SUN) != 0 && u_shadow_size > 0;
    if (mapped && pc.m_has_skybox != 0u)
    {
        for (int cascade = 0; cascade < SUN_CASCADES; ++cascade)
        {
            vec4 clip = u_global_light.m_shadow_projection_view_matrix[cascade] * vec4(position, 1.0);
            vec3 ndc = clip.xyz / clip.w;
            if (clip.w > 0.0 && all(lessThan(abs(ndc.xy), vec2(1.0 - 4.0 / float(u_shadow_size)))) &&
                ndc.z > 0.0 && ndc.z < 1.0)
                return getShadowPCF(u_shadow_map, ndc.xy * 0.5 + 0.5, cascade, ndc.z);
        }
    }
    if (!mapped && (u_rt_shadow_type & GST_SUN) == 0)
        return 1.0;
    segment = direction * RT_SHADOW_MAX;
    return 0.0;
}

vec3 surfelGIPointIrradiance(int index, vec3 delta, out vec3 direction, out float distance_to_light)
{
    vec4 source = u_global_light.m_lights[index].m_position_radius;
    vec4 color = u_global_light.m_lights[index].m_color_inverse_square_range;
    float squared = dot(delta, delta);
    float radius = max(source.w, 1e-4);
    direction = vec3(0.0);
    distance_to_light = 0.0;
    if (squared * color.w >= 1.0 || squared >= radius * radius)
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
    return color.rgb * (20.0 * cone * cone * (1.0 - distance_to_light / radius) / (1.0 + squared));
}

vec3 surfelGILocalLight(int index, vec3 position, vec3 normal)
{
    vec3 direction;
    float distance_to_light;
    vec3 light = surfelGIPointIrradiance(index, u_global_light.m_lights[index].m_position_radius.xyz - position,
        direction, distance_to_light);
    return light * max(dot(normal, direction), 0.0);
}

float surfelGILightMap(int index, vec3 position, vec3 origin, vec3 sun, out vec3 segment)
{
    if (index < 0)
        return surfelGISunMap(position, sun, segment);
    segment = vec3(0.0);
    vec3 source = u_global_light.m_lights[index].m_position_radius.xyz;
    if (pc.m_has_skybox != 0u && (u_shadow_type & GST_POINTLIGHT) != 0 &&
        u_shadow_size > 0 && index < int(u_point_shadow_limit))
        return sampleOmniShadow(index, source, position);
    vec3 delta = source - origin;
    if (dot(delta, delta) <= 1e-8)
        return 1.0;
    segment = delta;
    return 0.0;
}

float surfelGITraceShadow(vec3 origin, vec3 segment)
{
    float range = length(segment);
    rayQueryEXT shadow;
    rayQueryInitializeEXT(shadow, u_tlas, gl_RayFlagsTerminateOnFirstHitEXT,
        RT_MASK_STATIC | RT_MASK_DYNAMIC, origin, 0.0001, segment / range, range);
    RT_PROCEED(shadow)
    return rayQueryGetIntersectionTypeEXT(shadow, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}

vec3 surfelGIDirect(vec3 position, vec3 normal, vec3 offset, bool two_sided)
{
    vec3 sun = u_global_light.m_sun_direction;
    sun *= inversesqrt(max(dot(sun, sun), 1e-12));
    vec3 direct = vec3(0.0);
    for (int index = -1; index < u_global_light.m_light_count; ++index)
    {
        vec3 light = index < 0 ? u_global_light.m_sun_color * max(dot(sun, normal), 0.0) :
            surfelGILocalLight(index, position, normal);
        if (!any(greaterThan(light, vec3(0.0))))
            continue;
        vec3 origin = position + offset;
        if (two_sided && dot(offset, index < 0 ? sun : u_global_light.m_lights[index].m_position_radius.xyz - position) < 0.0)
            origin = position - offset;
        vec3 shadow;
        float visibility = surfelGILightMap(index, position, origin, sun, shadow);
        if (any(notEqual(shadow, vec3(0.0))))
            visibility = surfelGITraceShadow(origin, shadow);
        direct += visibility * light;
    }
    return direct * (1.0 / 3.14159265);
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
    float support = 1.0 - dist2 / (radius * radius);
    vec4 donor = u_surfels_vec4[id * 3u + 2u];
    float weight = support * support * smoothstep(0.8, 1.0, facing) *
        (1.0 - smoothstep(0.0, 0.12 * radius, separation)) * min(donor.w / SURFEL_CONFIDENT_SAMPLES, 1.0);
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

layout(set = SURFEL_SET, binding = 13, rgba32ui) uniform readonly uimage2D u_bounce_representatives;

vec4 reprojectedBounce(vec3 position, vec3 normal, uint owner)
{
    if (pc.m_camera_count != 1u || (pc.m_cache & (SURFEL_CACHE_FRAME | SURFEL_GI_RESET_CACHE)) != SURFEL_CACHE_FRAME)
        return vec4(0.0);
    ivec2 sample_pos;
    if (!projectSurfelHistory(position, sample_pos))
        return vec4(0.0);
    uvec2 record = imageLoad(u_bounce_representatives, surfelGatherTexel(sample_pos, imageSize(u_bounce_representatives).y, true)).wz;
    if (record.x == 0u || (record.y >> 28u) < 10u)
        return vec4(0.0);
    uvec3 donors = surfelGatherDonors(record);
    vec4 sum = vec4(0.0);
    for (int index = 0; index < 3 && donors[index] != 0u; ++index)
    {
        uint id = donors[index] - 1u;
        if (id >= pc.m_surfel_count || lighting[id].prior_rgb == ~0u)
            continue;
        vec4 sphere = u_surfels_vec4[id * 3u];
        vec3 delta = position - sphere.xyz;
        sum += bounceDonor(id, delta, sphere.w, dot(delta, delta), normal, owner);
    }
    return sum;
}

vec3 surfelGIHitBounce(vec3 position, vec3 normal, uint owner)
{
    vec4 cached = reprojectedBounce(position, normal, owner);
    if (cached.w >= 0.5)
        return cached.rgb / cached.w;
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

vec4 surfelGISegment(vec3 origin, vec3 direction, float t_min, float limit, out float direct_luminance)
{
    rayQueryEXT query;
    rayQueryInitializeEXT(query, u_tlas, gl_RayFlagsNoneEXT, RT_MASK_STATIC | RT_MASK_DYNAMIC,
        origin, t_min, direction, limit);
    RT_PROCEED(query)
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
    outgoing += diffuse * surfelGIDirect(position, normal, offset, two_sided);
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

float surfelTraceCellSize(vec3 position)
{
    float cell_size = intersectingClipSpacing(position, position);
    if (cell_size == 0.0)
        cell_size = getSurfelCellSize(getSurfelLevel(getSurfelCameraDistance(position)));
    return cell_size;
}

vec4 gameOfGoRule(float cell_size, vec3 origin, vec3 direction, out float direct_luminance)
{
    vec4 result = surfelGISegment(origin, direction, SURFEL_TRACE_EPSILON, 4.0 * cell_size, direct_luminance);
    if (result.w == 0.0)
    {
        vec4 probe = lookupVolume(origin + direction * (3.0 * cell_size), direction, false);
        result.rgb = probe.rgb * probe.a;
        direct_luminance = probe.a > 0.0 ? dot(result.rgb, vec3(0.2126, 0.7152, 0.0722)) : -1.0;
    }
    return result;
}
