float fogOpacity(float optical_depth)
{
    return optical_depth < 0.001 ? optical_depth * (1.0 - 0.5 * optical_depth) :
        1.0 - exp(-optical_depth);
}

const float FOG_INV_FOUR_PI = 0.07957747155;

// Bevy Henyey-Greenstein phase function (asymmetry g supplied from C++ UBO)
float fogPhase(float cosine, float asymmetry)
{
    float g = clamp(asymmetry, -0.99, 0.99);
    float width = 1.0 - abs(g);
    float denom = width * width + 2.0 * (abs(g) - g * clamp(cosine, -1.0, 1.0));
    return FOG_INV_FOUR_PI * (1.0 - g * g) / (denom * sqrt(denom));
}

struct FogLightSegment
{
    float along;
    float height;
    float first_angle;
    float angle_step;
};

bool intersectFogLight(vec3 light_pos, vec3 ray_dir, float radius, float ray_length,
                       int steps, float core_radius_sq, out FogLightSegment segment)
{
    segment.along = dot(light_pos, ray_dir);
    vec3 perpendicular = light_pos - segment.along * ray_dir;
    float distance_sq = dot(perpendicular, perpendicular);
    if (radius <= 0.0 || distance_sq >= radius * radius)
        return false;
    float half_chord = sqrt(radius * radius - distance_sq);
    float begin = max(0.0, segment.along - half_chord);
    float end = min(ray_length, segment.along + half_chord);
    if (begin >= end)
        return false;
    segment.height = sqrt(core_radius_sq + distance_sq);
    segment.first_angle = atan((begin - segment.along) / segment.height);
    segment.angle_step = (atan((end - segment.along) / segment.height) -
        segment.first_angle) / float(steps);
    return true;
}

float sampleFogLight(FogLightSegment segment, float sample_index, vec3 ray_dir,
                     vec3 light_pos, float radius, vec3 spot_dir, vec2 cone,
                     float extinction, float asymmetry, out float travel, out float light_distance)
{
    travel = max(0.0, segment.along + segment.height *
        tan(segment.first_angle + sample_index * segment.angle_step));
    vec3 to_light = light_pos - travel * ray_dir;
    light_distance = length(to_light);
    vec3 incident = to_light / max(light_distance, 1e-6);
    float spot = cone.x == 0.0 ? 1.0 :
        clamp(dot(-spot_dir, incident) * abs(cone.x) + cone.y, 0.0, 1.0);
    float factor = (light_distance * light_distance) / max(radius * radius, 1e-8);
    float smooth_factor = clamp(1.0 - factor * factor, 0.0, 1.0);
    float window = smooth_factor * smooth_factor;
    return fogPhase(dot(ray_dir, incident), asymmetry) * spot * spot *
        window * exp(-extinction * (travel + light_distance));
}
