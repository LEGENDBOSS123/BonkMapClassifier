// Port of mode_features.py `engineer()` — adds the density/ratio features the
// model expects, from the raw features produced by map_features.mjs.
// Keep in sync with mode_features.py (build_site.sh regenerates the site).

export function engineer(f) {
    const safe = (a, b) => (b === 0 ? 0 : a / b); // matches pandas safe(): /0 -> 0

    const total_bodies = f.num_stationary_bodies + f.num_freemoving_bodies + f.num_kinematic_bodies;
    const total_joints = f.num_joint_rotation + f.num_joint_rod + f.num_joint_path
        + f.num_joint_spring + f.num_joint_gear;
    const total_caps = f.num_normal_capzones + f.num_nonnormal_capzones;
    const ns = f.num_shapes;

    return {
        ...f,
        total_bodies,
        total_joints,
        total_capzones: total_caps,

        death_ratio: safe(f.num_death_shapes, ns),
        bouncy_ratio: safe(f.num_bouncy_shapes, ns),
        nograpple_ratio: safe(f.num_nograpple_fixtures, ns),
        innergrapple_ratio: safe(f.num_innergrapple_fixtures, ns),
        box_ratio: safe(f.num_box_shapes, ns),
        circle_ratio: safe(f.num_circle_shapes, ns),
        polygon_ratio: safe(f.num_polygon_shapes, ns),

        freemoving_ratio: safe(f.num_freemoving_bodies, total_bodies),
        stationary_ratio: safe(f.num_stationary_bodies, total_bodies),
        jointed_body_ratio: safe(f.num_bodies_with_joint, total_bodies),
        shapes_per_body: safe(ns, total_bodies),
        joints_per_body: safe(total_joints, total_bodies),
        death_per_body: safe(f.num_death_shapes, total_bodies),

        nonnormal_cap_ratio: safe(f.num_nonnormal_capzones, total_caps),
        ffa_ratio: safe(f.num_ffa_spawns, f.num_spawns),
        red_ratio: safe(f.num_red_spawns, f.num_spawns),
        blue_ratio: safe(f.num_blue_spawns, f.num_spawns),
        team_spawn_ratio: safe(f.num_red_spawns + f.num_blue_spawns, f.num_spawns),

        has_death: f.num_death_shapes > 0 ? 1 : 0,
        has_nograpple: f.num_nograpple_fixtures > 0 ? 1 : 0,
        has_capzone: total_caps > 0 ? 1 : 0,
        has_joint: total_joints > 0 ? 1 : 0,
    };
}
