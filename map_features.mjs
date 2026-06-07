// Pure feature extraction (no dependencies). Shared by the dataset builder
// (extract_features.mjs) and the predictor (predict.mjs).
//
// extractFeatures(decoded) -> flat object of numeric features for one decoded
// map (the output of BonkMapEditor/decodeFromDatabase).
//
// Besides scalar counts, we summarize several per-element quantities (shape
// sizes, material props, body physics, ...) as distributions: the 10th / 50th
// / 90th percentile and the inter-quartile range (p75 - p25). Sizes are left in
// raw map units (NOT divided by ppm). Empty distributions use the sentinel -1.

// Linear-interpolated quantile of a pre-sorted ascending array.
function quantile(sorted, p) {
    const n = sorted.length;
    if (n === 1) return sorted[0];
    const idx = p * (n - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    if (lo === hi) return sorted[lo];
    const frac = idx - lo;
    return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

// Summarize a list of numbers as {prefix_p10, prefix_p50, prefix_p90, prefix_iqr}.
function summarize(values, prefix) {
    if (values.length === 0) {
        return {
            [`${prefix}_p10`]: -1, [`${prefix}_p50`]: -1,
            [`${prefix}_p90`]: -1, [`${prefix}_iqr`]: -1,
        };
    }
    const s = [...values].sort((a, b) => a - b);
    return {
        [`${prefix}_p10`]: quantile(s, 0.10),
        [`${prefix}_p50`]: quantile(s, 0.50),
        [`${prefix}_p90`]: quantile(s, 0.90),
        [`${prefix}_iqr`]: quantile(s, 0.75) - quantile(s, 0.25),
    };
}

const isNum = (x) => typeof x === "number" && Number.isFinite(x);

// Axis-aligned size, area and perimeter of a decoded shape (local frame; the
// shape's own rotation is captured separately as an angle feature). Returns
// null for shapes we can't measure (e.g. an empty polygon).
function shapeGeometry(sh) {
    if (sh.type === "bx") {
        const w = sh.w ?? 0, h = sh.h ?? 0;
        return { w, h, area: w * h, perimeter: 2 * (w + h) };
    }
    if (sh.type === "ci") {
        const r = sh.r ?? 0;
        return { w: 2 * r, h: 2 * r, area: Math.PI * r * r, perimeter: 2 * Math.PI * r, radius: r };
    }
    if (sh.type === "po") {
        const v = sh.v ?? [];
        if (v.length === 0) return null;
        const scale = sh.s ?? 1;
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        let area2 = 0, perim = 0;
        for (let i = 0; i < v.length; i++) {
            const [x1, y1] = v[i];
            const [x2, y2] = v[(i + 1) % v.length];
            if (x1 < minX) minX = x1; if (x1 > maxX) maxX = x1;
            if (y1 < minY) minY = y1; if (y1 > maxY) maxY = y1;
            area2 += x1 * y2 - x2 * y1;
            perim += Math.hypot(x2 - x1, y2 - y1);
        }
        return {
            w: (maxX - minX) * scale,
            h: (maxY - minY) * scale,
            area: (Math.abs(area2) / 2) * scale * scale,
            perimeter: perim * scale,
            vertices: v.length,
        };
    }
    return null;
}

export function extractFeatures(map) {
    const physics = map.physics ?? {};
    const shapes = physics.shapes ?? [];
    const fixtures = physics.fixtures ?? [];
    const bodies = physics.bodies ?? [];
    const joints = physics.joints ?? [];
    const spawns = map.spawns ?? [];
    const capZones = map.capZones ?? [];
    const s = map.settings ?? map.s ?? {};

    // --- Fixture-level counts (a "shape" = a placed fixture) ---------------
    let numDeath = 0, numNormal = 0, numNoGrapple = 0, numInnerGrapple = 0;
    let numBox = 0, numCircle = 0, numPolygon = 0;
    // Per-shape distributions.
    const dShapeArea = [], dShapeWidth = [], dShapeHeight = [], dShapeAspect = [];
    const dShapeExtent = [], dShapeAngle = [], dShapePerimeter = [];
    const dCircleRadius = [], dPolyVertices = [];
    // Per-fixture material distributions (these fields are often null = inherit).
    const dFixFriction = [], dFixBounce = [], dFixDensity = [];
    for (const fx of fixtures) {
        if (fx.d) numDeath++; else numNormal++;
        if (fx.ng) numNoGrapple++;
        if (fx.ig) numInnerGrapple++;

        if (isNum(fx.fr)) dFixFriction.push(fx.fr);
        if (isNum(fx.re)) dFixBounce.push(fx.re);
        if (isNum(fx.de)) dFixDensity.push(fx.de);

        const sh = shapes[fx.sh];
        if (sh) {
            if (sh.type === "bx") numBox++;
            else if (sh.type === "ci") numCircle++;
            else if (sh.type === "po") numPolygon++;

            const g = shapeGeometry(sh);
            if (g) {
                dShapeArea.push(g.area);
                dShapeWidth.push(g.w);
                dShapeHeight.push(g.h);
                dShapePerimeter.push(g.perimeter);
                const lo = Math.min(g.w, g.h), hi = Math.max(g.w, g.h);
                dShapeAspect.push(lo > 0 ? hi / lo : 1);
                dShapeExtent.push(hi);
                if (g.radius !== undefined) dCircleRadius.push(g.radius);
                if (g.vertices !== undefined) dPolyVertices.push(g.vertices);
            }
            if ((sh.type === "bx" || sh.type === "po") && isNum(sh.a)) dShapeAngle.push(sh.a);
        }
    }

    // --- Body-level counts & physics distributions ------------------------
    let numStationary = 0, numFreeMoving = 0, numKinematic = 0;
    let numBouncyShapes = 0;          // fixtures living in a bouncy (re > 0) body
    let numPlayerCollideShapes = 0;   // physics fixtures in bodies that hit players
    const dBodyBounce = [], dBodyFriction = [], dBodyDensity = [], dBodyAngle = [];
    const dBodySpeed = [], dBodySpin = [], dBodyLinDrag = [], dBodySpinDrag = [];
    const dBodyForceZone = [], dBodyFixtures = [];
    for (const b of bodies) {
        if (b.type === "s") numStationary++;
        else if (b.type === "d") numFreeMoving++;
        else if (b.type === "k") numKinematic++;

        const fxList = b.fx ?? [];
        if ((b.re ?? 0) > 0) numBouncyShapes += fxList.length;
        if (b.f_p) {
            for (const fi of fxList) {
                const fx = fixtures[fi];
                if (fx && !fx.np) numPlayerCollideShapes++;
            }
        }

        if (isNum(b.re)) dBodyBounce.push(b.re);
        if (isNum(b.fric)) dBodyFriction.push(b.fric);
        if (isNum(b.de)) dBodyDensity.push(b.de);
        if (isNum(b.a)) dBodyAngle.push(b.a);
        if (Array.isArray(b.lv) && isNum(b.lv[0]) && isNum(b.lv[1])) {
            dBodySpeed.push(Math.hypot(b.lv[0], b.lv[1]));
        }
        if (isNum(b.av)) dBodySpin.push(b.av);
        if (isNum(b.ld)) dBodyLinDrag.push(b.ld);
        if (isNum(b.ad)) dBodySpinDrag.push(b.ad);
        if (b.fz?.on && isNum(b.fz.cf)) dBodyForceZone.push(b.fz.cf);
        dBodyFixtures.push(fxList.length);
    }

    // --- Joints -----------------------------------------------------------
    let jRot = 0, jRod = 0, jPath = 0, jSpring = 0, jGear = 0;
    const jointedBodies = new Set();
    for (const j of joints) {
        switch (j.type) {
            case "rv": jRot++; break;
            case "d": jRod++; break;
            case "lpj": jPath++; break;
            case "lsj": jSpring++; break;
            case "g": jGear++; break;
        }
        // Gear joints reference other joints (ja/jb), not bodies -> skip.
        if (j.type !== "g") {
            if (j.ba != null && j.ba !== -1) jointedBodies.add(j.ba);
            if (j.bb != null && j.bb !== -1) jointedBodies.add(j.bb);
        }
    }

    // --- Spawns (a spawn can belong to multiple teams) --------------------
    let spFFA = 0, spRed = 0, spBlue = 0, spGreen = 0, spYellow = 0;
    const dSpawnPriority = [];
    for (const sp of spawns) {
        if (sp.f) spFFA++;
        if (sp.r) spRed++;
        if (sp.b) spBlue++;
        if (sp.gr) spGreen++;
        if (sp.ye) spYellow++;
        if (isNum(sp.priority)) dSpawnPriority.push(sp.priority);
    }

    // --- Cap zones --------------------------------------------------------
    let capNormal = 0, capNonNormal = 0;
    let capTimeSum = 0, capTimeMin = Infinity, capCount = 0;
    const dCapTime = [];
    for (const cz of capZones) {
        if (cz.ty === 1) capNormal++; else capNonNormal++;
        const l = cz.l;
        if (isNum(l)) {
            capTimeSum += l;
            if (l < capTimeMin) capTimeMin = l;
            capCount++;
            dCapTime.push(l);
        }
    }
    // Sentinel -1 when there are no cap zones (distinguish from a real 0).
    const avgCapTime = capCount > 0 ? capTimeSum / capCount : -1;
    const minCapTime = capCount > 0 ? capTimeMin : -1;

    return {
        // --- scalar counts / flags ---
        num_shapes: fixtures.length,
        num_death_shapes: numDeath,
        num_normal_shapes: numNormal,
        num_stationary_bodies: numStationary,
        num_freemoving_bodies: numFreeMoving,
        num_kinematic_bodies: numKinematic,
        num_bodies_with_joint: jointedBodies.size,
        ppm: physics.ppm ?? 0,
        num_bouncy_shapes: numBouncyShapes,
        num_player_collide_shapes: numPlayerCollideShapes,
        num_spawns: spawns.length,
        num_normal_capzones: capNormal,
        num_nonnormal_capzones: capNonNormal,
        flag_no_collide: s.nc ? 1 : 0,
        flag_respawn: s.re ? 1 : 0,
        flag_fly: s.fl ? 1 : 0,
        num_joint_rotation: jRot,
        num_joint_rod: jRod,
        num_joint_path: jPath,
        num_joint_spring: jSpring,
        num_joint_gear: jGear,
        num_nograpple_fixtures: numNoGrapple,
        num_innergrapple_fixtures: numInnerGrapple,
        num_ffa_spawns: spFFA,
        num_red_spawns: spRed,
        num_blue_spawns: spBlue,
        num_green_spawns: spGreen,
        num_yellow_spawns: spYellow,
        num_box_shapes: numBox,
        num_circle_shapes: numCircle,
        num_polygon_shapes: numPolygon,
        avg_cap_time: avgCapTime,
        min_cap_time: minCapTime,
        // --- shape geometry distributions ---
        ...summarize(dShapeArea, "shape_area"),
        ...summarize(dShapeWidth, "shape_width"),
        ...summarize(dShapeHeight, "shape_height"),
        ...summarize(dShapeAspect, "shape_aspect"),
        ...summarize(dShapeExtent, "shape_extent"),
        ...summarize(dShapeAngle, "shape_angle"),
        ...summarize(dShapePerimeter, "shape_perimeter"),
        ...summarize(dCircleRadius, "circle_radius"),
        ...summarize(dPolyVertices, "poly_vertices"),
        // --- fixture material distributions ---
        ...summarize(dFixFriction, "fix_friction"),
        ...summarize(dFixBounce, "fix_bounce"),
        ...summarize(dFixDensity, "fix_density"),
        // --- body physics distributions ---
        ...summarize(dBodyBounce, "body_bounce"),
        ...summarize(dBodyFriction, "body_friction"),
        ...summarize(dBodyDensity, "body_density"),
        ...summarize(dBodyAngle, "body_angle"),
        ...summarize(dBodySpeed, "body_speed"),
        ...summarize(dBodySpin, "body_spin"),
        ...summarize(dBodyLinDrag, "body_lindrag"),
        ...summarize(dBodySpinDrag, "body_spindrag"),
        ...summarize(dBodyForceZone, "body_forcezone"),
        ...summarize(dBodyFixtures, "body_fixtures"),
        // --- spawn / cap-zone distributions ---
        ...summarize(dSpawnPriority, "spawn_priority"),
        ...summarize(dCapTime, "cap_time"),
    };
}

export const FEATURE_NAMES = Object.keys(extractFeatures({}));
