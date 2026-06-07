"""
Shared feature definitions for the map-mode predictor, so that training and
single-map inference engineer features in exactly the same way.

The raw features are whatever columns extract_features.mjs / map_features.mjs
emit (counts, flags, and per-element distribution summaries). Rather than
hard-coding that list, callers derive it from the data with raw_feature_columns()
so new features flow through automatically. engineer() then adds the
density/ratio features used by the model.
"""
import numpy as np


def raw_feature_columns(df):
    """The raw feature columns of a dataframe: everything except the label."""
    return [c for c in df.columns if c != "mode"]


def final_feature_columns(df):
    """All model input columns: raw features + engineered ones (in order)."""
    return raw_feature_columns(df) + ENGINEERED_FEATURES


def engineer(df):
    """Add density/ratio features. Input df must contain RAW_FEATURES columns.
    Works for both the full training frame and a single-row inference frame."""
    f = df.copy()

    def safe(a, b):
        b = b.replace(0, np.nan)
        return (a / b).fillna(0.0)

    total_bodies = (f.num_stationary_bodies + f.num_freemoving_bodies
                    + f.num_kinematic_bodies)
    total_joints = (f.num_joint_rotation + f.num_joint_rod + f.num_joint_path
                    + f.num_joint_spring + f.num_joint_gear)
    total_caps = f.num_normal_capzones + f.num_nonnormal_capzones
    ns = f.num_shapes

    f["total_bodies"] = total_bodies
    f["total_joints"] = total_joints
    f["total_capzones"] = total_caps

    f["death_ratio"] = safe(f.num_death_shapes, ns)
    f["bouncy_ratio"] = safe(f.num_bouncy_shapes, ns)
    f["nograpple_ratio"] = safe(f.num_nograpple_fixtures, ns)
    f["innergrapple_ratio"] = safe(f.num_innergrapple_fixtures, ns)
    f["box_ratio"] = safe(f.num_box_shapes, ns)
    f["circle_ratio"] = safe(f.num_circle_shapes, ns)
    f["polygon_ratio"] = safe(f.num_polygon_shapes, ns)

    f["freemoving_ratio"] = safe(f.num_freemoving_bodies, total_bodies)
    f["stationary_ratio"] = safe(f.num_stationary_bodies, total_bodies)
    f["jointed_body_ratio"] = safe(f.num_bodies_with_joint, total_bodies)
    f["shapes_per_body"] = safe(ns, total_bodies)
    f["joints_per_body"] = safe(total_joints, total_bodies)
    f["death_per_body"] = safe(f.num_death_shapes, total_bodies)

    f["nonnormal_cap_ratio"] = safe(f.num_nonnormal_capzones, total_caps)
    f["ffa_ratio"] = safe(f.num_ffa_spawns, f.num_spawns)
    f["red_ratio"] = safe(f.num_red_spawns, f.num_spawns)
    f["blue_ratio"] = safe(f.num_blue_spawns, f.num_spawns)
    f["team_spawn_ratio"] = safe(f.num_red_spawns + f.num_blue_spawns, f.num_spawns)

    f["has_death"] = (f.num_death_shapes > 0).astype(int)
    f["has_nograpple"] = (f.num_nograpple_fixtures > 0).astype(int)
    f["has_capzone"] = (total_caps > 0).astype(int)
    f["has_joint"] = (total_joints > 0).astype(int)
    return f


# Engineered feature names (everything engineer() adds, in order).
ENGINEERED_FEATURES = [
    "total_bodies", "total_joints", "total_capzones",
    "death_ratio", "bouncy_ratio", "nograpple_ratio", "innergrapple_ratio",
    "box_ratio", "circle_ratio", "polygon_ratio",
    "freemoving_ratio", "stationary_ratio", "jointed_body_ratio",
    "shapes_per_body", "joints_per_body", "death_per_body",
    "nonnormal_cap_ratio", "ffa_ratio", "red_ratio", "blue_ratio",
    "team_spawn_ratio",
    "has_death", "has_nograpple", "has_capzone", "has_joint",
]

TARGET_MODES = ["ar", "b", "ard", "sp"]
MODE_NAMES = {"ar": "Arrows", "b": "Classic", "ard": "Death Arrows", "sp": "Grapple"}
