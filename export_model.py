"""
Export the trained LightGBM model (mode_model.joblib) to a compact JSON of
decision trees that a few lines of JavaScript can evaluate in the browser — so
the predictor runs fully client-side on a static GitHub Pages site (no Python).

A gradient-boosted multiclass model is just: for each class, sum the leaf values
of that class's trees, then softmax. We flatten each tree into parallel arrays
(feature / threshold / left / right / value) and validate that walking them
reproduces scikit-learn's predict_proba before writing the file.

Usage: .venv/bin/python export_model.py [out.json]   (default docs/model.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from mode_features import engineer, TARGET_MODES, MODE_NAMES

HERE = Path(__file__).parent


def flatten_tree(node):
    """Flatten one LightGBM tree (nested dict) into parallel arrays.
    feature[i] = -1 marks a leaf whose output is value[i]."""
    feat, thr, left, right, val = [], [], [], [], []

    def add(n):
        idx = len(feat)
        feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); val.append(0.0)
        if "leaf_value" in n:
            val[idx] = float(n["leaf_value"])
            return idx
        # internal node (all our splits are numerical "<=")
        feat[idx] = int(n["split_feature"])
        thr[idx] = float(n["threshold"])
        left[idx] = add(n["left_child"])
        right[idx] = add(n["right_child"])
        return idx

    add(node)
    return {"f": feat, "t": thr, "l": left, "r": right, "v": val}


def walk(tree, x):
    """Evaluate one flattened tree (mirrors the JS evaluator)."""
    i = 0
    while tree["f"][i] != -1:
        i = tree["l"][i] if x[tree["f"][i]] <= tree["t"][i] else tree["r"][i]
    return tree["v"][i]


def main(out_path):
    bundle = joblib.load(HERE / "mode_model.joblib")
    model = bundle["model"]
    final_features = list(bundle["final_features"])
    classes = list(bundle["classes"])          # e.g. ['ar','ard','b','sp']
    n_class = len(classes)

    dumped = model.booster_.dump_model()
    assert dumped["num_class"] == n_class
    # tree i contributes to class (i % n_class), matching label-encoder order.
    trees = [flatten_tree(ti["tree_structure"]) for ti in dumped["tree_info"]]

    payload = {
        "classes": classes,
        "mode_names": {c: MODE_NAMES[c] for c in classes},
        "features": final_features,
        "n_class": n_class,
        "trees": trees,
    }

    # ---- Validate: tree walk + softmax must match predict_proba ----------
    df = pd.read_csv(HERE / "features.csv")
    df = df[df["mode"].isin(TARGET_MODES)].head(300).copy()
    df = engineer(df)
    X = df[final_features].to_numpy(dtype=float)
    ref = model.predict_proba(X)

    def predict_one(x):
        raw = np.zeros(n_class)
        for ti, tree in enumerate(trees):
            raw[ti % n_class] += walk(tree, x)
        e = np.exp(raw - raw.max())
        return e / e.sum()

    mine = np.vstack([predict_one(x) for x in X])
    max_err = float(np.abs(mine - ref).max())
    print(f"Trees: {len(trees)}  | classes: {classes}  | features: {len(final_features)}")
    print(f"Max |JS-walk - predict_proba| over 300 rows: {max_err:.2e}")
    assert max_err < 1e-6, "Tree-walk does not match scikit predict_proba!"

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    mb = out.stat().st_size / 1e6
    print(f"Wrote {out}  ({mb:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "docs" / "model.json")
