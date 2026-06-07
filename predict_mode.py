"""
Predict recommended-mode probabilities for ONE map.

Reads a JSON file written by predict.mjs:
    { "metadata": {"name":..., "author":..., "actual_mode":...},
      "features": { ...raw features from map_features.mjs... } }
Loads mode_model.joblib, engineers features, writes a probability report to the
output file (default results.txt) and prints it.

Usage: .venv/bin/python predict_mode.py input.json [results.txt]
"""
import json
import sys
from pathlib import Path

import pandas as pd
import joblib

from mode_features import engineer, MODE_NAMES

HERE = Path(__file__).parent


def main(in_json, out_txt):
    bundle = joblib.load(HERE / "mode_model.joblib")
    model = bundle["model"]
    final_features = bundle["final_features"]
    classes = bundle["classes"]

    payload = json.loads(Path(in_json).read_text())
    meta = payload.get("metadata", {})
    feats = payload["features"]

    # Build a 1-row frame from the feature dict (keyed by name, order-independent),
    # engineer the same density features, then select the model's columns.
    row = pd.DataFrame([feats])
    X = engineer(row)[final_features]

    proba = model.predict_proba(X)[0]
    ranked = sorted(zip(classes, proba), key=lambda t: -t[1])
    top_code, top_p = ranked[0]

    # The author's own recommended mode, if the inserted map had one.
    actual = meta.get("actual_mode", "")
    if actual == "":
        actual_str = "none set by author"
    else:
        actual_str = MODE_NAMES.get(actual, f"other ({actual})")

    lines = []
    lines.append("Map-mode prediction")
    lines.append(f"  name:   {meta.get('name')!r}")
    lines.append(f"  author: {meta.get('author')!r}")
    lines.append(f"  author's recommended mode: {actual_str}")
    lines.append("-" * 56)
    lines.append(f"Predicted mode: {MODE_NAMES[top_code]}  ({top_p*100:.1f}%)")
    lines.append("")
    lines.append("Label probabilities:")
    for code, p in ranked:
        bar = "#" * int(round(p * 30))
        lines.append(f"  {MODE_NAMES[code]:14s} {p*100:5.1f}%  {bar}")
    lines.append("-" * 56)
    lines.append("Rendered image: map.png")
    lines.append("Model: LightGBM (top 4 modes: Arrows / Classic / Death Arrows / Grapple)")
    report = "\n".join(lines) + "\n"

    Path(out_txt).write_text(report)
    print(report)


if __name__ == "__main__":
    in_json = sys.argv[1]
    out_txt = sys.argv[2] if len(sys.argv) > 2 else "results.txt"
    main(in_json, out_txt)
