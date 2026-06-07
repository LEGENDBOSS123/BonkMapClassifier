"""
Train the map-mode predictor: a gradient-boosted decision-tree model (LightGBM)
on the labeled dataset (features.csv), for the 4 well-represented modes
(Arrows, Classic, Death Arrows, Grapple).

Reports held-out metrics, then refits on ALL labeled data and saves the model
to mode_model.joblib for use by predict.mjs / predict_mode.py.

Usage: .venv/bin/python train.py [features.csv]
"""
import sys
import time
from pathlib import Path

import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, top_k_accuracy_score,
    classification_report, confusion_matrix,
)

from mode_features import (
    engineer, final_feature_columns, TARGET_MODES, MODE_NAMES,
)

# Best hyperparameters found in tuning.
BEST_PARAMS = dict(
    n_estimators=700, num_leaves=63, learning_rate=0.02, subsample=0.85,
    colsample_bytree=0.6, min_child_samples=10, reg_lambda=3.0,
)
SEED = 42


def make_clf():
    return lgb.LGBMClassifier(
        objective="multiclass", class_weight="balanced", n_jobs=-1,
        random_state=SEED, verbose=-1, **BEST_PARAMS)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(csv_path):
    t0 = time.time()
    log(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    df = df[df["mode"].isin(TARGET_MODES)].copy()
    final_features = final_feature_columns(df)  # raw cols (from header) + engineered
    df = engineer(df)
    log(f"Training rows (top 4 modes): {len(df)}  |  features: {len(final_features)}")
    print(df["mode"].map(MODE_NAMES).value_counts().to_string(), "\n", flush=True)

    X = df[final_features]
    y = df["mode"].to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    log(f"Fit 1/2 (held-out): {len(X_tr)} train rows, {BEST_PARAMS['n_estimators']} rounds ...")
    clf = make_clf().fit(
        X_tr, y_tr,
        eval_set=[(X_te, y_te)],
        callbacks=[lgb.log_evaluation(period=50)],
    )
    log(f"Fit 1/2 done ({time.time()-t0:.0f}s elapsed). Scoring held-out set ...")
    proba = clf.predict_proba(X_te)
    pred = clf.predict(X_te)
    classes = list(clf.classes_)
    names = [MODE_NAMES[c] for c in classes]

    print("=" * 64)
    print("HELD-OUT EVALUATION")
    print("=" * 64)
    print(f"Accuracy:          {accuracy_score(y_te, pred)*100:.2f}%")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_te, pred)*100:.2f}%")
    print(f"Top-2 accuracy:    {top_k_accuracy_score(y_te, proba, k=2, labels=classes)*100:.2f}%\n")
    print(classification_report(y_te, pred, labels=classes, target_names=names, digits=3))
    cm = confusion_matrix(y_te, pred, labels=classes)
    print("Confusion matrix (row=true, col=pred):")
    print("true\\pred".ljust(14) + "".join(n[:9].rjust(10) for n in names))
    for i, nm in enumerate(names):
        print(nm.ljust(14) + "".join(str(v).rjust(10) for v in cm[i]))

    # Refit on ALL labeled data for the deployed model.
    log(f"Fit 2/2 (refit on all {len(X)} rows) ...")
    final = make_clf().fit(X, y)
    out = Path(csv_path).parent / "mode_model.joblib"
    joblib.dump({
        "model": final,
        "final_features": final_features,
        "classes": list(final.classes_),
        "mode_names": MODE_NAMES,
    }, out)
    log(f"Refit done. Saved -> {out.name}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "features.csv")
