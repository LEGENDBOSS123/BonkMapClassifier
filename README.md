# BonkMapClassifier

Predicts a Bonk.io map's **recommended game mode** (Arrows / Classic / Death
Arrows / Grapple) from its geometry, using a gradient-boosted decision-tree
model (LightGBM).

## Layout

| Path | Purpose |
|------|---------|
| `BonkMapEditor/` | Map library: decode/encode map strings and render maps |
| `map_features.mjs` | Turns a decoded map into numeric features |
| `extract_features.mjs` | Builds the training dataset from the map database → `features.csv` |
| `mode_features.py` | Shared feature engineering (densities) for training + prediction |
| `train.py` | Trains the model → `mode_model.joblib` |
| `predict.mjs` | **Insert a map → render `map.png` + predict → `results.txt`** |
| `predict_mode.py` | Runs the model on one map's features (called by `predict.mjs`) |
| `features.csv` | Labeled training dataset |
| `mode_model.joblib` | Trained model |

## 1. Predict (insert map data)

Give it a Bonk map string (the game's "leveldata" string):

```bash
node predict.mjs "<map string>"
# or
node predict.mjs --file mymap.txt
# or
echo "<map string>" | node predict.mjs
```

Outputs:
- **`map.png`** — the rendered map
- **`results.txt`** — predicted mode + probability for each label

## 2. Train the model

```bash
.venv/bin/python train.py            # reads features.csv -> mode_model.joblib
```

Prints held-out accuracy, a confusion matrix, then refits on all data and saves
the model.

## 3. Rebuild the dataset (optional)

Only needed to regenerate `features.csv` from the map database:

```bash
node extract_features.mjs all        # full DB (labeled maps) -> features.csv
```

## Setup

- Node deps: `npm install` (`@napi-rs/canvas`, `mongodb`)
- Python env: `.venv/` with `lightgbm`, `scikit-learn`, `pandas`, `joblib`
