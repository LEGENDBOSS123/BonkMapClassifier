#!/usr/bin/env bash
# Build the self-contained static site in docs/ for GitHub Pages.
# Copies the browser runtime (map library + feature extractor) and re-exports
# the trained model to JSON. Run after retraining or changing features.
set -euo pipefail
cd "$(dirname "$0")"

echo "1/3  Copying map library + feature extractor into docs/ ..."
rm -rf docs/BonkMapEditor
cp -r BonkMapEditor docs/BonkMapEditor
cp map_features.mjs docs/map_features.mjs

echo "2/3  Exporting model -> docs/model.json ..."
.venv/bin/python export_model.py docs/model.json

echo "3/3  Marking site as static (.nojekyll) ..."
touch docs/.nojekyll

echo "Done. Serve docs/ locally with:  python3 -m http.server -d docs 8000"
echo "GitHub Pages: Settings -> Pages -> Deploy from branch -> main -> /docs"
