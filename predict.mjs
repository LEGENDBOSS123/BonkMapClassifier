// Insert a Bonk map and predict its recommended mode.
//
// Give it a Bonk map string (the same "leveldata" string the game uses; the
// commented example in BonkMapEditor/main.mjs is one). It decodes the map,
// renders it to map.png, and writes mode probabilities to results.txt.
//
// Usage:
//   node predict.mjs "<map string>"
//   node predict.mjs --file path/to/mapstring.txt
//   echo "<map string>" | node predict.mjs            # read from stdin

import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
import fs from "node:fs";

import { createCanvas } from "@napi-rs/canvas";

// Browser shim required before importing the BonkMapEditor Map class.
if (typeof globalThis.OffscreenCanvas === "undefined") {
    globalThis.OffscreenCanvas = class OffscreenCanvas {
        constructor(w, h) { return createCanvas(Math.max(1, w | 0), Math.max(1, h | 0)); }
    };
}

const { decodeFromDatabase } = await import("./BonkMapEditor/decodeFromDatabase.mjs");
const { Map: BonkMap } = await import("./BonkMapEditor/Map.mjs");
const { extractFeatures } = await import("./map_features.mjs");

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const HEIGHT = 1024;

function readStdin() {
    try { return fs.readFileSync(0, "utf8"); } catch { return ""; }
}

function getMapString() {
    const args = process.argv.slice(2);
    if (args[0] === "--file" && args[1]) return fs.readFileSync(args[1], "utf8").trim();
    if (args[0]) return args[0].trim();
    return readStdin().trim();
}

function renderMapToPng(decoded, outPath) {
    const map = BonkMap.fromJSON(decoded);
    const canvas = createCanvas((730 / 500) * HEIGHT, HEIGHT);
    map.draw(canvas.getContext("2d"), HEIGHT, 0, 0, 1);
    fs.writeFileSync(outPath, canvas.toBuffer("image/png"));
}

function main() {
    const mapString = getMapString();
    if (!mapString) {
        console.error("No map data provided. Pass a map string, --file <path>, or pipe via stdin.");
        process.exit(2);
    }

    let decoded;
    try {
        decoded = decodeFromDatabase(mapString);
    } catch (err) {
        console.error("Could not decode map string:", err.message);
        process.exit(1);
    }

    const outPng = path.join(__dirname, "map.png");
    renderMapToPng(decoded, outPng);
    console.log(`Rendered map "${decoded.m?.n}" by ${decoded.m?.a} -> ${outPng}`);

    const payload = {
        metadata: {
            name: decoded.m?.n,
            author: decoded.m?.a,
            actual_mode: decoded.m?.mo ?? "",
        },
        features: extractFeatures(decoded),
    };
    const tmpJson = path.join(__dirname, "_predict_in.json");
    fs.writeFileSync(tmpJson, JSON.stringify(payload));

    const py = path.join(__dirname, ".venv", "bin", "python");
    const res = spawnSync(
        py, [path.join(__dirname, "predict_mode.py"), tmpJson, path.join(__dirname, "results.txt")],
        { stdio: "inherit" });
    fs.rmSync(tmpJson, { force: true });
    if (res.status !== 0) process.exit(res.status ?? 1);

    console.log("Done. Image: map.png | Predictions: results.txt");
}

main();
