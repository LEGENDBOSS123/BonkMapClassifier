// Static-site predictor: decode a Bonk map string in the browser, render it to
// a canvas, extract features, and predict its recommended mode — all client-side.

import { decodeFromDatabase } from "./BonkMapEditor/decodeFromDatabase.mjs";
import { encodeToDatabase } from "./BonkMapEditor/encodeToDatabase.mjs";
import { Map as BonkMap } from "./BonkMapEditor/Map.mjs";
import { extractFeatures } from "./map_features.mjs";
import { engineer } from "./engineer.mjs";
import { loadModel, predict } from "./tree_model.mjs";

const $ = (id) => document.getElementById(id);
const input = $("mapInput");
const canvas = $("mapCanvas");
const ctx = canvas.getContext("2d");
const statusEl = $("status");
const resultsEl = $("results");
const metaEl = $("meta");

const MODE_FROM_MO = {
    b: "Classic", bs: "Simple", ar: "Arrows", ard: "Death Arrows",
    sp: "Grapple", v: "VTOL", f: "Football",
};

let modelReady = false;
loadModel("./model.json")
    .then(() => { modelReady = true; setStatus("Model loaded. Paste a map string and hit Predict.", "ok"); })
    .catch((e) => setStatus("Could not load model.json: " + e.message, "err"));

function setStatus(msg, kind = "") {
    statusEl.textContent = msg;
    statusEl.className = "status " + kind;
}

function renderMap(decoded) {
    const map = BonkMap.fromJSON(decoded);
    ctx.fillStyle = "#1E3246";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    map.draw(ctx, canvas.height, 0, 0, 1);
}

function showResults(ranked, decoded) {
    const name = decoded.m?.n ?? "(untitled)";
    const author = decoded.m?.a ?? "(unknown)";
    const mo = decoded.m?.mo ?? "";
    const authorMode = mo === "" ? "none set by author" : (MODE_FROM_MO[mo] ?? `other (${mo})`);
    metaEl.innerHTML =
        `<strong>${escapeHtml(name)}</strong> by ${escapeHtml(author)}` +
        `<br><span class="dim">author's recommended mode: ${escapeHtml(authorMode)}</span>`;

    const top = ranked[0];
    resultsEl.innerHTML =
        `<div class="topline">Predicted: <strong>${top.name}</strong> ` +
        `<span class="dim">(${(top.prob * 100).toFixed(1)}%)</span></div>` +
        ranked.map((r) => {
            const pct = (r.prob * 100).toFixed(1);
            return `<div class="bar-row">
                <div class="bar-label">${r.name}</div>
                <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
                <div class="bar-pct">${pct}%</div>
            </div>`;
        }).join("");
}

function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) =>
        ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function run() {
    const str = input.value.trim();
    if (!str) { setStatus("Paste a map string first.", "err"); return; }
    if (!modelReady) { setStatus("Model still loading — try again in a moment.", "err"); return; }
    let isDecoded = false;
    let decoded;

    try {
        decoded = decodeFromDatabase(str);
        isDecoded = true;
    } catch (e) {
    }
    try {
        decoded = decodeFromDatabase(str.slice(1, -1));
        isDecoded = true;
    } catch (e) {
    }
    try {
        decoded = decodeFromDatabase(encodeToDatabase(JSON.parse(str.slice(1, -1))));
        isDecoded = true;
    } catch (e) {
    }
    try {
        decoded = decodeFromDatabase(encodeToDatabase(JSON.parse(str)));
        isDecoded = true;
    } catch (e) {
    }
    if(!isDecoded){
        setStatus("Could not decode the input as a Bonk map string.", "err");
    }

    try {
        renderMap(decoded);
    } catch (e) {
        setStatus("Decoded, but rendering failed: " + e.message, "err");
    }

    const feats = engineer(extractFeatures(decoded));
    const ranked = predict(feats);
    showResults(ranked, decoded);
    setStatus("Done.", "ok");
}

$("predictBtn").addEventListener("click", run);
input.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run();
});
