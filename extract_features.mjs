// Dataset builder: scan the Bonk map database, extract features for each map,
// and write a CSV (features + `mode` label) used to train the predictor.
//
// Usage:
//   node extract_features.mjs all              # full DB, labeled maps -> features.csv
//   node extract_features.mjs 40000 sample.csv # random sample of 40k maps
//
// (Training reads the CSV; you only need to re-run this to rebuild the dataset.)

import fs from "node:fs";
import { MongoClient } from "mongodb";
import { decodeFromDatabase } from "./BonkMapEditor/decodeFromDatabase.mjs";
import { extractFeatures, FEATURE_NAMES } from "./map_features.mjs";

// Load .env (if present) into process.env — Node's built-in loader, no deps.
try { process.loadEnvFile(); } catch { /* no .env file; rely on real env */ }

const MONGO_URI = process.env.MONGO_URI;
if (!MONGO_URI) {
    console.error("MONGO_URI is not set. Copy .env.example to .env and fill it in.");
    process.exit(1);
}

// Bonk recommended-mode codes seen in the live data.
const KNOWN_MODES = new Set(["b", "bs", "ar", "ard", "sp", "v", "f"]);

async function main() {
    const sizeArg = (process.argv[2] || "all").toLowerCase();
    const full = sizeArg === "all" || sizeArg === "full" || sizeArg === "0";
    const sampleSize = full ? 0 : parseInt(sizeArg, 10);
    const outCsv = process.argv[3] || "features.csv";
    const labeledOnly = full; // full scan keeps only maps with a recommended mode

    const client = new MongoClient(MONGO_URI, { serverSelectionTimeoutMS: 8000 });
    await client.connect();
    try {
        const maps = client.db("Bonk").collection("bonk2-maps");
        const total = await maps.estimatedDocumentCount();

        let cursor;
        if (full) {
            console.log(`Full scan of ~${total} maps (labeled only) -> ${outCsv}`);
            cursor = maps.find({}, { projection: { leveldata: 1 } }).batchSize(2000);
        } else {
            console.log(`Sampling ${sampleSize} maps -> ${outCsv}`);
            cursor = maps.aggregate(
                [{ $sample: { size: sampleSize } }, { $project: { leveldata: 1 } }],
                { allowDiskUse: true }
            );
        }

        // Stream rows to disk so we don't hold the whole dataset in memory.
        const out = fs.createWriteStream(outCsv);
        out.write([...FEATURE_NAMES, "mode"].join(",") + "\n");

        const labelDist = new Map();
        let processed = 0, errors = 0, labeled = 0, written = 0;
        const denom = full ? total : sampleSize;

        for await (const doc of cursor) {
            processed++;
            let decoded;
            try {
                decoded = decodeFromDatabase(doc.leveldata);
            } catch {
                errors++;
                continue;
            }
            const mo = decoded.m?.mo ?? "";
            if (labeledOnly && mo === "") continue; // skip maps with no mode
            const label = mo === "" ? "none" : (KNOWN_MODES.has(mo) ? mo : `other:${mo}`);
            if (mo !== "") labeled++;
            labelDist.set(label, (labelDist.get(label) || 0) + 1);

            const f = extractFeatures(decoded);
            out.write([...FEATURE_NAMES.map((k) => f[k]), label].join(",") + "\n");
            written++;

            if (processed % 5000 === 0) {
                process.stdout.write(`\r  processed ${processed}/${denom}  (written: ${written})`);
            }
        }
        process.stdout.write(`\r  processed ${processed}/${denom}  (written: ${written})\n`);
        await new Promise((res) => out.end(res));

        console.log(`\nWrote ${written} rows, ${FEATURE_NAMES.length} features (${errors} decode errors).`);
        console.log("Label distribution:");
        for (const [k, v] of [...labelDist.entries()].sort((a, b) => b[1] - a[1])) {
            console.log(`  ${k.padEnd(12)} ${String(v).padStart(7)}`);
        }
    } finally {
        await client.close();
    }
}

main().catch((err) => { console.error(err); process.exit(1); });
