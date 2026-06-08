// Pure-JS evaluator for the exported LightGBM model (model.json).
// A gradient-boosted multiclass model = sum each class's tree leaf values, then
// softmax. Verified bit-for-bit against scikit predict_proba (export_model.py).

let MODEL = null;

export async function loadModel(url = "./model.json") {
    MODEL = await fetch(url).then((r) => {
        if (!r.ok) throw new Error(`Failed to load ${url}: ${r.status}`);
        return r.json();
    });
    return MODEL;
}

// Allow injecting an already-parsed model (used by the Node parity test).
export function setModel(m) { MODEL = m; }

function walk(tree, x) {
    const { f, t, l, r, v } = tree;
    let i = 0;
    while (f[i] !== -1) i = x[f[i]] <= t[i] ? l[i] : r[i];
    return v[i];
}

// featObj: a flat {name: value} object (raw + engineered features).
// Returns [{code, name, prob}, ...] sorted by probability descending.
export function predict(featObj) {
    if (!MODEL) throw new Error("Model not loaded — call loadModel() first.");
    const { features, trees, n_class, classes, mode_names } = MODEL;

    const x = features.map((name) => {
        const val = featObj[name];
        return typeof val === "number" ? val : 0;
    });

    const raw = new Array(n_class).fill(0);
    for (let ti = 0; ti < trees.length; ti++) {
        raw[ti % n_class] += walk(trees[ti], x);
    }

    const max = Math.max(...raw);
    const exps = raw.map((r) => Math.exp(r - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);

    return classes
        .map((code, i) => ({ code, name: mode_names[code], prob: probs[i] }))
        .sort((a, b) => b.prob - a.prob);
}
