#!/usr/bin/env python3
"""Select one fixed K/V codebook pairing per model using calibration NLL only."""
import argparse
import json
import math
from pathlib import Path

CALIBRATION_SPLITS = {
    "wiki_train_ho": ("wiki", "train", 4),
    "c4_train": ("c4", "train", 0),
    "wiki_val8": ("wiki", "validation", 0),
}

def select_pairings(data, source="wiki_train_ho", expanded=False):
    if source not in CALIBRATION_SPLITS:
        raise ValueError("Selection requires a designated calibration set")
    books = ["EP2", "e0.82_a3"] + (["e0.82_a0"] if expanded else [])
    candidates = [f"K:{k}|V:{v}" for k in ["EP2", "e0.82_a3"] for v in ["EP2", "e0.82_a3"]]
    if expanded:
        candidates += [f"K:{k}|V:{v}" for k, v in [
            ("EP2", "e0.82_a0"), ("e0.82_a0", "e0.82_a0"), ("e0.82_a0", "EP2"),
            ("e0.82_a3", "e0.82_a0"), ("e0.82_a0", "e0.82_a3")]]
    rows = data.get("previous_ppl", []) + data["ppl"]
    idx = {}
    for r in rows:
        if r["set"] == source and r["role"] == "KV":
            if (r["domain"], r["split"], r["offset"]) != CALIBRATION_SPLITS[source]:
                raise ValueError("Unexpected calibration split")
            key = (r["model"], r["method"], r["R"])
            if key in idx:
                raise ValueError(f"Duplicate calibration result: {key}")
            idx[key] = r
    result = {}
    for m in sorted({k[0] for k in idx}):
        scores = {}
        for p in candidates:
            vals = []
            for R in (0, 128):
                if (m, p, R) not in idx:
                    raise ValueError(f"Missing calibration result: {(m, p, R)}")
                vals.append(float(idx[(m, p, R)]["nll"]))
            score = sum(vals) / 2
            if not math.isfinite(score):
                raise ValueError("Non-finite calibration loss")
            scores[p] = score
        chosen = min(candidates, key=scores.get)
        result[m] = {"selected": chosen, "scores": scores}
    return result

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--source", default="wiki_train_ho", choices=sorted(CALIBRATION_SPLITS))
    ap.add_argument("--expanded", action="store_true")
    a = ap.parse_args()
    print(json.dumps(select_pairings(json.loads(a.input.read_text()), a.source, a.expanded), indent=2))
