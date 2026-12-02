"""Recover capture times for the archived v2 samples and evaluate forward in time."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_score, recall_score,
)
from threadpoolctl import threadpool_limits

from feature_ablation import MODEL_NAMES, SEEDS, build_model, evaluate, select_threshold


CHUNK_SIZE = 100_000
CIC_RENAME = {
    "Flow Duration": "flow_duration_s",
    "Total Fwd Packets": "fwd_packets",
    "Total Backward Packets": "bwd_packets",
    "Total Length of Fwd Packets": "fwd_bytes",
    "Total Length of Bwd Packets": "bwd_bytes",
    "Label": "label",
}
CIC_DAY = {day: i for i, day in enumerate(
    ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"), 3
)}
UNSW_RENAME = {
    6: "flow_duration_s", 7: "fwd_bytes", 8: "bwd_bytes", 16: "fwd_packets",
    17: "bwd_packets", 28: "start", 29: "end", 48: "label",
}
PHASES = ("train", "validation", "test")


def cic_chunks(raw):
    paths = sorted(p for p in raw.rglob("*.csv") if "CIC-IDS2017" in str(p))
    if len(paths) != 8:
        raise ValueError(f"Expected eight CIC source CSV files, found {len(paths)}")
    for path in paths:
        day = CIC_DAY[path.name.split("-", 1)[0]]
        for chunk in pd.read_csv(
            path, chunksize=CHUNK_SIZE, low_memory=False,
            usecols=lambda column: column.strip() in CIC_RENAME,
        ):
            chunk.columns = chunk.columns.str.strip()
            yield chunk.rename(columns=CIC_RENAME).assign(start=day, end=day)


def unsw_chunks(raw):
    expected = {f"UNSW-NB15_{i}.csv" for i in range(1, 5)}
    paths = sorted(p for p in raw.rglob("UNSW-NB15_*.csv") if p.name in expected)
    if len(paths) != 4 or {p.name for p in paths} != expected:
        raise ValueError("Expected one copy of each of the four UNSW source CSV files")
    for path in paths:
        for chunk in pd.read_csv(
            path, header=None, chunksize=CHUNK_SIZE, low_memory=False, usecols=list(UNSW_RENAME),
        ):
            yield chunk.rename(columns=UNSW_RENAME)


def sample_with_time(root, name, manifest):
    entry = manifest["datasets"][name]
    raw = root / "data" / "raw"
    chunks = cic_chunks(raw) if name == "CIC-IDS2017" else unsw_chunks(raw)
    rng = np.random.default_rng(manifest["random_state"])
    size = manifest["sample_size"]
    reservoir = pd.DataFrame()
    for chunk in chunks:
        if chunk.empty:
            continue
        reservoir = pd.concat([
            reservoir, chunk.assign(_random_key=rng.random(len(chunk)))
        ], ignore_index=True)
        if len(reservoir) > size:
            reservoir = reservoir.nsmallest(size, "_random_key").reset_index(drop=True)

    features, target = manifest["features"], manifest["target"]
    if name == "CIC-IDS2017":
        reservoir["flow_duration_s"] = (
            pd.to_numeric(reservoir["flow_duration_s"], errors="raise") / 1_000_000
        ).clip(lower=0)
        reservoir[target] = reservoir["label"].astype(str).str.strip().str.upper().ne("BENIGN").astype(int)
    else:
        reservoir[target] = pd.to_numeric(reservoir["label"], errors="raise").astype(int)
    reservoir[features] = reservoir[features].apply(pd.to_numeric, errors="raise")

    sample_path = root / entry["sample_file"].replace("\\", "/")
    if hashlib.sha256(sample_path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Unexpected harmonized sample: {sample_path}")
    archived = pd.read_csv(sample_path)
    # Every reconstructed row must match in archive order. A tiny tolerance
    # only allows for decimals parsed differently across pandas versions.
    np.testing.assert_allclose(archived[features], reservoir[features], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(archived[target], reservoir[target])
    start = pd.to_numeric(reservoir["start"], errors="coerce").to_numpy()
    end = pd.to_numeric(reservoir["end"], errors="coerce").to_numpy()
    return archived, start, end


def date_text(name, value):
    if name == "CIC-IDS2017":
        return f"2017-07-{int(value):02d}"
    return pd.to_datetime(value, unit="s", utc=True).isoformat()


def chronological_split(name, X, y, start, end):
    valid = np.isfinite(start) & np.isfinite(end) & (start > 0) & (end >= start)
    if not valid.any():
        raise ValueError(f"{name}: no usable timestamps")
    if name == "CIC-IDS2017":
        # Monday and Tuesday train, Wednesday validation, Thursday and Friday test.
        cutoffs = (5, 6)
    else:
        # Keep equal start timestamps together. Cutoffs depend on time only.
        cutoffs = np.quantile(start[valid], [0.6, 0.8], method="inverted_cdf")
    start_phase = np.searchsorted(cutoffs, start, side="right")
    end_phase = np.searchsorted(cutoffs, end, side="right")
    contained = valid & (start_phase == end_phase)
    groups, _ = pd.factorize(pd.MultiIndex.from_frame(X))
    seen = np.zeros(groups.max() + 1, dtype=bool)
    phases, audit = {}, []
    for i, phase in enumerate(PHASES):
        candidates = np.flatnonzero(contained & (start_phase == i))
        kept = candidates[~seen[groups[candidates]]]
        # Retaining a group in its first usable phase leaves earlier training
        # choices independent of later outcomes.
        seen[groups[kept]] = True
        if len(np.unique(y[kept])) != 2:
            raise ValueError(f"{name}: {phase} does not contain both classes after grouping")
        phases[phase] = kept
        audit.append(dict(
            dataset=name, phase=phase, candidate_rows=len(candidates), kept_rows=len(kept),
            removed_previously_seen=len(candidates) - len(kept),
            benign_rows=int(np.count_nonzero(y[kept] == 0)), attack_rows=int(np.count_nonzero(y[kept] == 1)),
            prevalence=float(y[kept].mean()), groups=len(np.unique(groups[kept])),
            first_start=date_text(name, start[kept].min()), last_end=date_text(name, end[kept].max()),
            validation_cutoff=date_text(name, cutoffs[0]), test_cutoff=date_text(name, cutoffs[1]),
            invalid_time_rows=int(np.count_nonzero(~valid)),
            crossing_boundary_rows=int(np.count_nonzero(valid & ~contained)),
        ))
    for earlier, later in combinations(phases.values(), 2):
        assert not np.intersect1d(groups[earlier], groups[later]).size
        assert end[earlier].max() < start[later].min()
    return phases, audit


def run(root, audit_only=False):
    tables = root / "results" / "tables"
    manifest = json.loads((tables / "harmonization_manifest_v2.json").read_text(encoding="utf-8"))
    audits, data, saved_indices = [], {}, {}
    for name in manifest["datasets"]:
        sample, start, end = sample_with_time(root, name, manifest)
        X = sample[manifest["features"]]
        y = sample[manifest["target"]].to_numpy()
        phases, audit = chronological_split(name, X, y, start, end)
        audits.extend(audit)
        data[name] = (X, y, phases)
        for phase, indices in phases.items():
            saved_indices[f"{name}_{phase}"] = indices
        print(f"{name}: matched all v2 rows and checked chronological partitions", flush=True)
    pd.DataFrame(audits).to_csv(tables / "temporal_splits_audit.csv", index=False, float_format="%.12g")
    np.savez_compressed(tables / "temporal_group_splits_v2.npz", **saved_indices)
    if audit_only:
        return

    results = []
    for name, (X, y, phases) in data.items():
        train, validation, test = (phases[phase] for phase in PHASES)
        test_groups, _ = pd.factorize(pd.MultiIndex.from_frame(X.iloc[test]))
        weights = 1.0 / np.bincount(test_groups)[test_groups]
        for key, model_name in MODEL_NAMES.items():
            for seed in SEEDS:
                model = build_model(key, seed)
                model.fit(X.iloc[train], y[train])
                threshold = select_threshold(y[validation], model.predict_proba(X.iloc[validation])[:, 1])
                scores = model.predict_proba(X.iloc[test])[:, 1]
                pred = scores >= threshold
                tn, fp, fn, tp = confusion_matrix(y[test], pred, labels=[0, 1]).ravel()
                results.append(dict(
                    dataset=name, model=model_name, seed=seed, threshold=threshold,
                    n_train=len(train), n_validation=len(validation), n_test=len(test),
                    test_prevalence=float(y[test].mean()), tn=tn, fp=fp, fn=fn, tp=tp,
                    accuracy=accuracy_score(y[test], pred),
                    balanced_accuracy=balanced_accuracy_score(y[test], pred),
                    precision=precision_score(y[test], pred, zero_division=0),
                    recall=recall_score(y[test], pred, zero_division=0),
                    alert_rate=float(pred.mean()), **evaluate(scores, y[test], threshold, weights),
                ))
                print(f"{name}, {model_name}, seed {seed}: complete", flush=True)
    records = pd.DataFrame(results)
    metrics = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "ap", "ap_weighted", "alert_rate"]
    keys = ["dataset", "model"]
    assert len(records) == 18 and not records.duplicated(keys + ["seed"]).any()
    summary = records.groupby(keys, as_index=False).agg(
        n=("seed", "size"),
        test_prevalence=("test_prevalence", "first"),
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
    )
    assert len(summary) == 6 and summary.n.eq(3).all()
    records.to_csv(tables / "temporal_evaluation_runs.csv", index=False, float_format="%.12g")
    summary.to_csv(tables / "temporal_evaluation_summary.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="Recover and validate splits without fitting models.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(Path(__file__).resolve().parents[2], args.audit_only)
