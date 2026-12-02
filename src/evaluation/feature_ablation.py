"""Run v1.1 leave-one-feature-out and source-test permutation evaluations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


MODEL_NAMES = {"logistic": "Logistic Regression", "forest": "Random Forest", "mlp": "MLP"}
SEEDS = (42, 123, 2026)


def build_model(model_key, seed):
    if model_key == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed
        ))
    if model_key == "forest":
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        )
    if model_key == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam", max_iter=300,
            early_stopping=False, n_iter_no_change=15, random_state=seed
        ))
    raise ValueError(f"Unknown model: {model_key}")


def select_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    den = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], den, out=np.zeros_like(den), where=den != 0)
    return float(thresholds[np.argmax(f1)])


def evaluate(scores, labels, threshold, weights):
    return {
        "ap": average_precision_score(labels, scores),
        "ap_weighted": average_precision_score(labels, scores, sample_weight=weights),
        "f1": f1_score(labels, scores >= threshold, zero_division=0),
    }


def permutation_rows(model, X, y, weights, features, row, baseline):
    rng = np.random.default_rng(2026 + row.seed + row.fold)
    records = []
    for feature in features:
        original = X[feature].to_numpy()
        candidate = X.copy()
        for repeat in range(1, 4):
            candidate[feature] = original[rng.permutation(len(X))]
            scores = model.predict_proba(candidate)[:, 1]
            ap = average_precision_score(y, scores)
            weighted_ap = average_precision_score(y, scores, sample_weight=weights)
            records.append(dict(
                source=row.source, target=row.target, fold=row.fold, seed=row.seed,
                feature=feature, repeat=repeat, baseline_ap=baseline["ap"],
                baseline_ap_weighted=baseline["ap_weighted"], permuted_ap=ap,
                permuted_ap_weighted=weighted_ap, drop_ap=baseline["ap"] - ap,
                drop_ap_weighted=baseline["ap_weighted"] - weighted_ap,
            ))
    return records


def run(root, model_key="logistic", analysis="lofo", resume=False):
    tables = root / "results" / "tables"
    manifest = json.loads((tables / "harmonization_manifest_v2.json").read_text(encoding="utf-8"))
    features = manifest["features"]
    labels = manifest["target"]
    names = {"CIC-IDS2017": "CIC", "UNSW-NB15": "UNSW"}
    data, splits, groups, weights = {}, {}, {}, {}
    for name, entry in manifest["datasets"].items():
        sample = root / entry["sample_file"].replace("\\", "/")
        if hashlib.sha256(sample.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unexpected harmonized sample: {sample}")
        data[name] = pd.read_csv(sample)
        groups[name], counts = pd.factorize(pd.MultiIndex.from_frame(data[name][features]))
        weights[name] = 1 / np.bincount(groups[name], minlength=len(counts))[groups[name]]
        with np.load(root / entry["splits_file"].replace("\\", "/")) as archive:
            splits[name] = {key: archive[key] for key in archive.files}

    predictions = root / "results" / "predictions" / "cross_dataset_v1_1"
    baseline = pd.read_csv(tables / "cross_dataset_baselines_v1_1.csv")
    model_name = MODEL_NAMES[model_key]
    runs = baseline.loc[baseline.model == model_name]
    expected = {(a, b, f, s) for a in names for b in names if a != b
                for f in range(1, 6) for s in SEEDS}
    assert len(runs) == len(expected)
    assert set(runs[["source", "target", "fold", "seed"]].itertuples(index=False, name=None)) == expected
    assert not runs.refit_full_train.any()

    checkpoint_dir = root / "data" / "processed" / "feature_audit"
    if resume:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        provenance = hashlib.sha256(Path(__file__).read_bytes())
        for entry in manifest["datasets"].values():
            provenance.update(entry["sha256"].encode())
            provenance.update((root / entry["splits_file"].replace("\\", "/")).read_bytes())
        provenance.update(runs.to_csv(index=False).encode())
        provenance.update(f"{np.__version__}|{pd.__version__}|{sklearn.__version__}|{analysis}|{model_key}".encode())
    results, permutations = [], []
    variants = (None,) if analysis == "permutation" else (None, *features)
    for row in runs.itertuples(index=False):
        src, tgt = data[row.source], data[row.target]
        outer_train = splits[row.source][f"train_{row.fold}"]
        source_test = splits[row.source][f"test_{row.fold}"]
        name = f"{names[row.source]}_to_{names[row.target]}_{model_name.replace(' ', '_')}_f{row.fold}_s{row.seed}"
        path = predictions / f"{name}.npz"
        if resume:
            key = provenance.copy()
            key.update(path.read_bytes())
            checkpoint = checkpoint_dir / f"{name}-{key.hexdigest()[:16]}.json"
            if checkpoint.is_file():
                try:
                    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    saved = None
                if saved is not None:
                    results.extend(saved["lofo"])
                    permutations.extend(saved["permutation"])
                    print(f"{name}: resumed", flush=True)
                    continue
        with np.load(path, allow_pickle=False) as archive:
            validation = archive["inner_val_idx"]
            np.testing.assert_array_equal(source_test, archive["source_test_idx"])
            np.testing.assert_array_equal(src[labels].iloc[validation], archive["inner_val_y_true"])
            np.testing.assert_array_equal(tgt[labels], archive["target_y_true"])
            archived_scores = {"intra": archive["source_test_score"], "cross": archive["target_score"]}
        train = outer_train[~np.isin(outer_train, validation)]
        assert len(train) == row.n_inner_train and len(validation) == row.n_inner_val
        assert np.isin(validation, outer_train).all()
        source_groups = groups[row.source]
        for first, second in ((train, validation), (outer_train, source_test)):
            assert not np.intersect1d(source_groups[first], source_groups[second]).size

        batch, permutation = [], []
        for removed in variants:
            columns = [feature for feature in features if feature != removed]
            model = build_model(model_key, row.seed)
            model.fit(src.iloc[train][columns], src[labels].iloc[train])
            scores = model.predict_proba(src.iloc[validation][columns])[:, 1]
            threshold = select_threshold(src[labels].iloc[validation], scores)
            for domain, frame, sample_weights in (
                ("intra", src.iloc[source_test], weights[row.source][source_test]),
                ("cross", tgt, weights[row.target]),
            ):
                scores = model.predict_proba(frame.loc[:, columns])[:, 1]
                measured = evaluate(scores, frame[labels], threshold, sample_weights)
                if removed is None:
                    # Tiny score changes can break AP ties across numerical backends.
                    np.testing.assert_allclose(scores, archived_scores[domain], rtol=0, atol=1e-8)
                    if analysis != "lofo" and domain == "intra":
                        permutation = permutation_rows(
                            model, frame[columns], frame[labels], sample_weights, features, row, measured
                        )
                if analysis != "permutation":
                    batch.append(dict(source=row.source, target=row.target, fold=row.fold, seed=row.seed,
                                      evaluation=domain, removed_feature=removed or "FULL",
                                      threshold=threshold, **measured,
                                      archived_ap=getattr(row, f"{domain}_pr_auc") if removed is None else np.nan,
                                      archived_f1=getattr(row, f"{domain}_f1") if removed is None else np.nan))
        if resume:
            checkpoint.write_text(json.dumps(dict(lofo=batch, permutation=permutation)), encoding="utf-8")
        results.extend(batch)
        permutations.extend(permutation)
        print(f"{row.source} to {row.target}, fold {row.fold}, seed {row.seed}: complete", flush=True)

    if analysis != "permutation":
        write_lofo(tables, model_key, results)
    if analysis != "lofo":
        write_permutations(tables, model_key, permutations)


def write_lofo(tables, model_key, results):
    records = pd.DataFrame(results)
    keys = ["source", "target", "evaluation"]
    measurements = ["ap", "ap_weighted", "f1"]
    paired = records.merge(
        records.loc[records.removed_feature == "FULL", keys + ["fold", "seed"] + measurements],
        on=keys + ["fold", "seed"], validate="many_to_one", suffixes=("", "_full"),
    )
    for metric in measurements:
        paired[f"delta_{metric}"] = paired[metric] - paired[f"{metric}_full"]
    summary = paired.groupby(keys + ["removed_feature"], as_index=False).agg(
        n=("ap", "size"), ap_mean=("ap", "mean"), ap_weighted_mean=("ap_weighted", "mean"),
        f1_mean=("f1", "mean"), delta_ap_mean=("delta_ap", "mean"),
        delta_ap_std=("delta_ap", "std"), delta_ap_weighted_mean=("delta_ap_weighted", "mean"),
        delta_f1_mean=("delta_f1", "mean"),
    )
    assert len(paired) == 360 and len(summary) == 24 and summary.n.eq(15).all()
    paired.to_csv(tables / f"feature_ablation_{model_key}_runs.csv", index=False, float_format="%.12g")
    summary.to_csv(tables / f"feature_ablation_{model_key}_summary.csv", index=False, float_format="%.12g")


def write_permutations(tables, model_key, results):
    records = pd.DataFrame(results)
    keys = ["source", "target", "fold", "seed", "feature"]
    assert len(records) == 450 and not records.duplicated(keys + ["repeat"]).any()
    per_run = records.groupby(keys, as_index=False)[["drop_ap", "drop_ap_weighted"]].mean()
    summary = per_run.groupby(["source", "target", "feature"], as_index=False).agg(
        n=("drop_ap", "size"), drop_ap_mean=("drop_ap", "mean"), drop_ap_std=("drop_ap", "std"),
        drop_ap_weighted_mean=("drop_ap_weighted", "mean"), drop_ap_weighted_std=("drop_ap_weighted", "std"),
    )
    assert len(summary) == 10 and summary.n.eq(15).all()
    records.to_csv(tables / f"feature_permutation_{model_key}_runs.csv", index=False, float_format="%.12g")
    summary.to_csv(tables / f"feature_permutation_{model_key}_summary.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("logistic", "forest"), default="logistic")
    parser.add_argument("--analysis", choices=("lofo", "permutation", "both"), default="lofo")
    parser.add_argument("--resume", action="store_true", help="Save and reuse run-level checkpoints.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(Path(__file__).resolve().parents[2], args.model, args.analysis, args.resume)
