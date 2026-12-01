"""Run the v1.1 leave-one-feature-out experiment for logistic regression."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def evaluate(scores, labels, threshold, weights):
    return {
        "ap": average_precision_score(labels, scores),
        "ap_weighted": average_precision_score(labels, scores, sample_weight=weights),
        "f1": f1_score(labels, scores >= threshold, zero_division=0),
    }


def run(root):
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
    runs = baseline.loc[baseline.model == "Logistic Regression"]
    expected = {(a, b, f, s) for a in names for b in names if a != b
                for f in range(1, 6) for s in (42, 123, 2026)}
    assert len(runs) == len(expected)
    assert set(runs[["source", "target", "fold", "seed"]].itertuples(index=False, name=None)) == expected
    assert not runs.refit_full_train.any()

    results = []
    for row in runs.itertuples(index=False):
        src, tgt = data[row.source], data[row.target]
        outer_train = splits[row.source][f"train_{row.fold}"]
        source_test = splits[row.source][f"test_{row.fold}"]
        path = predictions / f"{names[row.source]}_to_{names[row.target]}_Logistic_Regression_f{row.fold}_s{row.seed}.npz"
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

        for removed in (None, *features):
            columns = [feature for feature in features if feature != removed]
            model = make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=row.seed
            ))
            model.fit(src.iloc[train][columns], src[labels].iloc[train])
            scores = model.predict_proba(src.iloc[validation][columns])[:, 1]
            precision, recall, thresholds = precision_recall_curve(src[labels].iloc[validation], scores)
            den = precision[:-1] + recall[:-1]
            f1 = np.divide(2 * precision[:-1] * recall[:-1], den, out=np.zeros_like(den), where=den != 0)
            threshold = thresholds[np.argmax(f1)]
            for domain, frame, sample_weights in (
                ("intra", src.iloc[source_test], weights[row.source][source_test]),
                ("cross", tgt, weights[row.target]),
            ):
                scores = model.predict_proba(frame.loc[:, columns])[:, 1]
                measured = evaluate(scores, frame[labels], threshold, sample_weights)
                if removed is None:
                    # Tiny score changes can break AP ties across numerical backends.
                    np.testing.assert_allclose(scores, archived_scores[domain], rtol=0, atol=1e-8)
                results.append(dict(source=row.source, target=row.target, fold=row.fold, seed=row.seed,
                                    evaluation=domain, removed_feature=removed or "FULL",
                                    threshold=threshold, **measured,
                                    archived_ap=getattr(row, f"{domain}_pr_auc") if removed is None else np.nan,
                                    archived_f1=getattr(row, f"{domain}_f1") if removed is None else np.nan))
        print(f"{row.source} to {row.target}, fold {row.fold}, seed {row.seed}: complete", flush=True)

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
    paired.to_csv(tables / "feature_ablation_logistic_runs.csv", index=False, float_format="%.12g")
    summary.to_csv(tables / "feature_ablation_logistic_summary.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path(__file__).resolve().parents[2])
