"""Offline diagnostics and a fixed, leakage-controlled small-model comparison."""

import csv
import hashlib
import importlib.metadata
import json
import pickle
import platform
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .model import BINARY_METHODS, load_trials, make_classifier, split_trials
from .signal import DIRECTION_LABELS, LABELS, bandpass_windows, quality_error, timing_error


def trial_group(row):
    """Keep the original randomized cue block together, including rejected gaps."""
    path = Path(row[4])
    with np.load(path, allow_pickle=False) as trial:
        if "block_index" in trial:
            block = int(trial["block_index"])
        else:
            match = re.match(r"trial_(\d+)_", path.name)
            if not match:
                raise ValueError(f"No cue-block index in {path}; use collector trial filenames")
            block = int(match[1]) // len(LABELS)
    if block < 0:
        raise ValueError(f"Invalid cue-block index in {path}")
    return f"{row[2]}:{block}"


def grouped_splits(rows, folds=5, seed=149):
    if folds < 2:
        raise ValueError("Use at least two CV folds")
    y = np.asarray([r[1] for r in rows])
    groups = np.asarray([trial_group(r) for r in rows])
    if any(np.count_nonzero(y == label) < folds for label in DIRECTION_LABELS):
        raise ValueError("Need at least --folds accepted trials of each direction")
    if len(set(groups)) < folds:
        raise ValueError("Not enough distinct cue blocks for the requested folds")
    splits = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y, groups))
    for train, test in splits:
        if not all(set(DIRECTION_LABELS).issubset(y[idx]) for idx in (train, test)):
            raise ValueError("A grouped fold lacks a direction; collect more data or reduce --folds")
        assert not set(groups[train]) & set(groups[test])
    return splits, groups


def prediction_metrics(truth, probabilities, threshold=0.8):
    truth = np.asarray(truth)
    predictions = np.asarray(DIRECTION_LABELS)[probabilities.argmax(axis=1)]
    directions, rest = np.isin(truth, DIRECTION_LABELS), truth == "rest"
    confident = probabilities.max(axis=1) >= threshold
    selected_directions = confident & directions
    return dict(
        direction_trials=int(directions.sum()), rest_trials=int(rest.sum()),
        accuracy=float(np.mean(predictions[directions] == truth[directions])),
        balanced_accuracy=float(balanced_accuracy_score(truth[directions], predictions[directions])),
        confusion_matrix=confusion_matrix(truth[directions], predictions[directions],
                                         labels=DIRECTION_LABELS).tolist(),
        direction_recall={label: float(np.mean(predictions[truth == label] == label))
                          for label in DIRECTION_LABELS},
        direction_candidate_window_coverage=float(confident[directions].mean()),
        candidate_direction_window_accuracy=(float(np.mean(predictions[selected_directions] == truth[selected_directions]))
                                             if selected_directions.any() else None),
        rest_false_candidate_window_rate=float(confident[rest].mean()) if rest.any() else None,
    )


def cross_validate(rows, splits, fs, threshold=0.8, labels=None):
    """Identical folds/quality pool for all models; fit every transform per fold."""
    X = np.stack([r[0] for r in rows])
    y = np.asarray(labels if labels is not None else [r[1] for r in rows])
    results = {}
    for method in BINARY_METHODS:
        probabilities = np.full((len(rows), 2), np.nan)
        fold_scores = []
        for train, test in splits:
            fit = train[np.isin(y[train], DIRECTION_LABELS)]
            model = make_classifier(method, fs)
            model.fit(X[fit], y[fit])
            order = [list(model.classes_).index(label) for label in DIRECTION_LABELS]
            probabilities[test] = model.predict_proba(X[test])[:, order]
            fold_scores.append(prediction_metrics(y[test], probabilities[test], threshold)["balanced_accuracy"])
        if not np.isfinite(probabilities).all():
            raise ValueError("Cross-validation did not score every trial exactly once")
        results[method] = dict(**prediction_metrics(y, probabilities, threshold),
                               fold_balanced_accuracy=fold_scores,
                               oof_probabilities=probabilities.tolist())
    return results


def selection_permutation_test(rows, splits, groups, fs, observed, permutations, seed, threshold):
    """Re-run the entire model comparison after within-block direction swaps.

    The null statistic is the best of all three models, so selecting a winner
    from three pipelines is included in the test. REST stays REST. Blocks with
    only one accepted direction cannot exchange labels and stay fixed.
    """
    if permutations < 1:
        raise ValueError("Use at least one permutation")
    y = np.asarray([r[1] for r in rows])
    exchange = [np.flatnonzero((groups == group) & np.isin(y, DIRECTION_LABELS))
                for group in sorted(set(groups))]
    exchange = [idx for idx in exchange if len(set(y[idx])) > 1]
    if not exchange:
        raise ValueError("No complete accepted left/right cue blocks for a permutation test")
    rng, null = np.random.default_rng(seed), []
    for i in range(permutations):
        shuffled = y.copy()
        for idx in exchange:
            shuffled[idx] = rng.permutation(y[idx])
        scores = cross_validate(rows, splits, fs, threshold, labels=shuffled)
        null.append(max(score["balanced_accuracy"] for score in scores.values()))
        if (i + 1) % 10 == 0 or i + 1 == permutations:
            print(f"Permutation comparison: {i + 1}/{permutations}", flush=True)
    return dict(permutations=permutations, exchangeable_blocks=len(exchange),
                statistic="maximum pooled out-of-fold balanced accuracy across three models",
                scheme="shuffle accepted direction labels within original cue blocks; keep rest fixed",
                observed_best_balanced_accuracy=observed,
                p_value=float((1 + np.count_nonzero(np.asarray(null) >= observed - 1e-12)) / (permutations + 1)),
                null_mean=float(np.mean(null)), null_95th_percentile=float(np.quantile(null, .95)),
                null_best_scores=null)


def _band_powers(x, fs):
    filtered = bandpass_windows(x[None], fs)[0]
    freqs, psd = welch(filtered, fs=fs, nperseg=min(x.shape[-1], round(2 * fs)))
    df = freqs[1] - freqs[0]
    powers = [psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) * df
              for lo, hi in ((8, 12), (16, 30))]
    return filtered.std(axis=-1), powers


def summarize_recording(directory, rows, metadata, max_ptp_uv):
    """Describe all files; use only accepted trials in class summaries."""
    accepted = {r[4] for r in rows}
    records, baselines = [], []
    for path in sorted(Path(directory).rglob("*.npz")):
        with np.load(path, allow_pickle=False) as trial:
            x, label = trial["samples_uv"], str(trial["label"])
            record = dict(file=str(path), label=label, accepted=str(path) in accepted,
                          reason=(quality_error(x, max_ptp_uv) or timing_error(trial["timestamps"], metadata["fs"]) or ""))
            if len(trial["timestamps"]) != x.shape[-1]:
                record["reason"] = "timestamp count differs from sample count"
            finite = x.ndim == 2 and x.shape[-1] >= 32 and np.isfinite(x).all()
            std, powers = _band_powers(x, metadata["fs"]) if finite else (None, None)
            baseline_powers = None
            if "baseline_samples_uv" in trial:
                bx, bts = trial["baseline_samples_uv"], trial["baseline_timestamps"]
                baseline_error = quality_error(bx, max_ptp_uv) or timing_error(bts, metadata["fs"])
                if bx.ndim != 2 or bx.shape[0] != x.shape[0] or len(bts) != bx.shape[-1]:
                    baseline_error = "baseline shape/timestamp mismatch"
                if len(bts) == 0 or "cue_lsl_time" not in trial or bts[-1] >= float(trial["cue_lsl_time"]):
                    baseline_error = "baseline does not precede cue"
                record["baseline_reason"] = baseline_error or ""
                if not baseline_error and record["accepted"]:
                    _, baseline_powers = _band_powers(bx, metadata["fs"])
                    baselines.append(label)
            else:
                record["baseline_reason"] = "not recorded"
            for c, (channel, name) in enumerate(zip(metadata["channels"], metadata["channel_names"])):
                prefix = f"CH{channel}_{name}"
                record[f"{prefix}_ptp_uv"] = float(np.ptp(x[c])) if finite else None
                record[f"{prefix}_std_7_30_uv"] = float(std[c]) if finite else None
                for b, band in enumerate(("mu_8_12", "beta_16_30")):
                    record[f"{prefix}_{band}_power_uv2"] = float(powers[b][c]) if finite else None
                    record[f"{prefix}_{band}_baseline_change_pct"] = (
                        float(100 * (powers[b][c] / max(baseline_powers[b][c], 1e-12) - 1))
                        if baseline_powers is not None else None)
            records.append(record)
    by_class = {}
    for label in LABELS:
        band = [r for r in records if r["accepted"] and r["label"] == label]
        by_class[label] = dict(accepted=len(band), median_band_std_uv=[
            float(np.median([r[f"CH{c}_{n}_std_7_30_uv"] for r in band])) if band else None
            for c, n in zip(metadata["channels"], metadata["channel_names"])])
    summary = dict(recorded=len(records), accepted=len(rows), rejected=len(records) - len(rows),
                   recorded_by_class=dict(Counter(r["label"] for r in records)),
                   by_class=by_class, usable_precue_baselines_by_class=dict(Counter(baselines)))
    return summary, records


def _write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _plot_signals(plt, output, rows, metadata, records, suffix):
    names, channels, fs = metadata["channel_names"], metadata["channels"], metadata["fs"]
    colors = dict(left="#2563eb", right="#dc2626", rest="#737373")
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 3 * len(names)), squeeze=False)
    for c, (ch, name) in enumerate(zip(channels, names)):
        for label in LABELS:
            idx = [i for i, r in enumerate(records) if r["label"] == label]
            for col, field in enumerate((f"CH{ch}_{name}_ptp_uv", f"CH{ch}_{name}_std_7_30_uv")):
                axes[c, col].scatter(idx, [records[i][field] for i in idx], s=17,
                                     color=colors[label], label=label, alpha=.75)
        bad = [i for i, r in enumerate(records) if not r["accepted"]]
        axes[c, 0].scatter(bad, [records[i][f"CH{ch}_{name}_ptp_uv"] for i in bad],
                           marker="x", c="black", s=35, label="rejected")
        axes[c, 0].set(title=f"{name}: input peak-to-peak", ylabel="µV")
        axes[c, 1].set(title=f"{name}: 7–30 Hz standard deviation", ylabel="µV", yscale="log")
        for ax in axes[c]:
            ax.set_xlabel("Recorded trial index")
            ax.grid(alpha=.2)
    axes[0, 0].legend(ncols=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / f"quality_{suffix}.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(len(names), 1, figsize=(10, 3 * len(names)), squeeze=False)
    for label in LABELS:
        values = [r[0] for r in rows if r[1] == label]
        if not values:
            continue
        freqs, psd = welch(np.stack(values), fs=fs, nperseg=min(values[0].shape[-1], round(2 * fs)))
        for c, ax in enumerate(axes[:, 0]):
            low, med, high = np.percentile(psd[:, c], [25, 50, 75], axis=0)
            ax.semilogy(freqs, med, color=colors[label], label=label)
            ax.fill_between(freqs, low, high, color=colors[label], alpha=.12)
            ax.set(xlim=(5, 45), xlabel="Hz", ylabel="µV²/Hz", title=f"{names[c]}: received-voltage spectra (median/IQR)")
            ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / f"spectra_{suffix}.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, len(names), figsize=(6 * len(names), 7), squeeze=False)
    for row, label in enumerate(LABELS):
        values = [r for r in rows if r[1] == label]
        if not values:
            continue
        # A reproducible middle-amplitude example, not the prettiest trial.
        values.sort(key=lambda r: np.max(np.ptp(r[0], axis=-1)))
        trial = values[len(values) // 2]
        for c, ax in enumerate(axes[row]):
            ax.plot(np.arange(trial[0].shape[-1]) / fs, trial[0][c] - trial[0][c].mean(), lw=.7, color=colors[label])
            ax.set(title=f"{label.upper()}, {names[c]}: {Path(trial[4]).name}", xlabel="Seconds", ylabel="µV (demeaned)")
    fig.tight_layout()
    fig.savefig(output / f"traces_{suffix}.png", dpi=160)
    plt.close(fig)


def _plot_comparison(plt, output, results, permutation, training, audit, metadata):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    methods = list(results)
    axes[0].bar(methods, [results[m]["balanced_accuracy"] for m in methods], color="#2563eb", alpha=.8)
    for i, method in enumerate(methods):
        axes[0].scatter([i] * len(results[method]["fold_balanced_accuracy"]),
                        results[method]["fold_balanced_accuracy"], c="black", s=20)
    axes[0].axhline(.5, color="gray", linestyle="--")
    axes[0].set(ylim=(0, 1), ylabel="Balanced accuracy", title="Training-only grouped CV; dots are folds")
    axes[1].hist(permutation["null_best_scores"], bins=15, color="#94a3b8", edgecolor="white")
    axes[1].axvline(permutation["observed_best_balanced_accuracy"], color="#dc2626", label="observed best")
    axes[1].set(xlim=(0, 1), xlabel="Best of three models: balanced accuracy", ylabel="Permutations",
                title=f"Selection-adjusted label null; p={permutation['p_value']:.3f}")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, color in zip(LABELS, ("#2563eb", "#dc2626", "#737373")):
        for records, marker, name in ((training, "o", "training"), (audit or [], "x", "historical audit")):
            valid = [r for r in records if r["accepted"] and r["label"] == label]
            for ax, band in zip(axes, ("mu_8_12", "beta_16_30")):
                keys = [f"CH{c}_{n}_{band}_power_uv2" for c, n in zip(metadata["channels"][:2], metadata["channel_names"][:2])]
                ax.scatter([r[keys[0]] for r in valid], [r[keys[1]] for r in valid],
                           marker=marker, color=color, alpha=.65, label=f"{label}, {name}")
                ax.set(xscale="log", yscale="log", xlabel=f"{metadata['channel_names'][0]} power (µV²)",
                       ylabel=f"{metadata['channel_names'][1]} power (µV²)", title=band.replace("_", " "))
                ax.grid(alpha=.2)
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=7))
            axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.set_minor_formatter(NullFormatter())
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "feature_separation.png", dpi=160)
    plt.close(fig)


def _write_report(output, report):
    lines = ["# EEG signal and model comparison", "",
             "Exploratory offline analysis. Model selection uses training-only grouped CV. The historical audit recording is not a new blind test.", "",
             f"Training directory: `{report['data']}`. Channels: {report['metadata']['channel_names']}.", "",
             "## Data screening", "", "| Recording | Saved | Accepted | Rejected |", "| --- | ---: | ---: | ---: |"]
    for name, summary in report["recordings"].items():
        lines.append(f"| {name} | {summary['recorded']} | {summary['accepted']} | {summary['rejected']} |")
    names = report["metadata"]["channel_names"]
    lines += ["", "Median 7–30 Hz standard deviation among accepted trials (µV):", "",
              "| Recording / task | " + " | ".join(names) + " |",
              "| --- | " + " | ".join(["---:"] * len(names)) + " |"]
    for name, summary in report["recordings"].items():
        for label, metrics in summary["by_class"].items():
            values = ["n/a" if x is None else f"{x:.2f}" for x in metrics["median_band_std_uv"]]
            lines.append(f"| {name} / {label} | " + " | ".join(values) + " |")
    lines += ["", "## Identical-fold binary comparison", "",
              "LEFT/RIGHT are learned classes; REST is an idle control. Scores below are out-of-fold window results, not complete selection performance.", "",
              f"| Method | Balanced accuracy | LEFT recall | RIGHT recall | Direction coverage at {report['score_threshold']:g} | REST false candidates at {report['score_threshold']:g} |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, metrics in report["cross_validation"].items():
        fmt = lambda x: "n/a" if x is None else f"{100*x:.1f}%"
        lines.append(f"| {name} | {fmt(metrics['balanced_accuracy'])} | {fmt(metrics['direction_recall']['left'])} | {fmt(metrics['direction_recall']['right'])} | {fmt(metrics['direction_candidate_window_coverage'])} | {fmt(metrics['rest_false_candidate_window_rate'])} |")
    p = report["permutation_test"]["p_value"]
    lines += ["", f"Selected by pooled training CV: **{report['selected_method']}** (ties follow the fixed method order).",
              f"Selection-adjusted permutation p-value: **{p:.3f}** using {report['permutation_test']['permutations']} within-block permutations.",
              "The maximum over all three models is recomputed under every permutation. This tests the fixed comparison on this screened training pool; it does not establish performance on a new recording.", ""]
    if report.get("audit"):
        m = report["audit"]["metrics"]
        lines += ["## Previously inspected recording audit", "",
                  f"The CV-selected model scored **{100*m['balanced_accuracy']:.1f}% balanced accuracy** on {m['direction_trials']} direction trials.",
                  f"Confusion matrix (actual rows, predicted columns, LEFT then RIGHT): `{m['confusion_matrix']}`.",
                  "No other model was selected using this recording. Do not use this known recording repeatedly to tune the winner.", ""]
    baseline_count = sum(report["recordings"]["training"]["usable_precue_baselines_by_class"].values())
    lines += ["## Interpretation and next recording", "",
              "A numerical CV winner is not automatically a useful decoder. Require prospective recording evaluation, both direction recalls, candidate coverage, idle false activations, and complete-selection latency before robot dispatch.",
              f"Usable pre-cue baselines in the training recording: **{baseline_count}**. Old files without these samples cannot provide trial-specific pre-cue ERD estimates.",
              "Next collection should retain a two-second pre-cue baseline, keep GUI/filter/contact/task settings consistent, and use short runs with breaks. Baseline fields are diagnostic; these three classifiers still use imagery windows alone.", "",
              "## Artifacts", "",
              "- [Machine-readable results](results.json)",
              "- [Per-trial/channel measurements](training_trials.csv)",
              "- [Model comparison and label null](model_comparison.png)",
              "- [Motor-band feature distributions](feature_separation.png)",
              "- [Input quality over time](quality_training.png)",
              "- [Class spectra](spectra_training.png)",
              "- [Representative trial traces](traces_training.png)",
              "- `selected_model.pkl`: fitted on accepted training direction trials only; exploratory, not approved for robot dispatch.", "",
              "## Reproducibility and limits", "",
              "`results.json` lists package versions, folds, file checksums, selected parameters, all out-of-fold scores, and permutation results. All spatial filters/scalers/classifiers are fitted inside each training fold. Each cue block stays wholly within one fold. The method set, bands, and score threshold are fixed rather than searched on the audit recording.",
              "Amplitude screening does not prove physiological signal validity. PSD/feature differences can also reflect contact, reference, motion, or other artifacts. Post-cue-only files do not support continuous time-frequency maps across cue onset.", ""]
    (output / "report.md").write_text("\n".join(lines))


def analyze_recording(directory, output, audit_session=None, folds=5, permutations=99,
                      seed=149, max_ptp_uv=250.0, threshold=0.8):
    if not 0.5 < threshold <= 1:
        raise ValueError("threshold must be in (0.5, 1]")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Report directory contains files; choose a new --output")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install analysis dependencies: python -m pip install -r requirements-eeg-analysis.txt") from exc
    rows, metadata, rejected = load_trials(directory, max_ptp_uv)
    if len({r[3] for r in rows}) != len(rows):
        raise ValueError("Duplicate EEG trials in training data")
    splits, groups = grouped_splits(rows, folds, seed)
    print(f"Analyzing {len(rows)} accepted trials; {len(rejected)} rejected. Comparing three binary pipelines.", flush=True)
    with threadpool_limits(limits=1):
        results = cross_validate(rows, splits, metadata["fs"], threshold)
        selected = max(BINARY_METHODS, key=lambda method: results[method]["balanced_accuracy"])
        permutation = selection_permutation_test(rows, splits, groups, metadata["fs"],
                                                results[selected]["balanced_accuracy"], permutations, seed, threshold)
        fit_rows = [r for r in rows if r[1] in DIRECTION_LABELS]
        classifier = make_classifier(selected, metadata["fs"])
        classifier.fit(np.stack([r[0] for r in fit_rows]), [r[1] for r in fit_rows])
    summary, records = summarize_recording(directory, rows, metadata, max_ptp_uv)
    report = dict(data=str(directory), metadata=metadata, selected_method=selected,
                  evaluation="grouped training-only model comparison; any supplied audit is retrospective",
                  score_threshold=threshold, seed=seed, recordings=dict(training=summary),
                  cross_validation=results, permutation_test=permutation,
                  pipeline_parameters={method: [dict(estimator=type(step).__name__,
                                                       parameters=step.get_params(deep=False))
                                                for _, step in make_classifier(method, metadata["fs"]).steps]
                                       for method in BINARY_METHODS},
                  rejected_training_trials=rejected,
                  folds=[dict(train_files=[rows[i][4] for i in tr], validation_files=[rows[i][4] for i in te],
                              train_groups=sorted(set(groups[tr])), validation_groups=sorted(set(groups[te])))
                         for tr, te in splits],
                  input_files=[dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                               for p in sorted(Path(directory).rglob("*.npz"))],
                  versions=dict(python=platform.python_version(), **{
                      name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "matplotlib", "pylsl")}))
    audit_records = None
    if audit_session:
        # The winning method and its fitted weights are fixed before audit data is read.
        other, other_meta, other_rejected = load_trials(audit_session, max_ptp_uv)
        if other_meta != metadata:
            raise ValueError("Audit recording metadata must match calibration metadata")
        split_trials(rows, other, DIRECTION_LABELS)
        probabilities = classifier.predict_proba(np.stack([r[0] for r in other]))
        order = [list(classifier.classes_).index(label) for label in DIRECTION_LABELS]
        report["audit"] = dict(directory=str(audit_session),
                               metrics=prediction_metrics([r[1] for r in other], probabilities[:, order], threshold),
                               rejected_trials=other_rejected,
                               note="Previously inspected recording; no pipeline selection or tuning uses these scores.")
        report["recordings"]["historical_audit"], audit_records = summarize_recording(audit_session, other, metadata, max_ptp_uv)
        report["audit"]["input_files"] = [dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                           for p in sorted(Path(audit_session).rglob("*.npz"))]
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "training_trials.csv", records)
    _plot_signals(plt, output, rows, metadata, records, "training")
    if audit_records is not None:
        _write_csv(output / "audit_trials.csv", audit_records)
        _plot_signals(plt, output, other, metadata, audit_records, "audit")
    _plot_comparison(plt, output, results, permutation, records, audit_records, metadata)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output / "selected_model.pkl").open("xb") as f:
        pickle.dump(dict(version=1, method=selected, classifier=classifier, metadata=metadata,
                         max_ptp_uv=max_ptp_uv, report=dict(evaluation=report["evaluation"],
                                                          selected_cv=results[selected], audit=report.get("audit"))), f)
    _write_report(output, report)
    return report
