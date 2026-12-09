"""Compare personalized motor-imagery decoders on saved, screened recordings."""

import argparse
import hashlib
import importlib.metadata
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .analysis import grouped_splits, prediction_metrics, trial_group
from .external_compare import LEE_SHA256, focused_factories
from .model import load_trials, make_classifier, split_trials
from .signal import CSPLogPower, DIRECTION_LABELS, LogBandPower, quality_error, timing_error

SEED = 149
THRESHOLD = .8
EPOCHS = 40
BANDS = ((7, 12), (12, 16), (16, 22), (22, 30))


def paired_baseline(row, fs):
    with np.load(row[4], allow_pickle=False) as trial:
        if not {"baseline_samples_uv", "baseline_timestamps", "cue_lsl_time"}.issubset(trial.files):
            return None
        x = trial["baseline_samples_uv"].astype(float)
        ts = trial["baseline_timestamps"]
        if (quality_error(x) or timing_error(ts, fs) or x.shape[0] != row[0].shape[0]
                or len(ts) != x.shape[-1] or ts[-1] >= float(trial["cue_lsl_time"])):
            return None
        return x


def baseline_features(rows, baselines, fs):
    features = LogBandPower(fs)
    task = features.transform(np.stack([r[0] for r in rows]))
    rest = features.transform(np.stack([baselines[r[4]] for r in rows]))
    return task - rest


def eegnet_input(X, fs):
    """Use recorded C3/C4 in microvolts; resample to source model's 128 Hz."""
    x = np.asarray(X, dtype=float)
    if x.ndim != 3 or x.shape[1] != 2 or not np.isfinite(x).all() or fs != int(fs) or fs <= 80:
        raise ValueError("Expected finite C3/C4 trials at integer sample rate above 80 Hz")
    sos = butter(4, [.5, 40], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, x - x.mean(axis=-1, keepdims=True), axis=-1)
    return np.ascontiguousarray(resample_poly(filtered, 128, int(fs), axis=-1), dtype=np.float32)


def read_checkpoint(path):
    import torch
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != LEE_SHA256:
        raise ValueError("Unexpected Lee2019 weight checksum")
    return torch.load(path, map_location="cpu", weights_only=True)


def build_eegnet(n_samples, source=None):
    import torch
    from braindecode.models import EEGNetv4

    torch.manual_seed(SEED)
    net = EEGNetv4(2, 2, n_samples, drop_prob=.25)
    if source is not None:
        # Adapt the spatial kernel from C3/Cz/C4 to observed C3/C4. Reset
        # target classifier and BN statistics; fine-tune every parameter.
        state = net.state_dict()
        for name, weights in source.items():
            if name.startswith("conv_classifier.") or name.endswith(("running_mean", "running_var", "num_batches_tracked")):
                continue
            state[name] = weights[:, :, [0, 2], :].clone() if name == "conv_spatial.weight" else weights.clone()
        net.load_state_dict(state, strict=True)
    return net


def fit_eegnet(x, y, source=None):
    import torch

    net = build_eegnet(x.shape[-1], source)
    tx = torch.from_numpy(x)
    targets = torch.tensor([DIRECTION_LABELS.index(label) for label in y])
    counts = torch.bincount(targets, minlength=2)
    weights = len(y) / (2 * counts.float())
    loss_function = torch.nn.NLLLoss(weight=weights)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=.0001)
    net.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_function(net(tx), targets)
        loss.backward()
        optimizer.step()
    return net.eval()


def neuro_probabilities(net, x):
    import torch
    with torch.inference_mode():
        return net(torch.from_numpy(x)).exp().numpy()


def factories(fs):
    return {
        "csp": lambda: make_classifier("csp", fs),
        "filter_bank_csp": lambda: make_pipeline(
            FeatureUnion([(f"band_{lo}_{hi}", CSPLogPower(fs=fs, band=(lo, hi))) for lo, hi in BANDS]),
            StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000)),
        "riemannian_tangent_lr": focused_factories(fs)["neuromotion_style_tangent_lr"],
        "eegnet_scratch": None,
        "eegnet_finetuned": None,
        "baseline_relative": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            C=1, class_weight="balanced", max_iter=1000)),
    }


def fit_method(name, factory, inputs, labels, source):
    if name.startswith("eegnet_"):
        return fit_eegnet(inputs, labels, source if name == "eegnet_finetuned" else None)
    return factory().fit(inputs, labels)


def predict_method(name, model, inputs):
    if name.startswith("eegnet_"):
        return neuro_probabilities(model, inputs)
    order = [list(model.classes_).index(label) for label in DIRECTION_LABELS]
    return model.predict_proba(inputs)[:, order]


def compare(rows, splits, fs, source, baselines=None):
    x = np.stack([r[0] for r in rows])
    y = np.asarray([r[1] for r in rows])
    neural = eegnet_input(x, fs)
    relative = baseline_features(rows, baselines, fs) if baselines is not None else None
    results = {}
    for name, factory in factories(fs).items():
        if name == "baseline_relative" and relative is None:
            continue
        inputs = neural if name.startswith("eegnet_") else relative if name == "baseline_relative" else x
        probabilities = np.full((len(rows), 2), np.nan)
        fold_metrics = []
        for train, test in splits:
            fit = train[np.isin(y[train], DIRECTION_LABELS)]
            if set(y[fit]) != set(DIRECTION_LABELS) or np.isfinite(probabilities[test]).any():
                raise ValueError("Invalid direction training or repeated test fold")
            model = fit_method(name, factory, inputs[fit], y[fit], source)
            probabilities[test] = predict_method(name, model, inputs[test])
            fold_metrics.append(prediction_metrics(y[test], probabilities[test], THRESHOLD))
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
            raise ValueError(f"Invalid predictions for {name}")
        results[name] = dict(**prediction_metrics(y, probabilities, THRESHOLD),
                             folds=fold_metrics, oof_probabilities=probabilities.tolist())
        print(f"  {name}: {results[name]['balanced_accuracy']:.1%} balanced accuracy", flush=True)
    return dict(counts=dict(Counter(y.tolist())), files=[r[4] for r in rows],
                folds=[dict(train=[int(i) for i in train], test=[int(i) for i in test]) for train, test in splits],
                metrics=results)


def save_models(output, rows, paired, baselines, metadata, source):
    import torch
    fs = metadata["fs"]
    for name, factory in factories(fs).items():
        training = paired if name == "baseline_relative" else rows
        training = [r for r in training if r[1] in DIRECTION_LABELS]
        x = np.stack([r[0] for r in training])
        y = np.asarray([r[1] for r in training])
        if name.startswith("eegnet_"):
            x = eegnet_input(x, fs)
        elif name == "baseline_relative":
            x = baseline_features(training, baselines, fs)
        model = fit_method(name, factory, x, y, source)
        state = dict(method=name, metadata=metadata, labels=list(DIRECTION_LABELS),
                     train_files=[r[4] for r in training], exploratory=True)
        if name.startswith("eegnet_"):
            torch.save(dict(**state, state_dict=model.state_dict(), input_samples=x.shape[-1]), output / f"{name}.pt")
        else:
            with (output / f"{name}.pkl").open("xb") as f:
                pickle.dump(dict(**state, classifier=model), f)


def make_report(results):
    lines = ["# Personalized EEG classifier comparison", "",
             "Offline LEFT/RIGHT classification of 3-second C3/C4 trials from participant01. "
             "REST is an idle control excluded from model fitting. All methods use the same held-out trials within each table.", "",
             "EEGNet uses Braindecode EEGNetv4, 40 fixed epochs, class-weighted negative log likelihood, Adam (0.001), "
             "dropout 0.25, weight decay 0.0001 and the same initialization seed. Transfer uses the verified Lee2019 "
             "checkpoint; C3/C4 spatial weights are retained, the classifier and batch-norm running statistics reset, and "
             "all layers fine-tuned. Data is filtered at 0.5–40 Hz then resampled to 128 Hz; earlier GUI filtering cannot be undone. "
             "Filter-bank CSP uses four fixed motor bands. Baseline features are task minus pre-cue log band power.", ""]
    for name, experiment in results["experiments"].items():
        lines.extend([f"## {name}", "", f"Accepted trials: {experiment['counts']}", "",
                      "| Model | Balanced accuracy | LEFT recall | RIGHT recall | Confident direction coverage | REST false candidates |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for method, m in experiment["metrics"].items():
            idle = m['rest_false_candidate_window_rate']
            idle_text = f"{idle:.1%}" if idle is not None else "N/A"
            lines.append(f"| {method} | {m['balanced_accuracy']:.1%} | {m['direction_recall']['left']:.1%} | "
                         f"{m['direction_recall']['right']:.1%} | {m['direction_candidate_window_coverage']:.1%} | {idle_text} |")
        lines.append("")
    lines.extend(["Confidence threshold is 0.8; these scores are uncalibrated. See results.json for confusion matrices, "
                  "per-fold metrics, held-out probabilities and exact trial lists. The six-model comparison uses the "
                  "baseline-qualified subset of the latest session; the larger historical pool lacks saved baselines. "
                  "The two-session holdout scores each session using the other as training data. All recordings have already "
                  "been inspected, so these experiments are retrospective. No winner is certified for live robot dispatch. "
                  "The saved exploratory models are refitted on all eligible training trials after evaluation.", ""])
    return "\n".join(lines)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--older", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/eeg/external/Lee2019_MI/model-params.pkl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        older, meta, rejected_older = load_trials(args.older)
        latest, latest_meta, rejected_latest = load_trials(args.latest)
        if meta != latest_meta or meta["channel_names"] != ["C3", "C4"]:
            raise ValueError("Need matching C3/C4 recordings and metadata")
        split_trials(older, latest)
        rows = older + latest
        baseline_map = {r[4]: v for r in latest if (v := paired_baseline(r, meta["fs"])) is not None}
        paired = [r for r in latest if r[4] in baseline_map]
        source = read_checkpoint(args.checkpoint)
        paired_splits, _ = grouped_splits(paired, seed=SEED)
        all_splits, _ = grouped_splits(rows, seed=SEED)
        indexes = np.arange(len(rows))
        session_splits = [(indexes[:len(older)], indexes[len(older):]), (indexes[len(older):], indexes[:len(older)])]
        args.output.mkdir(parents=True, exist_ok=False)
        results = dict(metadata=meta, seed=SEED, epochs=EPOCHS, threshold=THRESHOLD, checkpoint_sha256=LEE_SHA256,
                       versions={name: importlib.metadata.version(name) for name in
                                 ("numpy", "scipy", "scikit-learn", "torch", "braindecode", "pyriemann")},
                       rejected_trials=rejected_older + rejected_latest,
                       trial_sha256={r[4]: r[3] for r in rows}, groups={r[4]: trial_group(r) for r in rows}, experiments={})
        for title, pool, splits, baselines in (
            ("Six models / latest baseline-qualified data / grouped CV", paired, paired_splits, baseline_map),
            ("Five models / both sessions / grouped CV", rows, all_splits, None),
            ("Five models / leave-one-session-out", rows, session_splits, None),
        ):
            print(title, flush=True)
            results["experiments"][title] = compare(pool, splits, meta["fs"], source, baselines)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        (args.output / "report.md").write_text(make_report(results))
        save_models(args.output, rows, paired, baseline_map, meta, source)
        print(f"Saved comparison and six fitted models to {args.output}", flush=True)


if __name__ == "__main__":
    main()
