"""Exploratory external-architecture tests; no live stream or robot output.

Run: python -m src.eeg.external_compare --help
The focused and three-channel sections use different recording pools and must
not be ranked as a single benchmark. Existing audit recordings are retrospective.
"""

import argparse
import hashlib
import importlib.metadata
import json
import pickle
import urllib.request
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from .analysis import grouped_splits, prediction_metrics
from .model import load_trials, make_classifier, split_trials
from .signal import DIRECTION_LABELS, LABELS, bandpass_windows, quality_error, timing_error

LEE_REVISION = "33f06d333678bbdad928055aa1ff0544e8573fea"
LEE_URL = (f"https://huggingface.co/PierreGtch/EEGNetv4/resolve/{LEE_REVISION}/"
           "EEGNetv4_Lee2019_MI/model-params.pkl")
LEE_SHA256 = "dd2b1cffa6372daaedeb7598511dc87ae9cdb6853936f6985d13947f8327531c"
ARM_CHECKSUMS = {
    "eeg_physionet_classifier.pkl": "e911aad13c9ec3f06346d90ec5d8011f959b75e1c8680c97281c232b989fa20f",
    "eeg_s2_personal_classifier.pkl": "69e9911e40e003b41c3e804236ef65fb0d8053b7f249b7e6d7cc9774206c473a",
}


class ArmStyleCSP(ClassifierMixin, BaseEstimator):
    """Reimplementation of the inspected arm project's CSP/variance/LDA idea.

    Uses two filters for our two-channel recordings. Common local 7–30 Hz
    preprocessing replaces their 1–40 Hz/50 Hz-notch acquisition protocol.
    This is an adapted architecture, not their five-channel trained weights.
    """

    def __init__(self, fs=250):
        self.fs = fs

    def fit(self, X, y):
        x = bandpass_windows(X, self.fs)
        y = np.asarray(y)
        if set(y) != set(DIRECTION_LABELS):
            raise ValueError("Arm-style CSP requires left/right training examples")
        covs = []
        for label in DIRECTION_LABELS:
            matrices = [np.cov(epoch) for epoch in x[y == label]]
            covs.append(np.mean([c / np.trace(c) for c in matrices], axis=0))
        _, vectors = eigh(covs[0], covs[0] + covs[1])
        self.filters_ = vectors[:, [-1, 0]].T
        self.lda_ = LinearDiscriminantAnalysis()
        self.lda_.fit(self._features(x), y)
        self.classes_ = self.lda_.classes_
        return self

    def _features(self, x):
        variances = np.var(np.einsum("kc,nct->nkt", self.filters_, x), axis=-1)
        return np.log(np.maximum(variances / variances.sum(axis=1, keepdims=True), 1e-12))

    def predict_proba(self, X):
        return self.lda_.predict_proba(self._features(bandpass_windows(X, self.fs)))


def focused_factories(fs):
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    def preprocess():
        return FunctionTransformer(bandpass_windows, kw_args=dict(fs=fs))

    return {
        "existing_csp_logistic": lambda: make_classifier("csp", fs),
        "neuromotion_style_mdm": lambda: make_pipeline(preprocess(), Covariances(estimator="lwf"), MDM(metric="riemann")),
        "neuromotion_style_tangent_lr": lambda: make_pipeline(
            preprocess(), Covariances(estimator="lwf"), TangentSpace(metric="riemann"),
            LogisticRegression(C=1, max_iter=1000, class_weight="balanced")),
        "arm_style_csp_lda": lambda: ArmStyleCSP(fs),
    }


def evaluate_factories(rows, splits, factories, threshold=.8):
    X, y = np.stack([r[0] for r in rows]), np.asarray([r[1] for r in rows])
    output = {}
    for name, factory in factories.items():
        probabilities = np.full((len(rows), 2), np.nan)
        for train, test in splits:
            fit = train[np.isin(y[train], DIRECTION_LABELS)]
            classifier = factory()
            classifier.fit(X[fit], y[fit])
            order = [list(classifier.classes_).index(label) for label in DIRECTION_LABELS]
            probabilities[test] = classifier.predict_proba(X[test])[:, order]
        if not np.isfinite(probabilities).all():
            raise ValueError("Missing/non-finite out-of-fold predictions")
        output[name] = prediction_metrics(y, probabilities, threshold)
        print(f"{name}: grouped CV balanced accuracy {output[name]['balanced_accuracy']:.3f}", flush=True)
    return output


def load_named_channels(directory, requested=("C3", "Cz", "C4")):
    """Select actual named electrodes before fixed amplitude screening."""
    rows, metadata, rejected = [], None, []
    for path in sorted(Path(directory).rglob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            names = z["channel_names"].tolist()
            if any(names.count(name) != 1 for name in requested):
                raise ValueError(f"{path} lacks uniquely named {requested}; no channel padding/substitution is allowed")
            indexes = [names.index(name) for name in requested]
            x = z["samples_uv"][indexes].astype(float)
            label, fs = str(z["label"]), float(z["fs"])
            if label not in LABELS or not np.isfinite(fs) or fs <= 80:
                raise ValueError(f"Invalid label/sample rate in {path}")
            current = dict(fs=fs, channel_names=list(requested),
                           channels=z["channels"][indexes].tolist(), subject=str(z["subject"]),
                           n_samples=x.shape[-1], input_filtering=str(z["input_filtering"]) if "input_filtering" in z else "unknown",
                           cue_delay_seconds=float(z["cue_delay_seconds"]) if "cue_delay_seconds" in z else 1.0)
            if metadata is not None and current != metadata:
                raise ValueError("Incompatible recording metadata in central-channel pool")
            metadata = current
            error = quality_error(x) or timing_error(z["timestamps"], fs)
            if len(z["timestamps"]) != x.shape[-1]:
                error = "timestamp count mismatch"
            if error:
                rejected.append(dict(file=str(path), reason=error))
                continue
            rows.append((x, label, str(z["session_id"]), hashlib.sha256(x.tobytes()).hexdigest(), str(path)))
    if not rows:
        raise ValueError("No accepted selected-channel trials")
    if len({r[3] for r in rows}) != len(rows):
        raise ValueError("Duplicate selected-channel EEG trials")
    return rows, metadata, rejected


class _InertLDAState:
    """Receive only stored attributes; do not instantiate an external estimator."""


class _ArrayStateReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("sklearn.discriminant_analysis", "LinearDiscriminantAnalysis"):
            return _InertLDAState
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return np._core.multiarray._reconstruct
        raise pickle.UnpicklingError(f"Unsupported stored object: {module}.{name}")


def load_arm_arrays(path):
    """Read only the two reviewed, checksummed checkpoints into inert state."""
    path = Path(path)
    if path.name not in ARM_CHECKSUMS or hashlib.sha256(path.read_bytes()).hexdigest() != ARM_CHECKSUMS[path.name]:
        raise ValueError("Unreviewed arm checkpoint: checksum/name mismatch")
    with path.open("rb") as f:
        state = _ArrayStateReader(f).load()
    arrays = dict(filters=state["filters"], coef=state["lda"].coef_, intercept=state["lda"].intercept_)
    if not state["fitted"] or state["lda"].classes_.tolist() != [0, 1]:
        raise ValueError("Unexpected arm checkpoint labels or fit state")
    for name, shape in (("filters", (4, 5)), ("coef", (1, 4)), ("intercept", (1,))):
        a = arrays[name]
        if not isinstance(a, np.ndarray) or a.dtype.kind not in "fiu" or a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Invalid numeric arm checkpoint state")
    return arrays


def frozen_arm_probabilities(X, fs, arrays):
    """Numeric inference from provided filters/LDA; labels 0=left, 1=right."""
    x = np.asarray(X, dtype=float)
    if x.ndim != 3 or x.shape[1] != 5 or not np.isfinite(x).all():
        raise ValueError("Frozen arm model needs observed C3/C4/Cz/P3/P4 in that order")
    filtered = sosfiltfilt(butter(4, [1, 40], btype="bandpass", fs=fs, output="sos"),
                          x - x.mean(axis=-1, keepdims=True), axis=-1)
    variances = np.var(np.einsum("kc,nct->nkt", arrays["filters"], filtered), axis=-1)
    features = np.log(np.maximum(variances / variances.sum(axis=1, keepdims=True), 1e-12))
    right = expit((features @ arrays["coef"].T + arrays["intercept"]).ravel())
    return np.column_stack([1 - right, right])


def load_lee_embedding(checkpoint):
    """Load only a pinned tensor state dictionary; never execute kwargs.pkl."""
    import torch
    from braindecode.models import EEGNetv4

    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(LEE_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != LEE_SHA256:
            raise ValueError("Downloaded checkpoint does not match the reviewed SHA-256")
        with checkpoint.open("xb") as f:
            f.write(data)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != LEE_SHA256:
        raise ValueError("Checkpoint does not match the reviewed SHA-256")
    network = EEGNetv4(3, 2, 385, drop_prob=.25)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    embedding = torch.nn.Sequential(OrderedDict(
        (name, layer) for name, layer in network.named_children()
        if "classif" not in name and "softmax" not in name)).eval()
    for parameter in embedding.parameters():
        parameter.requires_grad = False
    return embedding


def prepare_lee_input(X, fs):
    """Declared transfer approximation, not an exact re-creation of source EEG.

    Preserve three observed channels. Apply 0.5–40 Hz to existing GUI-filtered
    data and resample to 128 Hz. Our 3-second trials produce 384 samples; the
    frozen embedding accepts them without fabricating a 385th observation.
    Already-removed <5 Hz content and the pre-cue/cue offset cannot be restored.
    """
    x = np.asarray(X, dtype=float)
    if x.ndim != 3 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("EEGNet transfer requires finite observed C3/Cz/C4 channels, in that order")
    if fs != int(fs) or fs <= 80:
        raise ValueError("This adapter requires an integer nominal sampling rate above 80 Hz")
    sos = butter(4, [.5, 40], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, x - x.mean(axis=-1, keepdims=True), axis=-1)
    return np.ascontiguousarray(resample_poly(filtered, 128, int(fs), axis=-1), dtype=np.float32)


def lee_features(embedding, X, fs):
    import torch
    x = prepare_lee_input(X, fs)
    with torch.inference_mode():
        values = embedding(torch.from_numpy(x)).numpy()
    return values.reshape(len(x), -1)


def evaluate_lee(rows, splits, fs, embedding):
    """Only the frozen public embedding is shared; target LR is fit per fold."""
    features = lee_features(embedding, np.stack([r[0] for r in rows]), fs)
    y = np.asarray([r[1] for r in rows])
    scores = np.full((len(rows), 2), np.nan)
    for train, test in splits:
        fit = train[np.isin(y[train], DIRECTION_LABELS)]
        classifier = LogisticRegression(C=1, class_weight="balanced", max_iter=1000)
        classifier.fit(features[fit], y[fit])
        order = [list(classifier.classes_).index(label) for label in DIRECTION_LABELS]
        scores[test] = classifier.predict_proba(features[test])[:, order]
    return prediction_metrics(y, scores), features


def _fold_files(rows, splits):
    return [dict(train=[rows[i][4] for i in tr], validation=[rows[i][4] for i in te]) for tr, te in splits]


def write_comparison_report(output, report):
    lines = ["# External EEG model experiments", "",
             "Exploratory results on historical recordings. Different channel/recording pools cannot be ranked together. Architecture adaptations are not the original authors' fitted weights. No model here has been prospectively validated for this wearer.", ""]
    for name in ("focused", "central_three", "frozen_arm"):
        section = report[name]
        lines += [f"## {name}", "", f"Recording: `{section['directory']}`.",
                  f"Accepted counts: `{section['accepted_by_class']}`.", "",
                  "| Method | Balanced direction accuracy | LEFT recall | RIGHT recall | Direction coverage at 0.8 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for method, metric in section["results"].items():
            values = [metric["balanced_accuracy"], metric["direction_recall"]["left"],
                      metric["direction_recall"]["right"], metric["direction_candidate_window_coverage"]]
            lines.append(f"| {method} | " + " | ".join(f"{100*v:.1f}%" for v in values) + " |")
        if "historical_audit" in section:
            audit = section["historical_audit"]
            metric = audit["metrics"]
            lines += ["", f"Previously inspected audit: `{audit['directory']}`.",
                      f"Balanced accuracy: {100*metric['balanced_accuracy']:.1f}%; confusion matrix LEFT/RIGHT: `{metric['confusion_matrix']}`.",
                      "This is not a new blind test or evidence of a validated selection system."]
        if "adaptations" in section:
            lines += ["", *[f"- {item}" for item in section["adaptations"]]]
        lines += [""]
    lines += ["## Limits and reproducibility", "",
              "Focused and central-three model heads use grouped training-only CV. CSP/covariance references/scalers/classifier heads are fitted only inside training folds. The EEGNet feature extractor is pretrained on public data, frozen, and in evaluation mode; no target batch statistics are updated.",
              "The frozen arm section uses the provided filters and numeric LDA coefficients without target fitting. Its inputs are the observed five-electrode subset of the older recording. Threshold scores are uncalibrated; zero idle false candidates with zero coverage is not a learned rest detector.",
              "The expanded model comparison has no new selection-adjusted significance claim. The earlier three-model permutation p-value does not apply to this expanded search.",
              "[results.json](results.json) contains input checksums, exact folds, preprocessing notes, package versions, confusion matrices, and idle-window metrics. See `docs/external_models_review.md` for the four project reviews and reproduction commands.", ""]
    (Path(output) / "report.md").write_text("\n".join(lines))


def run_comparison(focused, full, full_audit, output, checkpoint, focused_audit=None):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose a new output directory")
    report = dict(evaluation="exploratory architecture comparison; historical audits are not blind tests",
                  warning="Different channel pools/recordings cannot be ranked as one benchmark. Expanded model search has no new selection-adjusted significance claim.",
                  versions={name: importlib.metadata.version(name) for name in
                            ("numpy", "scipy", "scikit-learn", "pyriemann", "torch", "braindecode")})
    with threadpool_limits(limits=1):
        rows, metadata, rejected = load_trials(focused)
        if len({r[3] for r in rows}) != len(rows):
            raise ValueError("Duplicate EEG trials in focused data")
        splits, _ = grouped_splits(rows)
        report["focused"] = dict(directory=str(focused), metadata=metadata,
                                  accepted_by_class=dict(Counter(r[1] for r in rows)), rejected=rejected,
                                  folds=_fold_files(rows, splits),
                                  results=evaluate_factories(rows, splits, focused_factories(metadata["fs"])))
        if focused_audit:
            # Fix the method by training CV before reading historical audit trials.
            selected = max(report["focused"]["results"], key=lambda name: report["focused"]["results"][name]["balanced_accuracy"])
            trained = focused_factories(metadata["fs"])[selected]()
            fitted = [r for r in rows if r[1] in DIRECTION_LABELS]
            trained.fit(np.stack([r[0] for r in fitted]), [r[1] for r in fitted])
            other, other_meta, other_rejected = load_trials(focused_audit)
            if other_meta != metadata:
                raise ValueError("Focused historical audit metadata differs")
            split_trials(rows, other, DIRECTION_LABELS)
            order = [list(trained.classes_).index(label) for label in DIRECTION_LABELS]
            report["focused"]["historical_audit"] = dict(selected_by_training_cv=selected,
                directory=str(focused_audit), rejected=other_rejected,
                metrics=prediction_metrics([r[1] for r in other], trained.predict_proba(np.stack([r[0] for r in other]))[:, order]))
        three, meta, rejected = load_named_channels(full)
        splits, _ = grouped_splits(three)
        embedding = load_lee_embedding(checkpoint)
        import torch
        torch.set_num_threads(1)
        print("Testing frozen Lee2019 embedding on observed C3/Cz/C4 from the older full montage.", flush=True)
        metric, features = evaluate_lee(three, splits, meta["fs"], embedding)
        baseline = evaluate_factories(three, splits, {"existing_csp_logistic": lambda: make_classifier("csp", meta["fs"])})
        report["central_three"] = dict(directory=str(full), metadata=meta,
                                        accepted_by_class=dict(Counter(r[1] for r in three)), rejected=rejected,
                                        folds=_fold_files(three, splits),
                                        results=dict(**baseline, frozen_Lee2019_embedding_lr=metric),
                                        checkpoint=dict(url=LEE_URL, sha256=LEE_SHA256),
                                        adaptations=["Use observed C3/Cz/C4 from old full montage, not focused two-channel recordings",
                                                     "Frozen pretrained embedding; newly fitted target logistic head inside each fold",
                                                     "0.5–40 Hz filter cannot restore <5 Hz removed by upstream GUI filtering",
                                                     "Resample 250 to 128 Hz; 384 observed samples, no artificial extra samples",
                                                     "Local task epochs begin after cue delay; original pretraining used cue-relative epochs"])
        # Audit only the predetermined external embedding, not a validation-selected donor.
        audit, other_meta, audit_rejected = load_named_channels(full_audit)
        if other_meta != meta:
            raise ValueError("Central-channel historical audit metadata differs")
        split_trials(three, audit, DIRECTION_LABELS)
        y = np.asarray([r[1] for r in three])
        fit = np.isin(y, DIRECTION_LABELS)
        classifier = LogisticRegression(C=1, class_weight="balanced", max_iter=1000).fit(features[fit], y[fit])
        audit_features = lee_features(embedding, np.stack([r[0] for r in audit]), meta["fs"])
        order = [list(classifier.classes_).index(label) for label in DIRECTION_LABELS]
        report["central_three"]["historical_audit"] = dict(directory=str(full_audit),
            accepted_by_class=dict(Counter(r[1] for r in audit)), rejected=audit_rejected,
            metrics=prediction_metrics([r[1] for r in audit], classifier.predict_proba(audit_features)[:, order]))
        report["frozen_arm"] = dict(channel_order=["C3", "C4", "Cz", "P3", "P4"],
            checkpoint_sha256=ARM_CHECKSUMS,
            adaptations=["Observed five-channel subset from old full montage",
                         "1–40 Hz epoch filter applied to existing 5–50 Hz GUI-filtered data; missing low frequencies cannot be restored",
                         "Existing three-second task windows differ from the source protocol; frozen-weight transfer audit only"],
            results={})
        five, five_meta, five_rejected = load_named_channels(full_audit, ("C3", "C4", "Cz", "P3", "P4"))
        report["frozen_arm"].update(directory=str(full_audit),
            accepted_by_class=dict(Counter(r[1] for r in five)), rejected=five_rejected)
        for name, checksum in ARM_CHECKSUMS.items():
            path = Path(checkpoint).parent / name
            if not path.exists():
                url = f"https://raw.githubusercontent.com/milli-24/bci-arm-control/main/data/{name}"
                with urllib.request.urlopen(url, timeout=30) as response:
                    content = response.read()
                if hashlib.sha256(content).hexdigest() != checksum:
                    raise ValueError("Arm checkpoint changed from reviewed version")
                with path.open("xb") as f:
                    f.write(content)
            arrays = load_arm_arrays(path)
            report["frozen_arm"]["results"][name] = prediction_metrics(
                [r[1] for r in five], frozen_arm_probabilities(np.stack([r[0] for r in five]), five_meta["fs"], arrays))
    report["inputs"] = [dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                        for folder in (focused, full, full_audit, *([focused_audit] if focused_audit else []))
                        for path in sorted(Path(folder).rglob("*.npz"))]
    output.mkdir(parents=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_comparison_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--focused", required=True)
    parser.add_argument("--full", required=True)
    parser.add_argument("--full-audit", required=True)
    parser.add_argument("--focused-audit", help="Previously inspected two-channel recording, scored after CV selection")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="models/eeg/external/Lee2019_MI/model-params.pkl")
    args = parser.parse_args()
    report = run_comparison(args.focused, args.full, args.full_audit, args.output, args.checkpoint, args.focused_audit)
    print(json.dumps({name: section["results"] for name, section in report.items()
                      if name in ("focused", "central_three", "frozen_arm")}, indent=2))


if __name__ == "__main__":
    main()
