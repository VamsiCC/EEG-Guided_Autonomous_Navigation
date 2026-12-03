"""Recording-level leakage guards and end-to-end offline analysis checks."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.eeg.__main__ import collect
from src.eeg.analysis import (analyze_recording, cross_validate, grouped_splits,
                              selection_permutation_test, summarize_recording, trial_group)
from src.eeg.model import BINARY_METHODS, load_model, load_trials, train_model


def cue_recording(directory, session="training", seed=149, blocks=10):
    directory.mkdir()
    rng = np.random.default_rng(seed)
    fs, n = 125, 375
    t = np.arange(n) / fs
    for block in range(blocks):
        for offset, label in enumerate(rng.permutation(["left", "right", "rest"])):
            index = 3 * block + offset
            amplitudes = dict(left=[3, 14], right=[14, 3], rest=[8, 8])[label]
            x = np.asarray(amplitudes)[:, None] * np.sin(2*np.pi*10*t + rng.uniform(0, 6))
            x += rng.normal(0, .5, x.shape)
            np.savez_compressed(directory / f"trial_{index:03d}_{label}.npz",
                                samples_uv=x, timestamps=1000 + index*6 + t,
                                fs=fs, label=label, channels=[1, 3], channel_names=["C3", "C4"],
                                subject="synthetic", session_id=session,
                                input_filtering="gui-5-50-notch60", cue_delay_seconds=.5)


@pytest.mark.parametrize("method", BINARY_METHODS)
def test_binary_methods_train_serialize_and_exclude_rest(tmp_path, method):
    cue_recording(tmp_path / "train")
    cue_recording(tmp_path / "test", session="test", seed=42)
    path = tmp_path / f"{method}.pkl"
    report = train_model(tmp_path / "train", path, tmp_path / "test", method=method)
    assert report["balanced_accuracy"] > .95
    assert report["train_trials"] == 20
    assert report["excluded_train_rest_trials"] == 10
    assert all("rest" not in f for f in report["fit_files"])
    assert set(load_model(path)["classifier"].classes_) == {"left", "right"}


def test_rejected_file_gaps_do_not_reindex_cue_blocks(tmp_path):
    cue_recording(tmp_path / "train")
    first = sorted((tmp_path / "train").glob("*.npz"))[0]
    with np.load(first) as z:
        content = dict(z)
    content["samples_uv"][0, 20] = 10000
    np.savez_compressed(first, **content)
    rows, meta, rejected = load_trials(tmp_path / "train")
    assert len(rejected) == 1
    assert trial_group(rows[2]).endswith(":1")  # Original trial 003, not accepted-row index 2.
    splits, groups = grouped_splits(rows, folds=3)
    for train, test in splits:
        assert not set(groups[train]) & set(groups[test])
    covered = np.concatenate([test for _, test in splits])
    assert sorted(covered) == list(range(len(rows)))


def test_cv_fits_only_training_direction_examples(monkeypatch, tmp_path):
    cue_recording(tmp_path / "train")
    rows, meta, _ = load_trials(tmp_path / "train")
    splits, _ = grouped_splits(rows, folds=3)
    calls = []

    class RecordingEstimator:
        classes_ = np.asarray(["left", "right"])

        def fit(self, X, y):
            assert set(y) == {"left", "right"}
            self.seen = {x.tobytes() for x in X}
            calls.append(self.seen)

        def predict_proba(self, X):
            assert not self.seen & {x.tobytes() for x in X}
            return np.tile([.55, .45], (len(X), 1))

    monkeypatch.setattr("src.eeg.analysis.make_classifier", lambda *args: RecordingEstimator())
    cross_validate(rows, splits, meta["fs"])
    assert len(calls) == len(BINARY_METHODS) * len(splits)
    for i, seen in enumerate(calls):
        train, _ = splits[i % len(splits)]
        assert seen == {rows[k][0].tobytes() for k in train if rows[k][1] != "rest"}


def test_analysis_produces_reports_plots_and_trusted_model_without_modifying_inputs(tmp_path):
    cue_recording(tmp_path / "train")
    cue_recording(tmp_path / "audit", session="audit", seed=42)
    inputs = {p: p.read_bytes() for p in tmp_path.rglob("*.npz")}
    out = tmp_path / "analysis"
    report = analyze_recording(tmp_path / "train", out, tmp_path / "audit", folds=3, permutations=2)
    assert set(report["cross_validation"]) == set(BINARY_METHODS)
    assert report["recordings"]["training"]["accepted"] == 30
    assert report["permutation_test"]["exchangeable_blocks"] == 10
    assert 0 < report["permutation_test"]["p_value"] <= 1
    assert report["audit"]["metrics"]["balanced_accuracy"] > .95
    assert (out / "report.md").exists()
    assert len(list(out.glob("*.png"))) == 8
    assert json.loads((out / "results.json").read_text())["selected_method"] == report["selected_method"]
    assert load_model(out / "selected_model.pkl")["metadata"]["channels"] == [1, 3]
    assert all(p.read_bytes() == before for p, before in inputs.items())
    with pytest.raises(ValueError, match="contains files"):
        analyze_recording(tmp_path / "train", out, folds=3, permutations=1)


def test_analysis_rejects_a_shared_recording_as_audit(tmp_path):
    cue_recording(tmp_path / "train")
    with pytest.raises(ValueError, match="share EEG trials"):
        analyze_recording(tmp_path / "train", tmp_path / "out", tmp_path / "train", folds=3, permutations=1)
    assert not (tmp_path / "out").exists()


def baseline_collection_args(output):
    return SimpleNamespace(channel_names=["C3", "C4"], output=output, seed=149,
                           trials_per_class=1, subject="test", input_filtering="gui-5-50-notch60",
                           rest_seconds=3, baseline_seconds=2, cue_delay=.5, seconds=3, max_ptp_uv=250)


def test_collector_saves_separate_baseline_before_each_cue_and_keeps_imagery_shape(tmp_path):
    clock, reads, waits = [1000.0], [], []

    def wait(seconds):
        waits.append(seconds)
        clock[0] += seconds

    def read(seconds):
        reads.append(seconds)
        ts = clock[0] + np.arange(round(250 * seconds)) / 250
        x = np.stack([10*np.sin(2*np.pi*10*ts), 10*np.sin(2*np.pi*12*ts)])
        clock[0] += seconds
        return x, ts

    stream = SimpleNamespace(channels=[1, 3], fs=250, name="test", wait=wait,
                             read_window=read, lsl=SimpleNamespace(local_clock=lambda: clock[0]))
    collect(baseline_collection_args(tmp_path / "session"), stream)
    assert reads == [2, 3] * 3
    assert waits == [3] + [1, .5] * 3
    for index, path in enumerate(sorted((tmp_path / "session").glob("*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            assert z["samples_uv"].shape == (2, 750)
            assert z["baseline_samples_uv"].shape == (2, 500)
            assert z["baseline_timestamps"][-1] < float(z["cue_lsl_time"]) < z["timestamps"][0]
            assert int(z["trial_index"]) == index
            assert int(z["block_index"]) == 0
            assert str(z["baseline_quality_error"]) == ""
    rows, metadata, rejected = load_trials(tmp_path / "session")
    assert Counter(r[1] for r in rows) == Counter(left=1, right=1, rest=1)
    assert not rejected
    assert metadata["n_samples"] == 750


def test_baseline_duration_validation_preserves_existing_data(tmp_path):
    args = baseline_collection_args(tmp_path / "session")
    args.baseline_seconds = 4
    with pytest.raises(ValueError, match="fit within"):
        collect(args, SimpleNamespace(channels=[1, 3], fs=250))
    assert not (tmp_path / "session").exists()


def test_future_baseline_aborts_before_showing_task(tmp_path, capsys):
    args = baseline_collection_args(tmp_path / "session")
    ts = 1000 + np.arange(500) / 250
    stream = SimpleNamespace(channels=[1, 3], fs=250, name="test", wait=lambda s: None,
                             read_window=lambda s: (np.ones((2, 500)), ts),
                             lsl=SimpleNamespace(local_clock=lambda: 1000))
    with pytest.raises(RuntimeError, match="Three timing failures"):
        collect(args, stream)
    assert not list((tmp_path / "session").glob("*.npz"))
    assert "TASK:" not in capsys.readouterr().out


def test_small_timestamp_lead_is_consumed_before_cue_without_relabeling(tmp_path):
    args = baseline_collection_args(tmp_path / "session")
    clock, waits = [1000.0], []

    def wait(seconds):
        waits.append(seconds)
        clock[0] += seconds

    def read(seconds):
        ts = clock[0] + np.arange(round(250 * seconds)) / 250
        if seconds == 2:
            ts += .1
        x = np.stack([np.sin(2*np.pi*10*ts), np.sin(2*np.pi*12*ts)])
        clock[0] += seconds
        return x, ts

    stream = SimpleNamespace(channels=[1, 3], fs=250, name="test", wait=wait,
                             read_window=read, lsl=SimpleNamespace(local_clock=lambda: clock[0]))
    collect(args, stream)
    assert len(waits) == 10  # Startup plus relax/drain, clock-lead wait, cue delay per trial.
    rows, metadata, _ = load_trials(args.output)
    summary, records = summarize_recording(args.output, rows, metadata, 250)
    assert sum(summary["usable_precue_baselines_by_class"].values()) == 3
    assert all(r["baseline_reason"] == "" for r in records)


def test_permutation_test_preserves_rest_and_group_counts_and_uses_best_pipeline(monkeypatch, tmp_path):
    cue_recording(tmp_path / "train")
    rows, meta, _ = load_trials(tmp_path / "train")
    splits, groups = grouped_splits(rows, folds=3)
    original = np.asarray([r[1] for r in rows])

    def permuted_scores(rows, splits, fs, threshold, labels):
        assert np.array_equal(labels[original == "rest"], original[original == "rest"])
        for group in set(groups):
            assert Counter(labels[groups == group]) == Counter(original[groups == group])
        return {"csp": {"balanced_accuracy": .4}, "csp-lda": {"balanced_accuracy": .8},
                "bandpower-binary": {"balanced_accuracy": .6}}

    monkeypatch.setattr("src.eeg.analysis.cross_validate", permuted_scores)
    result = selection_permutation_test(rows, splits, groups, meta["fs"], .7, 3, 149, .8)
    assert result["null_best_scores"] == [.8] * 3
    assert result["p_value"] == 1
