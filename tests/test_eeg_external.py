"""Input compatibility and frozen-model checks for optional comparisons."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from src.eeg.external_compare import (ArmStyleCSP, focused_factories, frozen_arm_probabilities,
                                      lee_features, load_arm_arrays, load_lee_embedding,
                                      load_named_channels, prepare_lee_input)


def test_named_selection_uses_recorded_electrodes_and_screens_only_selected_inputs(tmp_path):
    t = np.arange(750) / 250
    x = np.stack([(i + 1)*np.sin(2*np.pi*(8+i)*t) for i in range(5)])
    x[3, 10] = 10000  # Bad P3 is not part of a C3/Cz/C4 comparison.
    path = tmp_path / "trial_000_left.npz"
    np.savez_compressed(path, samples_uv=x, timestamps=1000+t, fs=250, label="left",
                        subject="synthetic", session_id="one", channels=[1, 2, 3, 4, 5],
                        channel_names=["C3", "C4", "Cz", "P3", "P4"])
    before = path.read_bytes()
    rows, metadata, rejected = load_named_channels(tmp_path)
    assert not rejected
    np.testing.assert_array_equal(rows[0][0], x[[0, 2, 1]])
    assert metadata["channels"] == [1, 3, 2]
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="No accepted"):
        load_named_channels(tmp_path, ("C3", "C4", "Cz", "P3", "P4"))
    # A missing location must be refused rather than filled with zeros/another wire.
    with pytest.raises(ValueError, match="no channel padding"):
        load_named_channels(tmp_path, ("C3", "FCz", "C4"))


def test_transfer_resamples_three_real_channels_without_adding_an_endpoint():
    rng = np.random.default_rng(149)
    x = rng.normal(size=(4, 3, 750))
    before = x.copy()
    result = prepare_lee_input(x, 250)
    assert result.shape == (4, 3, 384)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(x, before)
    with pytest.raises(ValueError, match="observed C3/Cz/C4"):
        prepare_lee_input(x[:, :2], 250)


def test_arm_style_and_riemannian_models_can_fit_controlled_lateral_covariance():
    pytest.importorskip("pyriemann")
    rng = np.random.default_rng(149)
    t = np.arange(750) / 250
    labels = np.asarray(["left", "right"] * 12)
    x = []
    for label in labels:
        amplitude = [3, 15] if label == "left" else [15, 3]
        trial = np.asarray(amplitude)[:, None] * np.sin(2*np.pi*10*t + rng.uniform(0, 6))
        x.append(trial + rng.normal(0, .8, trial.shape))
    x = np.asarray(x)
    for factory in focused_factories(250).values():
        model = factory().fit(x[:16], labels[:16])
        predicted = model.classes_[model.predict_proba(x[16:]).argmax(axis=1)]
        assert np.mean(predicted == labels[16:]) > .9


def test_unreviewed_arm_pickle_is_refused_before_deserialization(tmp_path):
    path = tmp_path / "eeg_physionet_classifier.pkl"
    path.write_bytes(pickle.dumps(dict(filters="unexpected")))
    with pytest.raises(ValueError, match="checksum"):
        load_arm_arrays(path)


def test_numeric_arm_inference_uses_log_normalized_variance():
    fs, t = 250, np.arange(750)/250
    x = np.stack([np.stack([(c+1)*np.sin(2*np.pi*(8+c)*t) for c in range(5)])] * 2)
    arrays = dict(filters=np.eye(5)[:4], coef=np.ones((1, 4)), intercept=np.zeros(1))
    p = frozen_arm_probabilities(x, fs, arrays)
    assert p.shape == (2, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_allclose(p[0], p[1])
    assert p[0, 0] > .9
    with pytest.raises(ValueError, match="observed C3/C4/Cz/P3/P4"):
        frozen_arm_probabilities(x[:, :2], fs, arrays)


def test_downloaded_eegnet_is_frozen_and_independent_of_target_batch():
    pytest.importorskip("torch")
    pytest.importorskip("braindecode")
    checkpoint = Path("models/eeg/external/Lee2019_MI/model-params.pkl")
    if not checkpoint.exists():
        pytest.skip("Optional pinned checkpoint has not been downloaded")
    embedding = load_lee_embedding(checkpoint)
    assert not embedding.training
    assert not any(p.requires_grad for p in embedding.parameters())
    x = np.random.default_rng(149).normal(size=(3, 3, 750))
    all_features = lee_features(embedding, x, 250)
    single_features = lee_features(embedding, x[:1], 250)
    np.testing.assert_allclose(all_features[:1], single_features, rtol=1e-5, atol=1e-5)
