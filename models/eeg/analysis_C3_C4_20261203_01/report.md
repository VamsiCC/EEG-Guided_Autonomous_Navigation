# EEG signal and model comparison

Exploratory offline analysis. Model selection uses training-only grouped CV. The historical audit recording is not a new blind test.

Training directory: `data/eeg/motor_C3_C4_session01`. Channels: ['C3', 'C4'].

## Data screening

| Recording | Saved | Accepted | Rejected |
| --- | ---: | ---: | ---: |
| training | 90 | 59 | 31 |
| historical_audit | 30 | 25 | 5 |

Median 7–30 Hz standard deviation among accepted trials (µV):

| Recording / task | C3 | C4 |
| --- | ---: | ---: |
| training / left | 0.85 | 8.30 |
| training / right | 0.83 | 7.16 |
| training / rest | 0.87 | 7.30 |
| historical_audit / left | 0.93 | 12.81 |
| historical_audit / right | 1.04 | 13.63 |
| historical_audit / rest | 0.97 | 14.96 |

## Identical-fold binary comparison

LEFT/RIGHT are learned classes; REST is an idle control. Scores below are out-of-fold window results, not complete selection performance.

| Method | Balanced accuracy | LEFT recall | RIGHT recall | Direction coverage at 0.8 | REST false candidates at 0.8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| csp | 57.1% | 47.6% | 66.7% | 0.0% | 0.0% |
| csp-lda | 57.1% | 47.6% | 66.7% | 0.0% | 0.0% |
| bandpower-binary | 42.9% | 47.6% | 38.1% | 4.8% | 0.0% |

Selected by pooled training CV: **csp** (ties follow the fixed method order).
Selection-adjusted permutation p-value: **0.380** using 199 within-block permutations.
The maximum over all three models is recomputed under every permutation. This tests the fixed comparison on this screened training pool; it does not establish performance on a new recording.

## Previously inspected recording audit

The CV-selected model scored **50.0% balanced accuracy** on 17 direction trials.
Confusion matrix (actual rows, predicted columns, LEFT then RIGHT): `[[8, 0], [9, 0]]`.
No other model was selected using this recording. Do not use this known recording repeatedly to tune the winner.

## Interpretation and next recording

A numerical CV winner is not automatically a useful decoder. Require prospective recording evaluation, both direction recalls, candidate coverage, idle false activations, and complete-selection latency before robot dispatch.
Usable pre-cue baselines in the training recording: **0**. Old files without these samples cannot provide trial-specific pre-cue ERD estimates.
Next collection should retain a two-second pre-cue baseline, keep GUI/filter/contact/task settings consistent, and use short runs with breaks. Baseline fields are diagnostic; these three classifiers still use imagery windows alone.

## Artifacts

- [Machine-readable results](results.json)
- [Per-trial/channel measurements](training_trials.csv)
- [Model comparison and label null](model_comparison.png)
- [Motor-band feature distributions](feature_separation.png)
- [Input quality over time](quality_training.png)
- [Class spectra](spectra_training.png)
- [Representative trial traces](traces_training.png)
- `selected_model.pkl`: fitted on accepted training direction trials only; exploratory, not approved for robot dispatch.

## Reproducibility and limits

`results.json` lists package versions, folds, file checksums, selected parameters, all out-of-fold scores, and permutation results. All spatial filters/scalers/classifiers are fitted inside each training fold. Each cue block stays wholly within one fold. The method set, bands, and score threshold are fixed rather than searched on the audit recording.
Amplitude screening does not prove physiological signal validity. PSD/feature differences can also reflect contact, reference, motion, or other artifacts. Post-cue-only files do not support continuous time-frequency maps across cue onset.
