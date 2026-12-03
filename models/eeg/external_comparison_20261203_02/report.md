# External EEG model experiments

Exploratory results on historical recordings. Different channel/recording pools cannot be ranked together. Architecture adaptations are not the original authors' fitted weights. No model here has been prospectively validated for this wearer.

## focused

Recording: `data/eeg/motor_C3_C4_session01`.
Accepted counts: `{'left': 21, 'rest': 17, 'right': 21}`.

| Method | Balanced direction accuracy | LEFT recall | RIGHT recall | Direction coverage at 0.8 |
| --- | ---: | ---: | ---: | ---: |
| existing_csp_logistic | 57.1% | 47.6% | 66.7% | 0.0% |
| neuromotion_style_mdm | 57.1% | 47.6% | 66.7% | 2.4% |
| neuromotion_style_tangent_lr | 61.9% | 42.9% | 81.0% | 2.4% |
| arm_style_csp_lda | 45.2% | 19.0% | 71.4% | 0.0% |

Previously inspected audit: `data/eeg/motor_C3_C4_validation01`.
Balanced accuracy: 55.6%; confusion matrix LEFT/RIGHT: `[[8, 0], [8, 1]]`.
This is not a new blind test or evidence of a validated selection system.

## central_three

Recording: `data/eeg/motor_session01`.
Accepted counts: `{'right': 22, 'left': 23, 'rest': 23}`.

| Method | Balanced direction accuracy | LEFT recall | RIGHT recall | Direction coverage at 0.8 |
| --- | ---: | ---: | ---: | ---: |
| existing_csp_logistic | 30.9% | 39.1% | 22.7% | 0.0% |
| frozen_Lee2019_embedding_lr | 35.9% | 21.7% | 50.0% | 8.9% |

Previously inspected audit: `data/eeg/motor_session02`.
Balanced accuracy: 49.0%; confusion matrix LEFT/RIGHT: `[[10, 5], [11, 5]]`.
This is not a new blind test or evidence of a validated selection system.

- Use observed C3/Cz/C4 from old full montage, not focused two-channel recordings
- Frozen pretrained embedding; newly fitted target logistic head inside each fold
- 0.5–40 Hz filter cannot restore <5 Hz removed by upstream GUI filtering
- Resample 250 to 128 Hz; 384 observed samples, no artificial extra samples
- Local task epochs begin after cue delay; original pretraining used cue-relative epochs

## frozen_arm

Recording: `data/eeg/motor_session02`.
Accepted counts: `{'rest': 14, 'right': 16, 'left': 14}`.

| Method | Balanced direction accuracy | LEFT recall | RIGHT recall | Direction coverage at 0.8 |
| --- | ---: | ---: | ---: | ---: |
| eeg_physionet_classifier.pkl | 51.8% | 78.6% | 25.0% | 10.0% |
| eeg_s2_personal_classifier.pkl | 50.0% | 100.0% | 0.0% | 100.0% |

- Observed five-channel subset from old full montage
- 1–40 Hz epoch filter applied to existing 5–50 Hz GUI-filtered data; missing low frequencies cannot be restored
- Existing three-second task windows differ from the source protocol; frozen-weight transfer audit only

## Limits and reproducibility

Focused and central-three model heads use grouped training-only CV. CSP/covariance references/scalers/classifier heads are fitted only inside training folds. The EEGNet feature extractor is pretrained on public data, frozen, and in evaluation mode; no target batch statistics are updated.
The frozen arm section uses the provided filters and numeric LDA coefficients without target fitting. Its inputs are the observed five-electrode subset of the older recording. Threshold scores are uncalibrated; zero idle false candidates with zero coverage is not a learned rest detector.
The expanded model comparison has no new selection-adjusted significance claim. The earlier three-model permutation p-value does not apply to this expanded search.
[results.json](results.json) contains input checksums, exact folds, preprocessing notes, package versions, confusion matrices, and idle-window metrics. See `docs/external_models_review.md` for the four project reviews and reproduction commands.
