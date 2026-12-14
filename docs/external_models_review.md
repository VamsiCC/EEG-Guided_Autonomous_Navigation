# External EEG models reviewed December 3, 2026

The four projects were inspected, compatible architectures were tested on our
recordings, and available weights were tested using observed electrode
subsets. None establishes a reliable decoder for this wearer yet.

## Reported results and compatibility

| Project | Author-reported result | What is available / needed |
| --- | --- | --- |
| [neuromotion](https://github.com/cuevase/neuromotion) | Binary MDM: 64.7% ± 6.7% CV. Three-class tangent-space LR: 44.5% ± 5.7%. One subject, three sessions, 290 total epochs. | Riemannian methods are useful references. The inspected Git tree contains no trained weights and omits `neuromotion.models`, which its CLI imports. We tested adapted standard pyRiemann implementations, not its absent fitted models. |
| [EEGDrone](https://github.com/Carter-Lawrence/EEGDrone) | Six-channel LEFT/RIGHT: 67.75%; MOVE/REST: 75.2%. | EEGNet-style CNNs; trained `.h5` files explicitly omitted. Inputs are FC3, FCz, FC4, C3, Cz, C4 at 160 Hz, four-second windows. Our montage lacks the frontal-central trio. No valid direct checkpoint test was possible. |
| [PierreGtch/EEGNetv4](https://huggingface.co/PierreGtch/EEGNetv4) | A collection of 12 pretrained networks, not one accuracy. For Lee2019 transfer with 32 labeled trials/class: LEFT/RIGHT AUC 0.822 on BNCI2014001 and 0.932 on Zhou2016. | Real weights available. The demonstrated model uses C3/Cz/C4 at 128 Hz and a new target classifier on frozen features. Binary results above are **AUC, not accuracy**. |
| [bci-arm-control](https://github.com/milli-24/bci-arm-control) | Personal EEG: 77.0% ± 8.1% trial-level CV; PhysioNet EEG: 71.1% ± 14.2% across 10 within-subject benchmarks. The 95.9% figure is EMG. | CSP/log-normalized-variance/LDA, with C3/C4/Cz/P3/P4. Both provided EEG checkpoints were tested on our older observed five-channel subset. |

Repository figures are author reports on other recordings and protocols. They
are not expected accuracies for our headset. EEGDrone's training script uses a
subject-grouped split; its standalone evaluation script scores everything
loaded from the configured directory, so that directory must actually contain
held-out data for an independent test.

Sources for EEGNet transfer metrics and preprocessing:
[author tutorial](https://neurotechlab.socsci.ru.nl/resources/pretrained_imagery_models/),
[supplementary tables](https://huggingface.co/PierreGtch/EEGNetv4/blob/main/results/tables_colour_full.pdf),
and [numeric results](https://huggingface.co/PierreGtch/EEGNetv4/blob/main/results/results_gp_clean.csv).

## Tests on our focused C3/C4 recording

All four methods below used the same 42 accepted direction trials, 17 idle
controls, five cue-block-grouped folds, and local 7–30 Hz preprocessing. All
target-dependent transformations were fitted inside each training fold.

| Method | Grouped CV balanced accuracy | LEFT recall | RIGHT recall |
| --- | ---: | ---: | ---: |
| Existing CSP + logistic regression | 57.1% | 47.6% | 66.7% |
| neuromotion-style Ledoit-Wolf covariance + Riemannian MDM | 57.1% | 47.6% | 66.7% |
| neuromotion-style covariance + tangent space + logistic regression | 61.9% | 42.9% | 81.0% |
| Arm-style trace-normalized CSP + normalized log variance + plain LDA | 45.2% | 19.0% | 71.4% |

The adapted methods use our available channels, epochs, and preprocessing;
they do not reproduce the original acquisition protocols. The arm adaptation
uses two CSP components rather than four because only two channels are
available in this recording.

The tangent-space method was selected by training CV before loading the
already-inspected focused validation recording. On that recording it achieved
**55.6% balanced accuracy**, 9/17 correct, recognizing all eight LEFT trials but
only **one of nine RIGHT trials**. It produced no confident direction windows
at 0.8. This does not establish a useful improvement for destination selection.

The model set has expanded since the original three-model comparison. That
comparison's permutation p-value must not be reused as significance evidence
for the new numerical winner.

## Actual Hugging Face weight test

The focused files contain no Cz samples. Missing electrodes were not filled
with zeros or substituted. Instead, C3/Cz/C4 were selected from the older
`motor_session01` full-montage recording and screened before evaluation:
23 LEFT, 22 RIGHT, and 23 REST trials remained.

The Lee2019 weights were loaded strictly with matching architecture keys and
frozen in evaluation mode. A new logistic head was fitted inside each grouped
training fold, following the author's frozen-feature transfer approach.

| Method on this older three-channel pool | Grouped CV balanced accuracy |
| --- | ---: |
| Existing CSP/logistic baseline | 30.9% |
| Frozen Lee2019 EEGNet features + target logistic head | 35.9% |

On the historical `motor_session02` audit recording, the frozen-feature model
achieved **49.0% balanced accuracy** across 31 direction trials. At threshold
0.8 it also classified five of 14 REST windows as confident directions.

This is a transfer approximation: our GUI had already removed frequencies
below 5 Hz; adding the source's 0.5–40 Hz filter cannot restore them. Our task
windows start after a cue delay. Resampling three seconds from 250 to 128 Hz
produces 384 observed samples; the frozen embedding accepts that length
without inventing a 385th sample. These mismatches and the older signal quality
limit conclusions about the architecture itself.

The weights are pinned to Hugging Face revision
`33f06d333678bbdad928055aa1ff0544e8573fea` and SHA-256
`dd2b1cffa6372daaedeb7598511dc87ae9cdb6853936f6985d13947f8327531c`.
The configuration pickle is not executed; only the tensor state dictionary is
loaded with `weights_only=True`.

## Actual arm-project weight tests

Both provided frozen EEG classifiers were tested on C3/C4/Cz/P3/P4 from
`motor_session02`, with no fitting to our labels. After fixed screening, this
pool contained 14 LEFT, 16 RIGHT, and 14 REST trials.

| Provided checkpoint | Balanced direction accuracy | LEFT recall | RIGHT recall |
| --- | ---: | ---: | ---: |
| PhysioNet EEG classifier | 51.8% | 78.6% | 25.0% |
| Personal EEG classifier | 50.0% | 100% | 0% |

The personal checkpoint also produced confident directions for all 14 REST
windows at our 0.8 score threshold. These are offline numeric predictions,
not robot commands. We used checksummed checkpoint arrays, an inert reader for
the stored LDA state, and numeric inference rather than instantiating a remote
pickled estimator. The old three-second/GUI-filtered epochs differ from the
source protocol, so these are limited transfer audits.

The two-, three-, and five-channel tables use different recordings and accepted
trial pools. Do not combine them into one winner ranking.

## Recommendation for December 17

Keep CSP/logistic regression as the reference and tangent-space logistic
regression as one experimental alternative. Finish the baseline-enabled
recording check in [the work plan](archive/demo_plan_2026-12-03.md), inspect signal stability, and
then collect fresh short runs. A new independent recording is needed before
claiming an improvement. Score both direction recalls, idle false activations,
candidate coverage, and complete selections.

If Cz contact is demonstrably usable, a future C3/Cz/C4 recording would support
a cleaner EEGNet transfer experiment. The current evidence does not justify
moving to six-channel EEGDrone acquisition or trusting someone else's personal
weights for navigation. Keep the task goal and distinguishable signal as the
priority; changing repositories has not resolved the problem in our recordings.

## Reproduce these experiments

```bash
python -m pip install -r requirements.txt
python -m src.eeg.external_compare \
  --focused data/eeg/motor_C3_C4_session01 \
  --focused-audit data/eeg/motor_C3_C4_validation01 \
  --full data/eeg/motor_session01 \
  --full-audit data/eeg/motor_session02 \
  --output models/eeg/external_comparison_reproduction01
```

Use a new output directory each time. The current artifacts are in
`models/eeg/external_comparison_20261203_02/`: `report.md` and `results.json`
include exact folds, file checksums, package versions, adaptations, and
confusion matrices. The input recordings were preserved. EEGDrone weights were
not present, so no local EEGDrone accuracy is claimed.
