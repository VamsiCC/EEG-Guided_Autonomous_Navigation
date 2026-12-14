# December 3 EEG analysis

## What was run

The three fixed binary pipelines were compared using the 59 accepted trials
from `data/eeg/motor_C3_C4_session01`: 21 LEFT, 21 RIGHT, and 17 REST. Each model
learned only LEFT/RIGHT; REST was an idle control. There were 31 rejected files
among the original 90 recordings. Source recordings were preserved.

Five identical grouped folds kept each original randomized cue block wholly
within one fold. Rejected files did not change block numbering. CSP, scaling,
and the classifier were fitted inside each training fold. No feature/band
search was performed on the historical validation recording.

## Training-only comparison

| Model | Pooled balanced accuracy | LEFT recall | RIGHT recall | Direction coverage at score 0.8 |
| --- | ---: | ---: | ---: | ---: |
| CSP + logistic regression (`csp`) | 57.1% | 47.6% | 66.7% | 0% |
| CSP + shrinkage LDA (`csp-lda`) | 57.1% | 47.6% | 66.7% | 0% |
| Band power + shrinkage LDA (`bandpower-binary`) | 42.9% | 47.6% | 38.1% | 4.8% |

CSP/logistic regression won by the fixed tie-breaking order. A 199-permutation
test shuffled accepted direction labels within original cue blocks, kept
REST fixed, and recomputed the best of all three model scores each time.
Its selection-adjusted p-value was **0.38**. Fifteen blocks contained both
accepted direction labels and could exchange labels. The observed best score
does not establish above-chance decoding on this screened training pool.

These are pooled out-of-fold window scores, not independent-session accuracy
or complete destination-selection performance. They are not directly
interchangeable with older reports that used different splits/data pools.

## Historical recording audit

Only after selecting and fitting the winning method was the previously
inspected `motor_C3_C4_validation01` recording loaded. It contained 17 accepted
direction trials and eight accepted REST trials. The chosen model again
predicted LEFT for all direction trials: 8/17 correct, 47.1% raw accuracy,
50% balanced accuracy. At threshold 0.8 it emitted no candidate windows.

This is a retrospective audit of a known recording, not a new blind test.
The zero REST false-candidate rate reflects abstention and does not prove a
learned rest detector. The binary models have no learned REST class.

## Signal observations

Median 7–30 Hz standard deviation among accepted trials:

| Recording / task | C3, µV | C4, µV |
| --- | ---: | ---: |
| Training LEFT | 0.85 | 8.30 |
| Training RIGHT | 0.83 | 7.16 |
| Training REST | 0.87 | 7.30 |
| Historical audit LEFT | 0.93 | 12.81 |
| Historical audit RIGHT | 1.04 | 13.63 |
| Historical audit REST | 0.97 | 14.96 |

LEFT and RIGHT overlap substantially in the plotted mu/beta powers. C4 power
also changes across recordings in all task conditions. That supports checking
recording stability, contact/reference conditions, and task consistency;
it does not identify a specific wiring fault or prove an absence of useful
brain activity. Standard deviation differences alone are not a decoder or a
physiological diagnosis.

Neither old recording includes saved pre-cue relaxation samples. They support
comparisons of task epochs and separate REST trials, but cannot reconstruct
each imagery trial's immediate pre-cue baseline.

## Deliverables and next action

The reproducible command is in [the demo work plan](archive/demo_plan_2026-12-03.md). The detailed
local artifacts are in `models/eeg/analysis_C3_C4_20261203_01/`:

- `report.md` and `results.json`, including exact folds, input checksums, and scores.
- `training_trials.csv` and `audit_trials.csv`, including channel measurements.
- Model comparison, spectra, representative traces, quality-over-time plots,
  and feature distributions.
- `selected_model.pkl`, an exploratory model fitted only to training directions.

The next recording should retain two seconds of pre-cue rest, begin with a
nine-trial recording check, and continue in short runs only after signal
inspection. See [today's commands and milestones](archive/demo_plan_2026-12-03.md).
