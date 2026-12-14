# EEG recordings

The files in `eeg/` are labeled EEG trials saved as compressed NumPy `.npz`
files. Each trial contains voltage samples, timestamps, labels and acquisition
metadata. New recordings are Git-ignored by default.

| Folder | Purpose |
| --- | --- |
| `motor_session01/`, `motor_session02/` | Early full-montage calibration |
| `motor_C3_C4_session01/` | Focused motor-area training |
| `motor_C3_C4_validation01/` | Separate focused validation |
| `motor_C3_C4_20261203_train/run01/` | Calibration with pre-cue baseline |
| `session01/`, `timing_check02/` | Early diagnostic recordings, not the selected demo's calibration |
| [`motor_8CH_20261208_squeeze/run01/`](eeg/motor_8CH_20261208_squeeze/run01) | **30-trial ball-squeezing recording used for the 78.89% pilot** |

The December 8 run01 recording contains 10 LEFT, 10 RIGHT and 10 REST
trials of eight-channel EEG at 250 Hz. The selected model uses C3, Cz and C4;
quality screening retained 10 LEFT, 9 RIGHT and 10 REST. Grouped
within-session cross-validation achieved 78.89% balanced accuracy (80.00%
LEFT recall, 77.78% RIGHT recall). This does not establish independent-session
accuracy. The [original experiment results](../models/eeg/montage_20261208_squeeze01/results.json)
and [independent validation](../models/eeg/montage_20261208_squeeze01/pilot_validation_run02.json)
document the evidence.

Other local sessions are not included in a fresh clone unless explicitly committed. See [the collection guide](../docs/eeg_data_collection.md) and
[the current calibration protocol](../docs/live_demo.md).

Do not publish new participant recordings without appropriate permission.
Keep untouched validation sessions separate from training.
