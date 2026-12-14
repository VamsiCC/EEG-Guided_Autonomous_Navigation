# Saved models and experiments

Use the exact model identified in the [live demo guide](../docs/live_demo.md).

| Artifact | Purpose |
| --- | --- |
| [pilot_csp.pkl](eeg/montage_20261208_squeeze01/pilot_csp.pkl) | **Selected ball-squeezing CSP + LR demo model** |
| [pooled_csp.pkl](eeg/montage_20261208_squeeze01/pooled_csp.pkl) | Earlier pooled CSP + LR comparison model |

The [original pilot results](eeg/montage_20261208_squeeze01/results.json)
are tied to [the 30-trial December 8 recording](../data/eeg/motor_8CH_20261208_squeeze/run01).
The [pilot's independent evaluation](eeg/montage_20261208_squeeze01/pilot_validation_run02.json)
and [pooled model validation](eeg/montage_20261208_squeeze01/pooled_validation_run03.json)
preserve the cross-session results as well.

Other tracked artifacts under `eeg/` preserve historical analyses,
training reports and external checkpoints for reproducibility.
New experiment outputs are Git-ignored by default. See
[model results](../docs/results.md) for performance and limitations.

The selected model expects C3, Cz, C4 at 250 Hz, a three-second input
window, and compatible preprocessing. Only load trusted pickle files
in a compatible Python environment.
