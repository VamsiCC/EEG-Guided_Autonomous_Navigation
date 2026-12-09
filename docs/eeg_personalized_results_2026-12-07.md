# Personalized motor imagery models, December 7, 2026

Target: at least 80% balanced accuracy, with both LEFT and RIGHT recall at least 80% on a fresh recording. The experiments below use recorded C3/C4 (CH1/CH3) EEG from participant01. The task is binary motor imagery with REST trials scored as idle controls. No REST trials are used to train the direction classifiers.

## Dataset and evaluation

- Earlier `motor_C3_C4_session01`: 59 of 90 trials passed the existing timing and amplitude screening (21 LEFT, 21 RIGHT, 17 REST).
- December 3 `motor_C3_C4_20261203_train/run01`: 52 of 60 passed (17 LEFT, 18 RIGHT, 17 REST). Of those, 42 have usable pre-cue baselines (15 LEFT, 14 RIGHT, 13 REST).
- Both recordings use 250 Hz, 3-second task windows, the same participant, channel mapping, GUI filtering, and 0.5-second cue delay.
- All six classifiers are evaluated in identical five-fold cue-block-grouped splits on the 42 paired trials. The five classifiers that need only task EEG are also evaluated on 111 trials across both recordings, using both grouped five-fold CV and leave-one-session-out evaluation.
- Every learned transform and network is trained afresh within each fold. All sessions have been inspected previously, so this is a retrospective comparison. The numerical winner needs prospective validation.

## Six-model comparison on 42 paired trials

| Model | Balanced accuracy | LEFT recall | RIGHT recall | Confident direction coverage at 0.8 |
| --- | ---: | ---: | ---: | ---: |
| CSP + Logistic Regression | 51.9% | 46.7% | 57.1% | 0.0% |
| Filter Bank CSP | 51.9% | 46.7% | 57.1% | 0.0% |
| Riemannian Tangent Space + Logistic Regression | 59.0% | 46.7% | 71.4% | 0.0% |
| EEGNet from scratch | 58.8% | 53.3% | 64.3% | 0.0% |
| EEGNet fine-tuned | 66.4% | 40.0% | 92.9% | 3.4% |
| Baseline-relative log band power + Logistic Regression | 34.8% | 26.7% | 42.9% | 10.3% |

Fine-tuned EEGNet correctly classified 6/15 LEFT and 13/14 RIGHT trials. Its confusion matrix is shown below.

| Actual / predicted | LEFT | RIGHT |
| --- | ---: | ---: |
| LEFT | 6 | 9 |
| RIGHT | 1 | 13 |

Only one direction trial reached the 0.8 threshold. The baseline-relative classifier generated confident direction candidates on 3/13 REST trials. The other five produced none on this small REST pool.

## Larger training pool and generalization

| Model | Grouped CV, 111 trials | Leave-one-session-out | Cross-session LEFT recall | Cross-session RIGHT recall |
| --- | ---: | ---: | ---: | ---: |
| CSP + Logistic Regression | 48.1% | 48.4% | 78.9% | 17.9% |
| Filter Bank CSP | 53.2% | 52.0% | 55.3% | 48.7% |
| Riemannian Tangent Space + Logistic Regression | 50.6% | 47.3% | 86.8% | 7.7% |
| EEGNet from scratch | 42.6% | 48.0% | 42.1% | 53.8% |
| EEGNet fine-tuned | 52.7% | 50.3% | 23.7% | 76.9% |

The fine-tuned network predicts predominantly RIGHT. Its leave-one-session-out confusion matrix is [[9, 29], [9, 30]] (actual rows and predicted columns in LEFT, RIGHT order). Filter Bank CSP has the highest pooled cross-session result, but generates confident direction candidates on 7/34 REST trials. No model meets the 80% target. The latest-session result is insufficient evidence for choosing a live decoder. The results suggest weak and/or unstable task separation across sessions, though they do not independently identify the cause.

## Implementation

- Both neural models use Braindecode EEGNetv4 with 2 observed channels and 384 samples at 128 Hz, fixed 40 epochs, Adam at learning rate 0.001, class-weighted NLL loss, dropout 0.25, weight decay 0.0001 and seed 149. EEGNet from scratch starts from initialized weights. Fine-tuning starts from the checksummed Lee2019 checkpoint, retaining C3/C4 spatial kernel entries, resetting the classification head and batch normalization running statistics, and training all layers. This is a two-channel transfer adaptation because the focused recordings lack Cz.
- Filter Bank CSP uses fixed 7–12, 12–16, 16–22 and 22–30 Hz bands. The baseline-relative model uses task minus pre-cue log band power in each channel and band.
- Fitted exploratory models are saved after CV. The five task-only models are fitted to 77 direction trials across both recordings and the baseline-relative model to 29 paired direction trials. These are offline artifacts for further investigation.

## Reproduce

```bash
source .venv/bin/activate
python -m pip install -r requirements-eeg-external.txt
python -m src.eeg.personalized_compare \
  --older data/eeg/motor_C3_C4_session01 \
  --latest data/eeg/motor_C3_C4_20261203_train \
  --output models/eeg/personalized_reproduction01
```

Use a new output directory. The actual output from this run is `models/eeg/personalized_20261207_01/` with six fitted models, `results.json` (confusion matrices, probabilities, folds, files and package versions), and `report.md`. The two neural checkpoints store tensor state dictionaries. All models need their declared preprocessing and have not been integrated into live navigation.

## Next experiment

Prioritize a new, independently recorded calibration/validation session with stable C3 and C4 contact and consistent kinesthetic imagery. Collect short randomized blocks with pre-cue baselines and breaks. Check motor imagery separation and cross-session stability. Compare personalized fine-tuned EEGNet and the simpler CSP/Riemannian models on fixed folds, then freeze the candidate and test on a fresh recording. Verify both recalls, idle false candidates, selection coverage and complete selection latency before connecting the classifier to navigation.
