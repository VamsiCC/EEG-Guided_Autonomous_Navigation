# BrainNav EEG project handoff
Updated December 3, 2026 · UC Berkeley EECS 149 · Demo December 17, 3–6 p.m. Pacific

## Resume here

I’m building an EEG interface that lets me choose one of two destinations for a TurtleBot. I want to imagine opening and closing my LEFT hand for destination A and my RIGHT hand for destination B. REST means no selection. The TurtleBot’s navigation and obstacle avoidance are already working according to my team. I have access to the headset today. The work I need help with is getting reliable EEG choices, measuring them honestly, and connecting a confirmed choice to our robot.

Start by checking whether I’ve collected a new recording since this handoff. At the time of writing, the last completed focused recordings were `motor_C3_C4_session01` and `motor_C3_C4_validation01`. The next step is a nine-trial recording with a saved rest period before each cue. If the files are available, inspect them before asking me to record more. I prefer concrete commands and plain-language explanations of what the numbers mean.

## Equipment and software

- OpenBCI Cyton in 8-channel mode at 250 Hz, connected to a Mac via the USB serial dongle. The GUI reads the board and publishes an LSL stream. Python reads that stream, records trials, and trains the classifiers. We used the OpenBCI motor imagery guide for the setup. The training implementation is in Python with SciPy and scikit-learn.
- Confirmed channel order from CH1 to CH8 is **C3, Cz, C4, P3, Pz, P4, O1, O2**. The focused recordings select **CH1 = C3** and **CH3 = C4** from the eight-channel outlet. One ear clip provides the bottom SRB2 reference. A separate FPz electrode connects to bottom BIAS. The user confirmed the wiring. Impedances previously measured about 24 kΩ on CH1 and 26 kΩ on CH3.
- GUI settings used for these recordings are notch 60 Hz and band-pass 5–50 Hz. In the Networking widget, use LSL, Stream 1 TimeSeries, name `obci_eeg1`, type EEG, Filters On. Set Streams 2 and 3 to None. Start both board streaming and LSL streaming. Turn all Ω impedance tests off for recording.
- Earlier problems included no outlet when Networking was set to Serial, multiple duplicate outlets, timestamp gaps, and strong 60 Hz interference. Later measurements reached about 250 Hz with timing checks passing. The focused runs had zero timing retries. Signal quality screening still rejected some trials.

## Recordings and results

Each focused imagery window has two channels × 750 samples (3 seconds). Trials are cued LEFT, RIGHT, or REST. The binary models learn from LEFT and RIGHT. REST trials measure how often the model proposes a direction while the wearer is idle.

| Local folder under data/eeg | Saved trials | Accepted after quality screening |
|---|---:|---|
| motor_C3_C4_session01 | 90, 30 per class | 21 LEFT, 21 RIGHT, 17 REST |
| motor_C3_C4_validation01 | 30, 10 per class | 8 LEFT, 9 RIGHT, 8 REST |

The validation run ended on a REST cue and contains all three classes. Both recordings lack an immediately preceding saved rest baseline. The older full-montage runs `motor_session01` and `motor_session02` each saved 90 trials and were used for tests that needed additional electrode sites.

| Model trained on the focused recording | Balanced accuracy in grouped training cross-validation | Result on the separate, previously inspected validation recording |
|---|---:|---|
| Common spatial patterns (CSP) + logistic regression | 57.1% | 50.0% balanced, predicted LEFT on all 17 direction trials |
| CSP + shrinkage linear discriminant analysis (LDA) | 57.1% | Not separately reported |
| Frequency band powers + shrinkage LDA | 42.9% | Not separately reported |
| Riemannian minimum distance to mean | 57.1% | Not separately reported |
| Riemannian tangent-space features + logistic regression | 61.9% | 55.6% balanced, 9 of 17 correct |
| Arm-project-style CSP + LDA adapted to two channels | 45.2% | Not separately reported |

**How to read the 55.6%.** The tangent-space model recognized 8/8 LEFT trials and 1/9 RIGHT trials. Balanced accuracy averages those two recognition rates. It guessed LEFT 16 times and was correct on eight of those guesses. Its LEFT precision was 50%. At a model score threshold of 0.8 it produced zero confident direction windows in that validation run. No successful robot trips were measured by this test. The user asked if LEFT worked perfectly or if we should train only RIGHT. The counts support collecting balanced data and evaluating both directions in a new recording.

The reference CSP pipeline filters 7–30 Hz, estimates spatial filters on the training trials, and uses the resulting log-power features in logistic regression. We kept each original randomized cue block within one fold and fitted model transformations on the training side. The original three-method comparison had a selection-adjusted permutation p-value of 0.38. That result applies only to those three methods. C4 amplitude shifted between recordings even during REST. The cause remains open. Keep sensor placement, settings, and imagery instructions consistent while investigating.

## External models already reviewed

| Project | Published result | What we measured locally |
|---|---|---|
| cuevase/neuromotion | 64.7% ± 6.7% binary cross-validation | The inspected tree lacked trained weights. Adapted its Riemannian methods on C3/C4. Tangent-space results are above. |
| Carter-Lawrence/EEGDrone | 67.75% LEFT/RIGHT and 75.2% MOVE/REST | Checkpoints omitted. Its six-site montage requires FC3, FCz and FC4, which our recordings lack. No local score. |
| PierreGtch/EEGNetv4 | Lee2019 transfer reported LEFT/RIGHT AUC of 0.822 and 0.932 on two target datasets with 32 target trials per class | Tested actual frozen weights plus a locally trained logistic head using C3/Cz/C4 in older recordings. Historical audit balanced accuracy was 49.0%. |
| milli-24/bci-arm-control | 77.0% ± 8.1% personal EEG and 71.1% ± 14.2% PhysioNet EEG. Its 95.9% figure was for muscle activity (EMG). | Tested both provided EEG classifiers on an older five-channel recording. Balanced accuracies were 51.8% and 50.0%. |

The two-, three-, and five-channel experiments used different accepted trials. Within the focused pool, tangent-space cross-validation beat the reference by two correct predictions out of 42. Prospective validation remains outstanding.

## Next headset session

Replace `XXXX` with your macOS username. Use `participant01` for the same wearer. Run from the project checkout that contains the December 3 changes.

```bash
cd /Users/XXXX/EEG-Guided_Autonomous_Navigation
source .venv/bin/activate
python -m src.eeg streams
python -m src.eeg check --stream-name obci_eeg1 --channels 1 3 \
  --warmup-seconds 20 --windows 3 --spectral
```

With stable timing near 250 Hz and usable channels, start the practice block. Keep your gaze centered, jaw relaxed, and both hands still. During RELAX or REST, relax both hands. On LEFT or RIGHT, imagine **feeling** the cued fingers curl and release. Use the same imagined motion on both sides.

```bash
python -m src.eeg collect \
  --stream-name obci_eeg1 --subject participant01 \
  --channels 1 3 --channel-names C3 C4 \
  --input-filtering gui-5-50-notch60 --warmup-seconds 20 \
  --rest-seconds 3 --baseline-seconds 2 --trials-per-class 3 \
  --output data/eeg/motor_C3_C4_20261203_smoke01
```

After the nine trials, inspect accepted and rejected counts, warnings, shapes and timestamps. Expected shapes are (2, 500) for the resting baseline and (2, 750) for the imagery window. The last baseline timestamp must precede the cue, and imagery samples should follow the cue. The verification snippet is in `docs/demo_plan.md`. Nine trials check acquisition and timing.

If the recording checks out, rerun the collection command with `--trials-per-class 20` and `--output data/eeg/motor_C3_C4_20261203_train/run01`. That yields 60 saved trials before quality screening. Use a fresh output directory for each run. Analyze the first block before recording more.

```bash
python -m pip install -r requirements-eeg-analysis.txt
python -m src.eeg analyze \
  --data data/eeg/motor_C3_C4_20261203_train \
  --output models/eeg/analysis_C3_C4_20261203_new01 \
  --folds 5 --permutations 199
```

Review both direction recalls, false directions during REST, how often confidence is high enough to act, and how signal power changes from baseline. The existing classifier analysis uses imagery windows. Saving the baseline enables a separate signal comparison. Freeze the model choice before scoring a fresh recording outside the training folder.

## Deadline and integration

- **December 7** is a team decision point for whether fresh data supports left-hand versus right-hand imagery. If recognition remains strongly one-sided, a backup discussed was a screen that highlights A and B in turn. The user would imagine movement when the intended destination is highlighted. That would require separately testing imagery versus rest, especially false selections. It was proposed as a contingency. The user has not chosen it.
- **December 8–10** was proposed for freezing the model and evaluating a fresh recording. Suggested team targets were 80% balanced accuracy and at least 70% recall on each side, with 30 accepted trials per direction. The achieved results are listed above.
- **December 11–16** was proposed for end-to-end checks and rehearsal. The Python interface can publish a left/right candidate on `/bci/destination_candidate`. Confirm which interface the deployed TurtleBot consumes and how a selection is confirmed before using it to dispatch a goal. Check wrong destinations, idle activations, timeouts and selection delay.
- **December 17** is the demo. The user reports robot navigation complete. Reliable EEG selection and an end-to-end confirmed EEG trip are still open.

## Where to find the work

The checkout name is `EEG-Guided_Autonomous_Navigation`. Core project files are `src/eeg/__main__.py`, `model.py`, `stream.py`, `signal.py`, `analysis.py`, and `external_compare.py` in the same package. The user guides are `docs/eeg_data_collection.md`, `docs/architecture.md`, `docs/demo_plan.md`, `docs/eeg_results_2026-12-03.md`, and `docs/external_models_review.md`.

Detailed reports are under `models/eeg/analysis_C3_C4_20261203_01/` and `models/eeg/external_comparison_20261203_02/`. The previous software test run passed 50 tests. The December 3 code and documentation changes were still uncommitted when this handoff was prepared. The recordings and generated models are ignored by Git. To analyze the actual signals in a different chat, use the same workspace or attach the relevant trial files separately. This file carries the conversation context, commands and measured results.

Repository: https://github.com/VamsiCC/EEG-Guided_Autonomous_Navigation
OpenBCI reference: https://docs.openbci.com/Deprecated/MotorImagery/
Initial example: https://github.com/Sentdex/BCI
