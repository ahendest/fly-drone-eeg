# 🧠 BCI Environment — Astra 2025

A practical Brain-Computer Interface (BCI) workspace for the BrainBit EEG device. It focuses on real-time EEG streaming, blink detection (event-based and feature-based), data collection, and visualization — with optional DJI Tello drone control.

## ✨ What this repo does
- 📡 Connects to BrainBit, checks electrode quality, and streams 4-channel EEG at 250 Hz.
- 👁️ Detects blinks in real time using a baseline-free event detector or a baseline-based feature pipeline.
- 🧪 Runs structured experiments to collect labeled REST/BLINK data.
- 📈 Visualizes live signals and recorded CSV sessions.
- 🛩️ (Optional) Maps blink sequences to DJI Tello takeoff/land commands.

## 🗂️ Project layout (where to look)
- `bci/` — Core pipeline: connection, signal buffering, event-based blink detector.
- `bci/blink_detection/` — Data collection and feature-based blink detection utilities.
- `brainbit/session/` — Device connection, recorder, live visualizer, and end-to-end workflow.
- `brainbit/visualization/` — Tools for viewing and plotting experiment CSV files.
- `scripts/` — Compatibility wrappers and the real-time baseline detector runner.
- `tests/` — Validation scripts for preprocessing and classification on CSV data.
- `logs/`, `data/realtime_recording_run/`, `eeg_recording_*.csv` — Run artifacts and recordings.

## 🧰 Setup
1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

✅ Note: BrainBit support relies on `pyneurosdk2` (provides the `neurosdk` module). Make sure the device drivers/SDK are installed for your OS.

## 🚀 Quick starts

### 1) Live EEG session (stream + plot + record)
```bash
python brainbit/session/workflow.py
```
- Starts scanning, connects to BrainBit, streams EEG, and opens a live plot.
- Saves a CSV recording like `eeg_recording_YYYYMMDD_HHMMSS.csv`.
- Update the hardcoded serial in `brainbit/session/workflow.py` if needed.

### 2) Baseline-free blink detection (event-based)
```bash
python bci/detector.py <SERIAL>
```
- Uses a spike detector on the T3 channel to detect blinks in real time.
- Shows `REST` vs `BLINK` and keeps a live blink counter.
- Optional drone control: double blink = takeoff, triple blink = land.
- Set `BCI_DEBUG=0` to reduce logging noise.

### 3) Baseline-based blink detection (feature-based)
```bash
python scripts/realtime_run.py
```
- Performs baseline calibration, extracts EEG features, and detects blinks.
- Useful when you want a more stable, feature-driven detector.
- Saves debug output to `data/realtime_recording_run/` (created on first run).

### 4) Collect labeled data (REST vs BLINK experiment)
```bash
python bci/blink_detection/blink_experiment.py
```
- Runs a 5-minute experiment with alternating 5-second windows.
- Automatically saves labeled CSV data for training/analysis.

### 5) Visualize a recording or experiment file
```bash
python brainbit/visualization/view_experiment.py path/to/file.csv
```
- Interactive menu or CLI flags like `--plot full` or `--plot windows`.
- Supports saving plots with `--save`.

## ✅ Validation & tests
These are analysis scripts that expect CSV recordings in the repo root:

```bash
python tests/test_preprocessing.py quick
python tests/test_preprocessing.py compare
python tests/test_classification.py quick
```

You can also run `pytest`, but note that the scripts may open matplotlib windows.

## 🧾 Data & logs
- `eeg_recording_*.csv` — Raw EEG recordings captured by `SignalRecorder`.
- `data/realtime_recording_run/` — Debug CSVs written by `scripts/realtime_run.py`.
- `realtime_recording_run/` — Sample debug recordings already in the repo.
- `logs/sdk_log.log` — SDK log output.

## ⚙️ Tuning & configuration
- Event-based thresholds: `bci/event_detector.py`, `bci/detector.py`.
- Feature windows & filters: `bci/preprocessing_fixed.py`.
- Baseline thresholds: `scripts/realtime_run.py`, `bci/blink_detection/enhanced_blink_detector.py`.

## 🧯 Safety note (drone control)
If DJI Tello control is enabled, double blinks trigger takeoff and triple blinks trigger landing. Test in a safe area with prop guards, or disable drone control in `bci/detector.py` by setting `enable_drone=False`.
