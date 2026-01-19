# Agent Notes

## Repo purpose
This repository implements a BrainBit EEG workflow for real-time blink detection, data collection, and visualization. It supports both event-based (baseline-free) and feature-based pipelines, with optional DJI Tello control.

## Key entry points
- `bci/detector.py`: baseline-free real-time blink detector (optional drone control).
- `scripts/realtime_run.py`: baseline-based detector with preprocessing and calibration.
- `bci/blink_detection/blink_experiment.py`: labeled REST/BLINK data collection.
- `brainbit/session/workflow.py`: connect + stream + visualize + record.
- `brainbit/visualization/view_experiment.py`: plot and inspect recorded CSV data.

## Hardware assumptions
- BrainBit device via `pyneurosdk2` (`neurosdk` module).
- 4 EEG channels at 250 Hz: O1, O2, T3, T4.
- DJI Tello control is optional and only active if `djitellopy` is available.

## Data locations
- `eeg_recording_*.csv`: raw EEG recordings captured by `SignalRecorder`.
- `data/realtime_recording_run/`: debug recordings from `scripts/realtime_run.py`.
- `realtime_recording_run/`: sample debug recordings already in the repo.
- `logs/sdk_log.log`: SDK logs.

## Testing and validation
- `python tests/test_preprocessing.py quick|compare|all`
- `python tests/test_classification.py quick|all|<file.csv>`
- `pytest` runs these scripts but may open matplotlib windows.

## Modification tips
- If you change sampling rate or channel order, update `bci/preprocessing_fixed.py`, `bci/signal_processing.py`, and any detection thresholds.
- When changing blink thresholds or feature definitions, validate against at least one CSV recording and update the README if behavior changes.
