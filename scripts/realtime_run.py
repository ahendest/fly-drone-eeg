#!/usr/bin/env python3
"""
Real-time blink detection with live terminal feedback.
Shows "BLINKING" or "REST" status in real-time based on preprocessed EEG features.
"""

import os
import sys
import time
import numpy as np
import csv
from datetime import datetime

# Support running this file directly as a script.
if __package__ is None:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from scripts.connect import connect_to_brainbit
from scripts.signal_recorder import SignalRecorder
from scripts.preprocessing_data import RealTimePreprocessor


class RealTimeBlinkDetector:
    """
    Real-time blink detector with terminal feedback.
    Uses preprocessed features for robust detection.
    """
    
    def __init__(self, sample_rate=250):
        self.sample_rate = sample_rate
        self.channels = ['O1', 'O2', 'T3', 'T4']
        
        # Real-time preprocessor
        self.preprocessor = RealTimePreprocessor(sample_rate=sample_rate)
        
        # Detection parameters
        self.baseline_features = None
        self.baseline_std = None
        self.threshold_multiplier = 2.5  # From validation results
        self.min_features_required = 3   # From validation results
        
        # State tracking
        self.baseline_set = False
        self.current_state = "INITIALIZING"
        self.last_detection_time = 0
        self.detection_cooldown = 1.0  # seconds between state changes
        self.last_processed_count = 0  # Track processed samples for real-time detection
        
        # Statistics
        self.blink_count = 0
        self.session_start_time = 0
        
        # Debug recording
        self.debug_data = []
        self.debug_filename = None
        
    def set_baseline(self, recorder, duration=8):
        """
        Set baseline from live EEG recording.
        
        Args:
            recorder: SignalRecorder instance
            duration: seconds of baseline data to collect
        """
        print(f"\n{'='*60}")
        print("BASELINE CALIBRATION")
        print("="*60)
        print(f"Collecting {duration}s of baseline data...")
        print("Please stay relaxed and avoid blinking!")
        print("Note: Features need 5 seconds to initialize, then we collect 1 baseline window")
        print("Countdown:")
        
        # Countdown
        for i in range(5, 0, -1):
            print(f"  {i}...")
            time.sleep(1)
        print("  Recording baseline now!")
        
        baseline_features = []
        start_time = time.time()
        last_update = start_time
        samples_processed = 0
        features_collected = 0
        last_data_count = 0  # Track how many samples we've already processed
        
        while time.time() - start_time < duration:
            current_time = time.time()
            
            # Progress indicator every second
            if current_time - last_update >= 1.0:
                elapsed = current_time - start_time
                remaining = duration - elapsed
                progress = int((elapsed / duration) * 20)
                bar = "█" * progress + "░" * (20 - progress)
                print(f"\r  [{bar}] {elapsed:.1f}s / {duration}s | Samples: {samples_processed} | Features: {features_collected}", end="", flush=True)
                last_update = current_time
            
            # Get current data
            plot_data = recorder.get_realtime_data()
            if plot_data is not None:
                time_data, channel_data = plot_data
                
                if all(len(channel_data[ch]) > 0 for ch in self.channels):
                    # Only process NEW samples since last iteration
                    current_data_count = len(channel_data[self.channels[0]])
                    new_samples_count = current_data_count - last_data_count
                    
                    if new_samples_count > 0:
                        # Process only the new samples
                        start_idx = last_data_count
                        for i in range(start_idx, current_data_count):
                            sample = {ch: channel_data[ch][i] for ch in self.channels}
                            samples_processed += 1
                            
                            # Process through preprocessor
                            self.preprocessor.process_sample(sample)
                            
                            # Extract features (only available after 5 seconds of data)
                            features = self.preprocessor.get_current_features()
                            if features is not None:
                                baseline_features.append(features)
                                features_collected += 1
                        
                        last_data_count = current_data_count
            
            time.sleep(0.1)  # 10Hz processing
        
        print()  # New line after progress bar
        
        print(f"\nCollected {len(baseline_features)} feature vectors for baseline")
        
        if len(baseline_features) >= 1:  # Need at least 1 feature vector from 5-second window
            baseline_array = np.array(baseline_features)
            self.baseline_features = np.mean(baseline_array, axis=0)
            self.baseline_std = np.std(baseline_array, axis=0)
            
            print(f"✅ Baseline calibrated with {len(baseline_features)} feature vectors")
            
            # CRITICAL DEBUG: Print baseline statistics
            print(f"\n🔍 BASELINE STATISTICS DEBUG:")
            print(f"Baseline shape: {baseline_array.shape}")
            print(f"Feature means range: {np.min(self.baseline_features):.6f} to {np.max(self.baseline_features):.6f}")
            print(f"Feature stds range: {np.min(self.baseline_std):.6f} to {np.max(self.baseline_std):.6f}")
            
            # Check for near-zero std values (CRITICAL ISSUE)
            near_zero_std = np.sum(self.baseline_std < 1e-6)
            if near_zero_std > 0:
                print(f"⚠️ WARNING: {near_zero_std} features have near-zero std (< 1e-6)")
                print("This will cause inflated deviation calculations!")
                zero_indices = np.where(self.baseline_std < 1e-6)[0]
                feature_names = self._get_feature_names()
                print("Features with near-zero std:")
                for idx in zero_indices[:5]:  # Show first 5
                    print(f"  {feature_names[idx]}: std = {self.baseline_std[idx]:.2e}")
            
            # Check if we collected too many features (should be ~3 max in 8 seconds)
            expected_features = max(1, int((duration - 5) * 0.4))  # Rough estimate
            if len(baseline_features) > expected_features * 10:
                print(f"⚠️ WARNING: Collected {len(baseline_features)} features, expected ~{expected_features}")
                print("This suggests features are being extracted too frequently!")
            
            # Show most variable features
            feature_variability = self.baseline_std / (np.abs(self.baseline_features) + 1e-8)
            top_features = np.argsort(feature_variability)[-3:]
            
            print("Most sensitive features for detection:")
            feature_names = self._get_feature_names()
            for i, feat_idx in enumerate(reversed(top_features)):
                variability = feature_variability[feat_idx]
                mean_val = self.baseline_features[feat_idx]
                std_val = self.baseline_std[feat_idx]
                print(f"  {i+1}. {feature_names[feat_idx]}: var={variability:.3f}, mean={mean_val:.6f}, std={std_val:.6f}")
            
            self.baseline_set = True
            self.current_state = "REST"
            return True
        else:
            print("❌ Failed to collect sufficient baseline data")
            return False
    
    def detect_blink_realtime(self, recorder):
        """
        Real-time blink detection with immediate feedback.
        
        Returns:
            state: "BLINK" or "REST"
        """
        if not self.baseline_set:
            return "NO_BASELINE"
        
        # Get current data
        plot_data = recorder.get_realtime_data()
        if plot_data is None:
            return self.current_state
        
        time_data, channel_data = plot_data
        
        if not all(len(channel_data[ch]) > 0 for ch in self.channels):
            return self.current_state
        
        # Only process NEW samples since last call
        current_data_count = len(channel_data[self.channels[0]])
        new_samples_count = current_data_count - self.last_processed_count
        current_features = None
        
        if new_samples_count > 0:
            # Process only the new samples
            start_idx = self.last_processed_count
            for i in range(start_idx, current_data_count):
                sample = {ch: channel_data[ch][i] for ch in self.channels}
                
                # Process through preprocessor
                self.preprocessor.process_sample(sample)
                
                # Extract features (only available after 5 seconds of data)
                features = self.preprocessor.get_current_features()
                if features is not None:
                    current_features = features  # Keep the latest feature vector
            
            self.last_processed_count = current_data_count
        
        if current_features is None:
            return self.current_state
        
        # Calculate deviations from baseline
        feature_deviations = np.abs(current_features - self.baseline_features)
        normalized_deviations = feature_deviations / (self.baseline_std + 1e-8)
        
        # Count features exceeding threshold
        threshold_exceeded = normalized_deviations > self.threshold_multiplier
        n_exceeded = np.sum(threshold_exceeded)
        
        # Debug recording
        current_time = time.time()
        session_time = current_time - self.session_start_time if self.session_start_time > 0 else 0
        
        max_deviation = np.max(normalized_deviations)
        
        debug_entry = {
            'session_time': session_time,
            'n_exceeded': n_exceeded,
            'max_deviation': max_deviation,
            'threshold_multiplier': self.threshold_multiplier,
            'min_features_required': self.min_features_required,
            'current_state': self.current_state,
            'blink_detected': False,
            'feature_mean': np.mean(current_features),
            'feature_std': np.std(current_features),
            'baseline_mean_avg': np.mean(self.baseline_features),
            'baseline_std_avg': np.mean(self.baseline_std),
            'min_baseline_std': np.min(self.baseline_std)
        }
        
        # State detection with cooldown
        if (current_time - self.last_detection_time) > self.detection_cooldown:
            
            if n_exceeded >= self.min_features_required:
                if self.current_state != "BLINK":
                    self.current_state = "BLINK"
                    self.blink_count += 1
                    self.last_detection_time = current_time
                    debug_entry['blink_detected'] = True
                    print(f"\n[DEBUG] BLINK DETECTED! Max deviation: {max_deviation:.2f}σ, Features exceeded: {n_exceeded}")
                    print(f"[DEBUG] Current features mean: {np.mean(current_features):.6f}, std: {np.std(current_features):.6f}")
                    print(f"[DEBUG] Baseline std min: {np.min(self.baseline_std):.6f}, avg: {np.mean(self.baseline_std):.6f}")
                    
                    # Show which features exceeded
                    exceeded_indices = np.where(normalized_deviations > self.threshold_multiplier)[0]
                    feature_names = self._get_feature_names()
                    print(f"[DEBUG] Features that exceeded threshold:")
                    for idx in exceeded_indices[:5]:  # Show first 5
                        print(f"  {feature_names[idx]}: {normalized_deviations[idx]:.2f}σ")
            else:
                if self.current_state != "REST":
                    self.current_state = "REST"
                    self.last_detection_time = current_time
        
        debug_entry['final_state'] = self.current_state
        self.debug_data.append(debug_entry)
        
        return self.current_state
    
    def _get_feature_names(self):
        """Get feature names for debugging"""
        feature_names = []
        
        # Per-channel features
        for ch in self.channels:
            feature_names.extend([
                f'{ch}_mean', f'{ch}_std', f'{ch}_ptp', f'{ch}_rms'
            ])
        
        # Cross-channel features
        feature_names.extend([
            'O2-O1_mean', 'O2-O1_std', 'O2-O1_ptp',
            'T4-T3_mean', 'T4-T3_std', 'T4-T3_ptp'
        ])
        
        return feature_names
    
    def init_debug_recording(self):
        """Initialize debug recording with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.debug_filename = f"data/realtime_recording_run/debug_session_{timestamp}.csv"
        os.makedirs("data/realtime_recording_run", exist_ok=True)
        print(f"📊 Debug recording to: {self.debug_filename}")
    
    def save_debug_data(self):
        """Save debug data to CSV file"""
        if not self.debug_data or not self.debug_filename:
            return None
        
        fieldnames = [
            'session_time', 'n_exceeded', 'max_deviation', 'threshold_multiplier',
            'min_features_required', 'current_state', 'blink_detected', 'final_state',
            'feature_mean', 'feature_std', 'baseline_mean_avg', 'baseline_std_avg', 'min_baseline_std'
        ]
        
        with open(self.debug_filename, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.debug_data)
        
        print(f"\n💾 Debug data saved: {self.debug_filename} ({len(self.debug_data)} entries)")
        return self.debug_filename
    
    def print_status(self, state):
        """Print current detection status with visual feedback"""
        current_time = time.time()
        elapsed = current_time - self.session_start_time
        
        # Get latest debug info
        latest_debug = self.debug_data[-1] if self.debug_data else {}
        max_dev = latest_debug.get('max_deviation', 0)
        n_exceeded = latest_debug.get('n_exceeded', 0)
        
        # Clear line and print status with debug info
        if state == "BLINK":
            status_line = f"\r🔴 BLINKING  | Time: {elapsed:6.1f}s | Blinks: {self.blink_count:3d} | Rate: {self.blink_count/(elapsed/60):4.1f}/min | Dev: {max_dev:.1f}σ | Exceed: {n_exceeded}"
        elif state == "REST":
            status_line = f"\r🟢 REST      | Time: {elapsed:6.1f}s | Blinks: {self.blink_count:3d} | Rate: {self.blink_count/(elapsed/60):4.1f}/min | Dev: {max_dev:.1f}σ | Exceed: {n_exceeded}"
        else:
            status_line = f"\r⚪ {state:8s} | Time: {elapsed:6.1f}s | Blinks: {self.blink_count:3d}"
        
        print(status_line, end="", flush=True)


def run_realtime_detection(favored_serial=None, scan_time=10):
    """
    Complete real-time blink detection session.
    """
    print("REAL-TIME BLINK DETECTION")
    print("="*60)
    print("This session will:")
    print("1. Connect to BrainBit device")
    print("2. Check electrode quality")
    print("3. Calibrate baseline (8s = 5s buffer + 3s rest window)")
    print("4. Start real-time blink detection")
    print("5. Show live BLINK/REST status in terminal")
    print("\nPress Ctrl+C anytime to stop.")
    
    input("\nPress Enter to start...")
    
    # Step 1: Connect to device
    print("\n1. Connecting to BrainBit device...")
    sensor, scanner = connect_to_brainbit(favored_serial, scan_time, check_quality=True)
    
    if not sensor:
        print("❌ Failed to connect to device")
        return
    
    # Step 2: Initialize recorder
    print("2. Initializing signal recorder...")
    recorder = SignalRecorder(window_seconds=10)
    
    # Step 3: Start recording
    print("3. Starting signal recording...")
    if not recorder.start_recording(sensor):
        print("❌ Failed to start recording")
        cleanup(recorder, sensor, scanner)
        return
    
    # Wait for signal to stabilize
    print("4. Waiting for signal stabilization...")
    time.sleep(3)
    
    # Step 4: Initialize detector
    print("5. Initializing real-time detector...")
    detector = RealTimeBlinkDetector(sample_rate=250)
    
    # Step 5: Set baseline  
    if not detector.set_baseline(recorder, duration=8):
        print("❌ Failed to set baseline")
        cleanup(recorder, sensor, scanner)
        return
    
    # Step 6: Start real-time detection
    print(f"\n{'='*60}")
    print("REAL-TIME DETECTION ACTIVE")
    print("="*60)
    print("Status will update below. Press Ctrl+C to stop.")
    print("Try blinking to test detection!")
    print()
    
    # Initialize debug recording
    detector.init_debug_recording()
    detector.session_start_time = time.time()
    
    try:
        while True:
            state = detector.detect_blink_realtime(recorder)
            detector.print_status(state)
            time.sleep(0.1)  # 10Hz detection rate
            
    except KeyboardInterrupt:
        print(f"\n\n{'='*60}")
        print("SESSION COMPLETED")
        print("="*60)
        
        elapsed_time = time.time() - detector.session_start_time
        print(f"Session duration: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")
        print(f"Total blinks detected: {detector.blink_count}")
        
        if elapsed_time > 0:
            blink_rate = detector.blink_count / (elapsed_time / 60)
            print(f"Average blink rate: {blink_rate:.1f} blinks per minute")
            
            if blink_rate > 0:
                print("✅ Detection system working properly!")
            else:
                print("ℹ️ No blinks detected - check debug data for analysis")
        
        # Save debug data
        debug_file = detector.save_debug_data()
        if debug_file:
            print(f"🔍 Debug analysis:")
            print(f"   - Check {debug_file}")
            print(f"   - Look for max_deviation values vs threshold (2.5)")
            print(f"   - Check n_exceeded vs min_required (3)")
    
    finally:
        cleanup(recorder, sensor, scanner)


def cleanup(recorder, sensor, scanner):
    """Clean up resources properly to avoid threading issues"""
    print("\nCleaning up...")
    try:
        if recorder:
            recorder.stop_recording()
            time.sleep(0.5)  # Give threads time to clean up
        if sensor:
            sensor.disconnect()
            time.sleep(0.2)
        if scanner:
            scanner.stop()
            time.sleep(0.2)
    except Exception as e:
        print(f"Warning during cleanup: {e}")
    print("✅ Session ended")


def demo_mode():
    """Demo mode for testing without device"""
    print("DEMO MODE - Real-time Detection Interface")
    print("="*60)
    print("This demonstrates the detection interface.")
    print("In real mode, this would show live BLINK/REST status.")
    print("\nPress Ctrl+C to stop demo...")
    
    detector = RealTimeBlinkDetector()
    detector.session_start_time = time.time()
    detector.baseline_set = True
    
    try:
        while True:
            # Simulate random blink detection
            current_time = time.time()
            if (current_time - detector.last_detection_time) > 2.0:
                if np.random.random() < 0.3:  # 30% chance of blink
                    detector.current_state = "BLINK"
                    detector.blink_count += 1
                else:
                    detector.current_state = "REST"
                detector.last_detection_time = current_time
            
            detector.print_status(detector.current_state)
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n\nDemo ended.")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'demo':
        demo_mode()
    else:
        # Real detection with BrainBit device
        favored_serial = "131472" if len(sys.argv) > 1 and sys.argv[1] != 'demo' else None
        run_realtime_detection(favored_serial)
