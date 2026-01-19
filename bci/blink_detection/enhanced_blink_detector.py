import numpy as np
import time
from scripts.preprocessing_data import RealTimePreprocessor
from scripts.signal_recorder import SignalRecorder
from scripts.connect import connect_to_brainbit


class EnhancedBlinkDetector:
    """
    Enhanced blink detector using real-time preprocessing.
    Integrates with SignalRecorder for live EEG processing.
    """
    
    def __init__(self, sample_rate=250):
        self.sample_rate = sample_rate
        self.channels = ['O1', 'O2', 'T3', 'T4']
        
        # Real-time preprocessor
        self.preprocessor = RealTimePreprocessor(sample_rate=sample_rate)
        
        # Baseline and threshold parameters
        self.baseline_features = None
        self.baseline_std = None
        self.threshold_multiplier = 3.0  # How many std above baseline
        
        # Detection state
        self.baseline_set = False
        self.last_detection_time = 0
        self.detection_cooldown = 1.0  # seconds between detections
        
        # Feature tracking
        self.recent_features = []
        self.max_recent_features = 10
        
    def set_baseline_from_recorder(self, recorder, duration=10):
        """
        Capture baseline features from live recording.
        
        Args:
            recorder: SignalRecorder instance
            duration: seconds of baseline data to collect
        """
        print(f"Capturing baseline for {duration} seconds...")
        print("Stay relaxed and avoid blinking!")
        
        baseline_features = []
        start_time = time.time()
        
        # Collect baseline data
        while time.time() - start_time < duration:
            # Get current data from recorder
            plot_data = recorder.get_realtime_data()
            
            if plot_data is not None:
                time_data, channel_data = plot_data
                
                if len(channel_data['O1']) > 0:
                    # Get most recent sample
                    sample = {
                        'O1': channel_data['O1'][-1],
                        'O2': channel_data['O2'][-1],
                        'T3': channel_data['T3'][-1],
                        'T4': channel_data['T4'][-1]
                    }
                    
                    # Process through preprocessor
                    processed_sample = self.preprocessor.process_sample(sample)
                    
                    # Extract features if enough data
                    features = self.preprocessor.get_current_features()
                    if features is not None:
                        baseline_features.append(features)
            
            time.sleep(0.1)  # 10Hz feature extraction
        
        if len(baseline_features) > 0:
            # Calculate baseline statistics
            baseline_array = np.array(baseline_features)
            self.baseline_features = np.mean(baseline_array, axis=0)
            self.baseline_std = np.std(baseline_array, axis=0)
            
            print(f"✅ Baseline set with {len(baseline_features)} feature vectors")
            print(f"Feature dimension: {len(self.baseline_features)}")
            
            # Find most variable features (likely to show blink artifacts)
            feature_variability = self.baseline_std / (np.abs(self.baseline_features) + 1e-8)
            top_features = np.argsort(feature_variability)[-5:]
            
            print("Top 5 most variable features (good for detection):")
            feature_names = self._get_feature_names()
            for i, feat_idx in enumerate(top_features):
                print(f"  {i+1}. {feature_names[feat_idx]}: variability = {feature_variability[feat_idx]:.3f}")
            
            self.baseline_set = True
            return True
        else:
            print("❌ Failed to collect baseline data")
            return False
    
    def detect_blink_realtime(self, recorder):
        """
        Real-time blink detection from live EEG stream.
        
        Args:
            recorder: SignalRecorder instance
            
        Returns:
            True if blink detected, False otherwise
        """
        if not self.baseline_set:
            print("Error: Baseline not set. Call set_baseline_from_recorder() first.")
            return False
        
        # Get current data
        plot_data = recorder.get_realtime_data()
        
        if plot_data is not None:
            time_data, channel_data = plot_data
            
            if len(channel_data['O1']) > 0:
                # Get most recent sample
                sample = {
                    'O1': channel_data['O1'][-1],
                    'O2': channel_data['O2'][-1],
                    'T3': channel_data['T3'][-1],
                    'T4': channel_data['T4'][-1]
                }
                
                # Process through preprocessor
                processed_sample = self.preprocessor.process_sample(sample)
                
                # Extract features
                current_features = self.preprocessor.get_current_features()
                
                if current_features is not None:
                    # Store recent features
                    self.recent_features.append(current_features)
                    if len(self.recent_features) > self.max_recent_features:
                        self.recent_features.pop(0)
                    
                    # Calculate feature deviations from baseline
                    feature_deviations = np.abs(current_features - self.baseline_features)
                    normalized_deviations = feature_deviations / (self.baseline_std + 1e-8)
                    
                    # Detection logic: multiple features exceed threshold
                    threshold_exceeded = normalized_deviations > self.threshold_multiplier
                    n_exceeded = np.sum(threshold_exceeded)
                    
                    # Require at least 3 features to exceed threshold
                    blink_detected = n_exceeded >= 3
                    
                    # Cooldown to prevent multiple detections
                    current_time = time.time()
                    if blink_detected and (current_time - self.last_detection_time) > self.detection_cooldown:
                        self.last_detection_time = current_time
                        
                        # Debug info
                        max_deviation = np.max(normalized_deviations)
                        print(f"BLINK DETECTED! Max deviation: {max_deviation:.2f}σ, Features exceeded: {n_exceeded}")
                        
                        return True
        
        return False
    
    def continuous_monitoring(self, recorder):
        """
        Continuous blink monitoring with real-time feedback.
        """
        if not self.baseline_set:
            print("Error: Baseline not set. Call set_baseline_from_recorder() first.")
            return
        
        print("\n" + "=" * 60)
        print("ENHANCED REAL-TIME BLINK MONITORING")
        print("=" * 60)
        print("Monitoring for blinks... Press Ctrl+C to stop.")
        print("Features are being processed in real-time!")
        
        blink_count = 0
        start_time = time.time()
        
        try:
            while True:
                blink_detected = self.detect_blink_realtime(recorder)
                
                if blink_detected:
                    blink_count += 1
                    elapsed_time = time.time() - start_time
                    print(f"🔴 BLINK #{blink_count} detected at {elapsed_time:.1f}s")
                
                time.sleep(0.1)  # 10Hz monitoring
                
        except KeyboardInterrupt:
            elapsed_time = time.time() - start_time
            print(f"\n✅ Monitoring stopped after {elapsed_time:.1f}s")
            print(f"Total blinks detected: {blink_count}")
            if elapsed_time > 0:
                print(f"Blink rate: {blink_count / (elapsed_time / 60):.1f} blinks/minute")
    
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
    
    def get_status(self):
        """Get detector status"""
        return {
            'baseline_set': self.baseline_set,
            'preprocessor_ready': True,
            'recent_features_count': len(self.recent_features),
            'last_detection': self.last_detection_time
        }


def run_enhanced_blink_session(favored_serial=None, scan_time=10):
    """
    Complete session with enhanced preprocessing and blink detection.
    """
    print("ENHANCED BLINK DETECTION SESSION")
    print("=" * 60)
    
    # Step 1: Connect to device
    print("1. Connecting to BrainBit device...")
    sensor, scanner = connect_to_brainbit(favored_serial, scan_time, check_quality=True)
    
    if not sensor:
        print("Failed to connect to device. Aborting session.")
        return None
    
    # Step 2: Initialize recorder
    print("2. Initializing signal recorder...")
    recorder = SignalRecorder(window_seconds=15)
    
    # Step 3: Start recording
    print("3. Starting signal recording...")
    if not recorder.start_recording(sensor):
        print("Failed to start recording. Aborting session.")
        sensor.disconnect()
        scanner.stop()
        return None
    
    # Wait for signal to stabilize
    print("4. Waiting for signal to stabilize...")
    time.sleep(3)
    
    # Step 4: Initialize enhanced detector
    print("5. Initializing enhanced blink detector...")
    detector = EnhancedBlinkDetector(sample_rate=250)
    
    # Step 5: Set baseline
    print("6. Setting baseline with preprocessing...")
    if not detector.set_baseline_from_recorder(recorder, duration=10):
        print("Failed to set baseline. Aborting session.")
        cleanup(recorder, sensor, scanner)
        return None
    
    # Step 6: Start enhanced monitoring
    print("7. Starting enhanced blink monitoring...")
    try:
        detector.continuous_monitoring(recorder)
    except KeyboardInterrupt:
        print("\nSession interrupted by user")
    finally:
        cleanup(recorder, sensor, scanner)
    
    return detector


def cleanup(recorder, sensor, scanner):
    """Clean up resources"""
    print("\nCleaning up...")
    recorder.stop_recording()
    sensor.disconnect()
    scanner.stop()
    print("✅ Session ended successfully")


if __name__ == '__main__':
    # Run enhanced blink detection session
    run_enhanced_blink_session("131472")
