"""
Fixed real-time preprocessing with discrete 5-second windows.
Matches training data approach exactly.
"""

import numpy as np
from scipy import signal
from collections import deque


class FixedRealTimePreprocessor:
    """
    Fixed real-time preprocessor that extracts features from discrete 5-second windows.
    No overlapping windows - matches training data approach exactly.
    """
    
    def __init__(self, sample_rate=250):
        self.sample_rate = sample_rate
        self.channels = ['O1', 'O2', 'T3', 'T4']
        
        # Discrete window parameters
        self.window_size = int(5.0 * sample_rate)  # 1250 samples = 5 seconds
        self.samples_collected = 0
        self.current_window = {ch: [] for ch in self.channels}
        
        # Filter states for streaming processing
        self._init_filters()
        
        # Feature extraction tracking
        self.features_extracted = 0
        self.last_features = None
        
    def _init_filters(self):
        """Initialize IIR filters for real-time processing"""
        nyquist = self.sample_rate / 2
        
        # Bandpass filter (0.5-15 Hz)
        low = 0.5 / nyquist
        high = 15.0 / nyquist
        self.bp_b, self.bp_a = signal.butter(2, [low, high], btype='band')
        
        # Filter states (zi) for each channel
        self.bp_zi = {}
        for ch in self.channels:
            self.bp_zi[ch] = signal.lfilter_zi(self.bp_b, self.bp_a)
        
        # DC removal tracking
        self.dc_window_size = int(2.0 * self.sample_rate)  # 2 second window
        self.dc_buffers = {ch: deque(maxlen=self.dc_window_size) for ch in self.channels}
    
    def process_sample(self, sample_dict):
        """
        Process a single incoming sample and collect for discrete windowing.
        
        Args:
            sample_dict: {'O1': value, 'O2': value, 'T3': value, 'T4': value}
            
        Returns:
            processed_sample: dict with processed values
        """
        processed_sample = {}
        
        for ch in self.channels:
            if ch in sample_dict:
                raw_value = sample_dict[ch]
                
                # Add to DC removal buffer
                self.dc_buffers[ch].append(raw_value)
                
                # DC removal (subtract moving average)
                if len(self.dc_buffers[ch]) > 10:
                    dc_mean = np.mean(self.dc_buffers[ch])
                    dc_removed = raw_value - dc_mean
                else:
                    dc_removed = raw_value
                
                # Bandpass filter
                filtered_value, self.bp_zi[ch] = signal.lfilter(
                    self.bp_b, self.bp_a, [dc_removed], zi=self.bp_zi[ch]
                )
                
                processed_sample[ch] = filtered_value[0]
                
                # Add to current window
                self.current_window[ch].append(filtered_value[0])
        
        self.samples_collected += 1
        return processed_sample
    
    def get_discrete_features(self):
        """
        Extract features from discrete 5-second window.
        Returns features only when exactly 1250 samples are collected.
        Returns None otherwise.
        """
        # Only extract features when we have exactly one complete window
        if self.samples_collected < self.window_size:
            return None
        
        if self.samples_collected == self.window_size:
            # Extract features from complete window
            features = self._extract_window_features()
            
            # Reset window for next discrete window
            self._reset_window()
            
            self.features_extracted += 1
            self.last_features = features
            return features
        
        # If we have more than window_size samples, we missed the extraction point
        # This shouldn't happen with proper calling
        if self.samples_collected > self.window_size:
            print(f"Warning: Missed feature extraction point. Samples: {self.samples_collected}")
            self._reset_window()
            return None
        
        return None
    
    def _extract_window_features(self):
        """Extract features from current complete window"""
        # Convert to array format
        window_data = []
        for ch in self.channels:
            window_data.append(self.current_window[ch])
        
        window_array = np.array(window_data).T  # Shape: (samples, channels)
        
        # Extract features (same as training data)
        features = []
        
        # Per-channel statistics
        for i, ch in enumerate(self.channels):
            ch_data = window_array[:, i]
            
            features.extend([
                np.mean(ch_data),
                np.std(ch_data),
                np.ptp(ch_data),  # peak-to-peak
                np.sqrt(np.mean(ch_data**2)),  # RMS
            ])
        
        # Cross-channel differential features
        o2_o1 = window_array[:, 1] - window_array[:, 0]  # O2 - O1
        t4_t3 = window_array[:, 3] - window_array[:, 2]  # T4 - T3
        
        features.extend([
            np.mean(o2_o1),
            np.std(o2_o1),
            np.ptp(o2_o1),
            np.mean(t4_t3),
            np.std(t4_t3),
            np.ptp(t4_t3)
        ])
        
        return np.array(features)
    
    def _reset_window(self):
        """Reset window for next discrete extraction"""
        self.current_window = {ch: [] for ch in self.channels}
        self.samples_collected = 0
    
    def get_status(self):
        """Get preprocessor status"""
        return {
            'samples_collected': self.samples_collected,
            'window_size': self.window_size,
            'features_extracted': self.features_extracted,
            'window_progress': self.samples_collected / self.window_size,
            'ready_for_features': self.samples_collected == self.window_size
        }
    
    def reset(self):
        """Reset all buffers and states"""
        for ch in self.channels:
            self.current_window[ch] = []
            self.dc_buffers[ch].clear()
            self.bp_zi[ch] = signal.lfilter_zi(self.bp_b, self.bp_a)
        
        self.samples_collected = 0
        self.features_extracted = 0
        self.last_features = None


def test_discrete_windowing():
    """Test that discrete windowing works correctly"""
    print("Testing Fixed Real-time Preprocessor...")
    
    preprocessor = FixedRealTimePreprocessor()
    
    # Simulate 2.5 windows of data (3125 samples)
    total_samples = int(2.5 * 1250)
    features_extracted = []
    
    for i in range(total_samples):
        # Simulate EEG sample
        sample = {
            'O1': np.random.randn() * 0.001,
            'O2': np.random.randn() * 0.001,
            'T3': np.random.randn() * 0.001,
            'T4': np.random.randn() * 0.001
        }
        
        # Process sample
        preprocessor.process_sample(sample)
        
        # Try to extract features
        features = preprocessor.get_discrete_features()
        if features is not None:
            features_extracted.append(features)
            print(f"Features extracted at sample {i+1}: {len(features)} features")
    
    print(f"\nTest Results:")
    print(f"Total samples processed: {total_samples}")
    print(f"Features extracted: {len(features_extracted)}")
    print(f"Expected features: 2 (at samples 1250 and 2500)")
    
    if len(features_extracted) == 2:
        print("✅ Discrete windowing working correctly!")
    else:
        print("❌ Discrete windowing not working correctly!")
    
    return len(features_extracted) == 2


if __name__ == '__main__':
    test_discrete_windowing()