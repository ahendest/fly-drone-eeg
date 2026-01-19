"""
Raw EEG signal recording and buffering.
Manages continuous 250Hz data stream from BrainBit device.
"""


import threading
import time

from scripts.signal_recorder import SignalRecorder


class SignalProcessor:
    """
    Manages raw EEG signal recording and real-time access.
    
    Expected Output:
    - Continuous 4-channel EEG stream at 250Hz
    - Real-time buffer access
    - Thread-safe data operations
    """
    
    def __init__(self, buffer_seconds=15):
        self.buffer_seconds = buffer_seconds
        self.sample_rate = 250
        self.channels = ['O1', 'O2', 'T3', 'T4']
        
        # Use existing SignalRecorder
        self.recorder = SignalRecorder(window_seconds=buffer_seconds)
        
        # Statistics
        self.total_samples = 0
        self.start_time = None
        self.is_recording = False
        
    def start_recording(self, sensor):
        """
        Start recording from BrainBit device.
        
        Args:
            sensor: Connected BrainBit sensor
            
        Returns:
            bool: True if recording started successfully
            
        Expected Output:
        - Recording started at 250Hz
        - Buffer initialized
        - Ready for real-time access
        """
        print("▶️ Starting signal recording...")
        
        if self.recorder.start_recording(sensor):
            self.is_recording = True
            self.start_time = time.time()
            print("✅ Signal recording started")
            return True
        else:
            print("❌ Failed to start recording")
            return False
    
    def stop_recording(self):
        """
        Stop recording and clean up.
        
        Expected Output:
        - Recording stopped
        - Final statistics displayed
        - Resources cleaned up
        """
        if self.is_recording:
            self.recorder.stop_recording()
            self.is_recording = False
            
            if self.start_time:
                duration = time.time() - self.start_time
                expected_samples = int(duration * self.sample_rate * len(self.channels))
                print(f"📊 Recording stopped after {duration:.1f}s")
                print(f"Expected samples: {expected_samples}")
    
    def get_realtime_samples(self):
        """
        Get current samples from the recording buffer.
        
        Returns:
            tuple: (time_data, channel_data) or None if no data
            
        Expected Output:
        - time_data: numpy array of timestamps
        - channel_data: dict with 'O1', 'O2', 'T3', 'T4' arrays
        - Data represents most recent samples in buffer
        """
        if not self.is_recording:
            return None
        
        return self.recorder.get_realtime_data()
    
    def get_buffer_status(self):
        """
        Get current buffer status and statistics.
        
        Returns:
            dict: Buffer status information
            
        Expected Output:
        {
            'is_recording': True,
            'duration': 45.2,
            'estimated_samples': 45200,
            'sample_rate': 250,
            'channels': ['O1', 'O2', 'T3', 'T4']
        }
        """
        if not self.start_time:
            return {
                'is_recording': False,
                'duration': 0,
                'estimated_samples': 0,
                'sample_rate': self.sample_rate,
                'channels': self.channels
            }
        
        duration = time.time() - self.start_time if self.is_recording else 0
        
        return {
            'is_recording': self.is_recording,
            'duration': duration,
            'estimated_samples': int(duration * self.sample_rate * len(self.channels)),
            'sample_rate': self.sample_rate,
            'channels': self.channels
        }
    
    def wait_for_samples(self, min_samples=100):
        """
        Wait until minimum number of samples are available.
        
        Args:
            min_samples: Minimum samples to wait for
            
        Returns:
            bool: True if samples available, False if timeout
            
        Expected Output:
        - Blocks until min_samples available
        - Returns when data is ready for processing
        """
        if not self.is_recording:
            return False
        
        timeout = 10  # 10 second timeout
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            data = self.get_realtime_samples()
            if data is not None:
                time_data, channel_data = data
                if len(channel_data.get('O1', [])) >= min_samples:
                    return True
            time.sleep(0.1)
        
        return False


class SampleBuffer:
    """
    Thread-safe buffer for accumulating discrete samples.
    Used for collecting exactly N samples for processing.
    """
    
    def __init__(self, target_samples):
        self.target_samples = target_samples
        self.samples = {ch: [] for ch in ['O1', 'O2', 'T3', 'T4']}
        self.lock = threading.Lock()
        self.is_complete = False
        
    def add_samples(self, channel_data):
        """
        Add samples to buffer.
        
        Args:
            channel_data: Dict with channel arrays
            
        Returns:
            bool: True if buffer is now complete
            
        Expected Output:
        - Samples added to buffer
        - Returns True when target_samples reached
        """
        with self.lock:
            if self.is_complete:
                return True
            
            # Add samples to each channel
            for ch in ['O1', 'O2', 'T3', 'T4']:
                if ch in channel_data:
                    self.samples[ch].extend(channel_data[ch])
            
            # Check if we've reached target
            min_samples = min(len(self.samples[ch]) for ch in ['O1', 'O2', 'T3', 'T4'])
            if min_samples >= self.target_samples:
                # Trim to exact target
                for ch in ['O1', 'O2', 'T3', 'T4']:
                    self.samples[ch] = self.samples[ch][:self.target_samples]
                self.is_complete = True
                return True
            
            return False
    
    def get_samples(self):
        """
        Get accumulated samples.
        
        Returns:
            dict: Channel data arrays or None if not complete
            
        Expected Output:
        - Returns exactly target_samples per channel
        - None if buffer not complete
        """
        with self.lock:
            if self.is_complete:
                return self.samples.copy()
            return None
    
    def reset(self):
        """Reset buffer for next collection"""
        with self.lock:
            self.samples = {ch: [] for ch in ['O1', 'O2', 'T3', 'T4']}
            self.is_complete = False


def test_signal_processing():
    """Test signal processing functionality"""
    print("Testing Signal Processing...")
    print("Note: This test requires a connected BrainBit device")
    
    # This would require actual device connection
    # For now, just test the classes
    processor = SignalProcessor()
    buffer = SampleBuffer(1250)  # 5 seconds at 250Hz
    
    print("✅ Signal processing classes created successfully")
    print("🔍 To test fully, connect device and call start_recording(sensor)")


if __name__ == '__main__':
    test_signal_processing()
