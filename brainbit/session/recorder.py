import time
import threading
import numpy as np
from collections import deque
from neurosdk.scanner import SensorCommand
import csv
import os


class SignalRecorder:
    def __init__(self, window_seconds=10, sample_rate=250):
        self.window_seconds = window_seconds
        self.sample_rate = sample_rate
        self.window_size = window_seconds * sample_rate
        
        # Circular buffer for real-time data
        self.data_buffer = {
            'O1': np.zeros(self.window_size),
            'O2': np.zeros(self.window_size),
            'T3': np.zeros(self.window_size),
            'T4': np.zeros(self.window_size)
        }
        
        self.time_buffer = np.zeros(self.window_size)
        self.data_index = 0
        self.data_count = 0
        self.data_lock = threading.Lock()
        
        # For complete recording to file
        self.recording_to_file = False
        self.file_data = []
        self.start_time = None
        
        # Signal acquisition state
        self.sensor = None
        self.recording = False
        
        # PackNum rollover handling
        self.last_pack_num = 0
        self.pack_num_offset = 0
        
    def signal_callback(self, _, data):
        """Handle incoming EEG signal data"""
        current_time = time.time()
        
        with self.data_lock:
            for sample in data:
                # Handle PackNum rollover
                if sample.PackNum < self.last_pack_num:
                    self.pack_num_offset += 2048
                self.last_pack_num = sample.PackNum
                
                # Store in circular buffer for real-time access
                idx = self.data_index % self.window_size
                self.data_buffer['O1'][idx] = sample.O1
                self.data_buffer['O2'][idx] = sample.O2
                self.data_buffer['T3'][idx] = sample.T3
                self.data_buffer['T4'][idx] = sample.T4
                self.time_buffer[idx] = current_time
                
                self.data_index += 1
                self.data_count = min(self.data_count + 1, self.window_size)
                
                # Store in file buffer if recording
                if self.recording_to_file:
                    relative_time = current_time - self.start_time if self.start_time else 0
                    self.file_data.append({
                        'timestamp': relative_time,
                        'pack_num': sample.PackNum + self.pack_num_offset,
                        'O1': sample.O1,
                        'O2': sample.O2,
                        'T3': sample.T3,
                        'T4': sample.T4
                    })
                
                current_time += 1/self.sample_rate
    
    def start_recording(self, sensor):
        """Start signal recording from sensor"""
        if self.recording:
            return False
            
        self.sensor = sensor
        self.sensor.signalDataReceived = self.signal_callback
        
        def start_signal():
            self.sensor.exec_command(SensorCommand.StartSignal)
            self.recording = True
            
        signal_thread = threading.Thread(target=start_signal)
        signal_thread.start()
        signal_thread.join()
        
        return True
    
    def stop_recording(self):
        """Stop signal recording"""
        if not self.recording or not self.sensor:
            return
            
        self.recording = False
        self.sensor.exec_command(SensorCommand.StopSignal)
        self.sensor.signalDataReceived = None
    
    def start_file_recording(self, filename=None):
        """Start recording data to file"""
        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"eeg_recording_{timestamp}.csv"
        
        self.recording_to_file = True
        self.file_data = []
        self.start_time = time.time()
        self.filename = filename
        
        return filename
    
    def stop_file_recording(self):
        """Stop recording to file and save data"""
        if not self.recording_to_file:
            return None
            
        self.recording_to_file = False
        
        if self.file_data:
            with open(self.filename, 'w', newline='') as csvfile:
                fieldnames = ['timestamp', 'pack_num', 'O1', 'O2', 'T3', 'T4']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.file_data)
            
            print(f"Saved {len(self.file_data)} samples to {self.filename}")
            return self.filename
        
        return None
    
    def get_realtime_data(self):
        """Get current data for real-time visualization"""
        with self.data_lock:
            if self.data_count < 100:  # Need minimum data
                return None
            
            # Get data from circular buffer
            if self.data_count < self.window_size:
                # Buffer not full yet
                end_idx = self.data_index
                time_data = self.time_buffer[:end_idx].copy()
                channel_data = {
                    'O1': self.data_buffer['O1'][:end_idx].copy(),
                    'O2': self.data_buffer['O2'][:end_idx].copy(),
                    'T3': self.data_buffer['T3'][:end_idx].copy(),
                    'T4': self.data_buffer['T4'][:end_idx].copy()
                }
            else:
                # Buffer is full, get data in chronological order
                start_idx = self.data_index % self.window_size
                
                time_data = np.concatenate([
                    self.time_buffer[start_idx:],
                    self.time_buffer[:start_idx]
                ])
                
                channel_data = {}
                for channel in ['O1', 'O2', 'T3', 'T4']:
                    channel_data[channel] = np.concatenate([
                        self.data_buffer[channel][start_idx:],
                        self.data_buffer[channel][:start_idx]
                    ])
            
            # Convert to relative time
            if len(time_data) > 0:
                time_data = time_data - time_data[0]
            
            return time_data, channel_data
    
    def get_stats(self):
        """Get recording statistics"""
        with self.data_lock:
            return {
                'recording': self.recording,
                'recording_to_file': self.recording_to_file,
                'buffer_size': self.data_count,
                'file_samples': len(self.file_data) if self.recording_to_file else 0
            }
    
    def is_recording(self):
        """Check if currently recording"""
        return self.recording