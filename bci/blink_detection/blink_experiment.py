import time
import numpy as np
import csv
from datetime import datetime
from scripts.connect import connect_to_brainbit
from brainbit.session.recorder import SignalRecorder


class BlinkExperiment:
    def __init__(self, sample_rate=250):
        self.sample_rate = sample_rate
        self.window_duration = 5  # seconds
        self.total_duration = 5 * 60  # 5 minutes
        self.num_windows = self.total_duration // self.window_duration  # 60 windows
        
        # Experiment data storage
        self.experiment_data = []
        self.current_window = 0
        self.experiment_start_time = None
        self.last_save_time = 0
        
        # Channel configuration
        self.channels = ['O1', 'O2', 'T3', 'T4']
        
        # Generate experiment sequence (alternating 0=rest, 1=blink)
        self.sequence = [i % 2 for i in range(self.num_windows)]  # 0,1,0,1,0,1...
        
        print(f"Experiment Design:")
        print(f"- Total duration: {self.total_duration} seconds ({self.total_duration//60} minutes)")
        print(f"- Window duration: {self.window_duration} seconds")
        print(f"- Number of windows: {self.num_windows}")
        print(f"- Sequence: {self.sequence[:10]}... (0=rest, 1=blink)")
        print(f"- Recording: CONTINUOUS (no gaps)")
        print(f"- Auto-save: Every 30 seconds")
    
    def get_current_label(self, elapsed_time):
        """
        Get the current label based on elapsed time.
        
        Args:
            elapsed_time: Time elapsed since experiment start
            
        Returns:
            tuple: (window_index, label)
        """
        window_index = int(elapsed_time // self.window_duration)
        if window_index >= len(self.sequence):
            return len(self.sequence) - 1, self.sequence[-1]
        return window_index, self.sequence[window_index]
    
    def auto_save(self, force=False):
        """
        Auto-save experiment data every 30 seconds or when forced.
        """
        current_time = time.time()
        if force or (current_time - self.last_save_time) >= 30:
            if self.experiment_data:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"blink_experiment_autosave_{timestamp}.csv"
                
                # Save current data
                fieldnames = ['window', 'label', 'timestamp', 'experiment_time', 'O1', 'O2', 'T3', 'T4']
                with open(filename, 'w', newline='') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(self.experiment_data)
                
                print(f"💾 Auto-saved {len(self.experiment_data)} samples to {filename}")
                self.last_save_time = current_time
                return filename
        return None
    
    def run_experiment(self, recorder):
        """
        Run the complete 5-minute experiment with continuous recording.
        """
        print("\n" + "=" * 60)
        print("BLINK EXPERIMENT - CONTINUOUS RECORDING")
        print("=" * 60)
        print("This experiment will run for 5 minutes with alternating windows:")
        print("- 🟢 REST (0): Don't blink, keep eyes open")
        print("- 🔴 BLINK (1): Blink continuously")
        print("- Each window is 5 seconds long")
        print("- Recording is CONTINUOUS (no breaks)")
        print("- Auto-saves every 30 seconds")
        print("- Press Ctrl+C to stop and save anytime")
        
        input("\nPress Enter when ready to start...")
        
        # Start continuous recording
        self.experiment_start_time = time.time()
        current_window = -1
        current_label = -1
        
        try:
            while True:
                # Calculate elapsed time
                elapsed_time = time.time() - self.experiment_start_time
                
                # Check if experiment is complete
                if elapsed_time >= self.total_duration:
                    print("\n🎉 EXPERIMENT COMPLETE!")
                    break
                
                # Get current window and label
                window_index, label = self.get_current_label(elapsed_time)
                
                # Display new window info
                if window_index != current_window:
                    current_window = window_index
                    current_label = label
                    progress = (window_index + 1) / self.num_windows * 100
                    print(f"\nWindow {window_index + 1}/{self.num_windows} ({progress:.1f}%) - Label: {label} ({'REST' if label == 0 else 'BLINK'})")
                    
                    if label == 0:
                        print("🟢 DON'T BLINK! Keep eyes open and stare at a fixed point.")
                    else:
                        print("🔴 BLINK CONTINUOUSLY! Blink as much as you can.")
                
                # Collect current data
                plot_data = recorder.get_realtime_data()
                if plot_data is not None:
                    time_data, channel_data = plot_data
                    
                    # Store samples with labels
                    if len(channel_data['O1']) > 0:
                        # Get the most recent sample
                        sample = {
                            'window': window_index,
                            'label': current_label,
                            'timestamp': elapsed_time,
                            'experiment_time': elapsed_time,
                            'O1': channel_data['O1'][-1],  # Most recent sample
                            'O2': channel_data['O2'][-1],
                            'T3': channel_data['T3'][-1],
                            'T4': channel_data['T4'][-1]
                        }
                        self.experiment_data.append(sample)
                
                # Auto-save check
                self.auto_save()
                
                # Small delay for continuous sampling
                time.sleep(0.01)  # 100Hz sampling
                
        except KeyboardInterrupt:
            print(f"\n⚠️ Experiment interrupted after {elapsed_time:.1f} seconds")
            print(f"Collected {len(self.experiment_data)} samples")
        
        # Final save
        self.auto_save(force=True)
        
        print("\n" + "=" * 60)
        print("EXPERIMENT DATA SUMMARY")
        print("=" * 60)
        print(f"Total samples collected: {len(self.experiment_data)}")
        
        if self.experiment_data:
            # Show summary
            rest_samples = sum(1 for d in self.experiment_data if d['label'] == 0)
            blink_samples = sum(1 for d in self.experiment_data if d['label'] == 1)
            
            print(f"REST samples (0): {rest_samples}")
            print(f"BLINK samples (1): {blink_samples}")
            
            # Show time coverage
            total_time = elapsed_time if 'elapsed_time' in locals() else self.total_duration
            print(f"Duration: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
            print(f"Completion: {min(100, (total_time/self.total_duration)*100):.1f}%")
        
        return self.experiment_data
    
    def save_to_csv(self, filename=None):
        """
        Save experiment data to CSV file.
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"blink_experiment_{timestamp}.csv"
        
        if not self.experiment_data:
            print("No data to save!")
            return None
        
        # Write to CSV
        fieldnames = ['window', 'label', 'timestamp', 'experiment_time', 'O1', 'O2', 'T3', 'T4']
        
        with open(filename, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.experiment_data)
        
        print(f"💾 Experiment data saved to: {filename}")
        print(f"📊 File contains {len(self.experiment_data)} samples")
        
        return filename
    
    def get_experiment_summary(self):
        """
        Get summary statistics of the experiment.
        """
        if not self.experiment_data:
            return None
        
        summary = {
            'total_samples': len(self.experiment_data),
            'total_windows': self.num_windows,
            'window_duration': self.window_duration,
            'total_duration': self.total_duration,
            'rest_samples': sum(1 for d in self.experiment_data if d['label'] == 0),
            'blink_samples': sum(1 for d in self.experiment_data if d['label'] == 1),
            'channels': self.channels
        }
        
        return summary


def run_blink_experiment(favored_serial=None, scan_time=10):
    """
    Complete workflow to run the blink experiment.
    """
    print("BLINK EXPERIMENT SETUP")
    print("=" * 50)
    
    # Step 1: Connect to device
    print("1. Connecting to BrainBit device...")
    sensor, scanner = connect_to_brainbit(favored_serial, scan_time, check_quality=True)
    
    if not sensor:
        print("Failed to connect to device. Aborting experiment.")
        return None
    
    # Step 2: Initialize recorder
    print("2. Initializing signal recorder...")
    recorder = SignalRecorder(window_seconds=15)  # Longer buffer for experiment
    
    # Step 3: Start recording
    print("3. Starting signal recording...")
    if not recorder.start_recording(sensor):
        print("Failed to start recording. Aborting experiment.")
        sensor.disconnect()
        scanner.stop()
        return None
    
    # Step 4: Wait for signal to stabilize
    print("4. Waiting for signal to stabilize...")
    time.sleep(5)
    
    # Step 5: Initialize experiment
    print("5. Initializing experiment...")
    experiment = BlinkExperiment(sample_rate=250)
    
    # Step 6: Run experiment
    try:
        experiment.run_experiment(recorder)
        
        # Step 7: Save data
        filename = experiment.save_to_csv()
        
        # Step 8: Show summary
        summary = experiment.get_experiment_summary()
        print("\nEXPERIMENT SUMMARY:")
        print("-" * 30)
        for key, value in summary.items():
            print(f"{key}: {value}")
        
        return filename
        
    except KeyboardInterrupt:
        print("\n❌ Experiment interrupted by user")
        return None
    finally:
        # Cleanup
        print("\nCleaning up...")
        recorder.stop_recording()
        sensor.disconnect()
        scanner.stop()
        print("✅ Cleanup complete")


if __name__ == '__main__':
    # Run the experiment
    result = run_blink_experiment("131472")
    
    if result:
        print(f"\n🎉 Experiment completed successfully!")
        print(f"📁 Data saved to: {result}")
        print("\nYou can now analyze the data using your preferred tools.")
    else:
        print("\n❌ Experiment failed or was interrupted.")