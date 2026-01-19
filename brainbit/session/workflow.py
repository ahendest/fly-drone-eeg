from brainbit.session.connection import connect_to_brainbit
from brainbit.session.recorder import SignalRecorder
from brainbit.session.visualizer import LiveVisualizer
import time


def start_eeg_session(favored_serial=None, scan_time=15, window_seconds=10, 
                     record_to_file=False, filename=None):
    """
    Single function to start complete EEG session:
    - Connect to BrainBit device
    - Start signal recording
    - Start live visualization
    - Optional: record to file
    
    Args:
        favored_serial: Preferred device serial number
        scan_time: Device scan time in seconds
        window_seconds: Real-time data window size
        record_to_file: Whether to save data to CSV file
        filename: Custom filename for recording
    
    Returns:
        tuple: (sensor, scanner, recorder, visualizer) or None if failed
    """
    print("Starting EEG session...")
    print("=" * 50)
    
    # Step 1: Connect to device
    print("1. Connecting to BrainBit device...")
    sensor, scanner = connect_to_brainbit(favored_serial, scan_time, True)
    
    if not sensor:
        print("Failed to connect to device. Aborting session.")
        return None
    
    # Step 2: Initialize recorder
    print("2. Initializing signal recorder...")
    recorder = SignalRecorder(window_seconds=window_seconds)
    
    # Step 3: Start recording
    print("3. Starting signal recording...")
    if not recorder.start_recording(sensor):
        print("Failed to start recording. Aborting session.")
        sensor.disconnect()
        scanner.stop()
        return None
    
    # Step 4: Start file recording if requested
    if record_to_file:
        print("4. Starting file recording...")
        saved_filename = recorder.start_file_recording(filename)
        print(f"Recording to: {saved_filename}")
    
    # Step 5: Initialize and start visualization
    print("5. Starting live visualization...")
    visualizer = LiveVisualizer(update_rate=20)
    
    try:
        visualizer.start_visualization(recorder)
    except KeyboardInterrupt:
        print("\nSession interrupted by user")
    finally:
        # Cleanup
        print("\nCleaning up...")
        visualizer.stop_visualization()
        
        if record_to_file:
            saved_file = recorder.stop_file_recording()
            if saved_file:
                print(f"Data saved to: {saved_file}")
        
        recorder.stop_recording()
        sensor.disconnect()
        scanner.stop()
        print("Session ended successfully")
    
    return sensor, scanner, recorder, visualizer


def quick_session(serial="131472"):
    """Quick session with default settings"""
    return start_eeg_session(
        favored_serial=serial,
        scan_time=10,
        window_seconds=10,
        record_to_file=True
    )


if __name__ == '__main__':
    # Example usage
    quick_session("131472")
