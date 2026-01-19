from scripts.connect import connect_to_brainbit
from scripts.signal_recorder import SignalRecorder
from scripts.state import BlinkDetector
import time


def blink_detection_session(favored_serial=None, scan_time=10):
    """
    Complete EEG session with blink detection.
    
    Workflow:
    1. Connect to BrainBit device
    2. Start signal recording
    3. Calibrate baseline (5s no blinking)
    4. Start continuous blink monitoring
    """
    print("EEG BLINK DETECTION SESSION")
    print("=" * 50)
    
    # Step 1: Connect to device
    print("1. Connecting to BrainBit device...")
    sensor, scanner = connect_to_brainbit(favored_serial, scan_time, check_quality=True)
    
    if not sensor:
        print("Failed to connect to device. Aborting session.")
        return None
    
    # Step 2: Initialize recorder
    print("2. Initializing signal recorder...")
    recorder = SignalRecorder(window_seconds=10)
    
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
    
    # Step 4: Initialize blink detector
    print("5. Initializing blink detector...")
    detector = BlinkDetector(sample_rate=250, baseline_duration=5, window_duration=5)
    
    # Step 5: Set baseline
    print("6. Setting baseline...")
    if not detector.set_baseline(recorder):
        print("Failed to set baseline. Aborting session.")
        cleanup(recorder, sensor, scanner)
        return None
    
    # Step 6: Start monitoring
    print("7. Starting blink monitoring...")
    try:
        detector.continuous_blink_monitor(recorder)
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


def single_blink_test(favored_serial=None):
    """
    Quick test for single blink detection.
    """
    print("SINGLE BLINK TEST")
    print("=" * 50)
    
    # Connect and start recording
    sensor, scanner = connect_to_brainbit(favored_serial, 10, check_quality=True)
    if not sensor:
        return None
    
    recorder = SignalRecorder(window_seconds=10)
    if not recorder.start_recording(sensor):
        sensor.disconnect()
        scanner.stop()
        return None
    
    time.sleep(3)  # Stabilize
    
    # Initialize detector
    detector = EnhancedBlinkDetector()
    
    # Set baseline
    if not detector.set_baseline(recorder):
        cleanup(recorder, sensor, scanner)
        return None
    
    # Test single detection
    print("\nNow BLINK for 5 seconds and we'll detect it!")
    time.sleep(2)
    
    result = detector.detect_blink_window(recorder)
    
    if result:
        print("🎉 BLINK DETECTED!")
    else:
        print("❌ No blink detected")
    
    cleanup(recorder, sensor, scanner)
    return result


if __name__ == '__main__':
    # Choose which demo to run
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'single':
        # Single blink test
        single_blink_test("131472")
    else:
        # Full continuous monitoring
        blink_detection_session("131472")