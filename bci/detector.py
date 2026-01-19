"""
Main orchestrator for the real-time BCI system.
Provides a simple, high-level API to run a complete, baseline-free
blink detection session.
"""

import logging
import os
import socket
import sys
import time
from collections import deque

try:
    from djitellopy import Tello
except ImportError:
    Tello = None
from connection import DeviceManager
from signal_processing import SignalProcessor
from event_detector import BlinkEventDetector


class BlinkDetector:
    """
    Orchestrates the entire real-time blink detection pipeline using a
    simple, baseline-free event detection approach.
    
    This class integrates the core modules:
    - Device connection and quality checks
    - Signal recording and buffering
    - Simple, robust blink event detection
    """
    
    def __init__(self, favored_serial=None, enable_drone=True):
        self.favored_serial = favored_serial

        log_level = logging.DEBUG if os.environ.get("BCI_DEBUG", "1") == "1" else logging.INFO
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        self.logger = logging.getLogger("bci.detector")
        
        # --- Initialize our new, simplified components ---
        self.device_manager = DeviceManager()
        self.signal_processor = SignalProcessor()
        self.event_detector = BlinkEventDetector(
            threshold=0.0002,
            adaptive_threshold=True,
            min_threshold=0.0002,
            std_multiplier=6.0,
        )
        
        # State management for the detector itself
        self.is_session_running = False
        self.session_start_time = 0
        self.blink_count = 0
        self.last_blink_time = 0
        self.blink_cooldown = 0.5  # Cooldown in seconds to prevent multiple triggers for one blink

        # Blink sequence detection for command mapping
        self.sequence_idle_time = 0.8
        self.sequence_max_window = 2.0
        self.blink_sequence = deque()
        self.last_sequence_blink_time = 0

        # Drone control (DJI Tello)
        self.enable_drone = enable_drone and Tello is not None
        self.drone = None
        self.drone_connected = False
        self.drone_in_air = False

    def run_complete_session(self):
        """
        Run a complete, end-to-end blink detection session.
        
        This simplified method handles:
        1. Device connection
        2. Real-time detection loop
        3. Cleanup
        
        Returns:
            dict: A summary of the session results.
        """
        try:
            # ---------------------------------
            # Step 1: Connect to Device
            # ---------------------------------
            if not self.device_manager.connect(self.favored_serial):
                return {'status': 'error', 'message': 'Failed to connect to device.'}

            # ---------------------------------
            # Step 2: Start Signal Recording
            # ---------------------------------
            if not self.signal_processor.start_recording(self.device_manager.sensor):
                return {'status': 'error', 'message': 'Failed to start signal recording.'}
                
            # ---------------------------------
            # Step 3: Real-time Detection Loop
            # ---------------------------------
            self._connect_drone()
            self._run_detection_loop()

            # Return final stats
            return {
                'status': 'completed',
                'duration': time.time() - self.session_start_time,
                'blink_count': self.blink_count
            }

        except KeyboardInterrupt:
            print("\n⏹️ User interrupted the session. Cleaning up...")
            return {'status': 'interrupted', 'message': 'Session stopped by user.'}
        
        except Exception as e:
            print(f"\n❌ An unexpected error occurred: {e}")
            import traceback
            traceback.print_exc()
            return {'status': 'error', 'message': str(e)}

        finally:
            self._cleanup()

    def _run_detection_loop(self):
        """The main loop for real-time processing and classification."""
        print("\n🚀 REAL-TIME BLINK DETECTION (Event-Based)")
        print("=" * 50)
        self.logger.info(
            "Sequence settings: idle_time=%.2fs, max_window=%.2fs, cooldown=%.2fs",
            self.sequence_idle_time,
            self.sequence_max_window,
            self.blink_cooldown,
        )
        
        self.is_session_running = True
        self.session_start_time = time.time()
        self.blink_count = 0
        
        # Wait for the buffer to have some data before starting
        print("Waiting for initial signal data...")
        self.signal_processor.wait_for_samples(min_samples=200)
        print("Signal detected. Starting detection loop.")

        while self.is_session_running:
            # Get the most recent signal data buffer
            samples = self.signal_processor.get_realtime_samples()
            if samples is None:
                time.sleep(0.05)
                continue

            _, channel_data = samples
            
            # --- Core Detection Logic ---
            # Pass the raw signal data to our simple event detector
            is_blink = self.event_detector.detect_blink(channel_data, channel='T3')
            
            current_time = time.time()
            state = "REST" # Default state

            # Apply cooldown to register a blink
            if is_blink and (current_time - self.last_blink_time > self.blink_cooldown):
                self.blink_count += 1
                self.last_blink_time = current_time
                state = "BLINK"
                self._register_blink(current_time)
                # Print on a new line so the status line doesn't overwrite it
                print("\n👁️  Blink detected!") 

            self._maybe_finalize_sequence(current_time)
            
            self._print_status(state)
            time.sleep(0.05) # Loop at ~20Hz

    def _print_status(self, state):
        """Prints the real-time status to the console."""
        session_duration = time.time() - self.session_start_time
        blink_rate = self.blink_count / (session_duration / 60) if session_duration > 1 else 0.0

        if state == "BLINK":
            # Show a temporary blink status before returning to REST
            status_line = f"\r🔴 BLINKING  | Time: {session_duration:6.1f}s | Blinks: {self.blink_count:3d} | Rate: {blink_rate:4.1f}/min"
        else:
            status_line = f"\r🟢 REST      | Time: {session_duration:6.1f}s | Blinks: {self.blink_count:3d} | Rate: {blink_rate:4.1f}/min"
        
        sys.stdout.write(status_line)
        sys.stdout.flush()

    def _cleanup(self):
        """Stops all processes and disconnects from the device."""
        print("\n\n🧹 Cleaning up...")
        self.is_session_running = False
        # Stop processes in reverse order
        self.signal_processor.stop_recording()
        self.device_manager.disconnect()
        self._disconnect_drone()
        print("✅ Cleanup complete")

    def _connect_drone(self):
        """Connect to DJI Tello if enabled."""
        if not self.enable_drone:
            if Tello is None:
                self.logger.warning("djitellopy not installed; drone control disabled.")
            else:
                self.logger.info("Drone control disabled by configuration.")
            return

        try:
            self.logger.info("Connecting to DJI Tello (expecting 192.168.10.1:8889)...")
            local_ip = self._get_local_ip_for_tello()
            if local_ip:
                self.logger.info("Local IP on Tello network: %s", local_ip)
            self.drone = Tello()
            self.drone.connect()
            battery = self.drone.get_battery()
            self.drone_connected = True
            self.logger.info("Drone connected (battery: %s%%)", battery)
        except Exception as e:
            self.logger.error("Drone connection failed: %s", e)
            self.enable_drone = False

    def _disconnect_drone(self):
        """Land (if needed) and close drone connection."""
        if not self.drone_connected or not self.drone:
            return

        try:
            if self.drone_in_air:
                self.drone.land()
                self.drone_in_air = False
        except Exception as e:
            print(f"⚠️  Drone landing error: {e}")

        try:
            self.drone.end()
        except Exception as e:
            self.logger.warning("Drone disconnect error: %s", e)

    def _get_local_ip_for_tello(self):
        """Best-effort local IP detection on the Tello network."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(1.0)
            sock.connect(("192.168.10.1", 8889))
            local_ip = sock.getsockname()[0]
            sock.close()
            return local_ip
        except Exception as e:
            self.logger.warning("Could not determine local IP on Tello network: %s", e)
            return None

    def _register_blink(self, blink_time):
        """Add a blink to the current sequence window."""
        self.blink_sequence.append(blink_time)
        self.last_sequence_blink_time = blink_time

        while self.blink_sequence and (blink_time - self.blink_sequence[0]) > self.sequence_max_window:
            self.blink_sequence.popleft()

        if self.blink_sequence:
            window_span = blink_time - self.blink_sequence[0]
            self.logger.info(
                "Blink registered (sequence_count=%d, window_span=%.2fs)",
                len(self.blink_sequence),
                window_span,
            )

    def _maybe_finalize_sequence(self, current_time):
        """Finalize a blink sequence when the user pauses."""
        if not self.blink_sequence:
            return

        if (current_time - self.last_sequence_blink_time) < self.sequence_idle_time:
            return

        count = len(self.blink_sequence)
        window_span = current_time - self.blink_sequence[0]
        self.logger.info(
            "Finalizing blink sequence (count=%d, span=%.2fs)",
            count,
            window_span,
        )

        if count >= 3:
            self._handle_triple_blink()
        elif count == 2:
            self._handle_double_blink()

        self.blink_sequence.clear()

    def _handle_double_blink(self):
        """Double blink -> takeoff."""
        self.logger.info("Double blink detected -> TAKEOFF")
        self._drone_takeoff()

    def _handle_triple_blink(self):
        """Triple blink -> land."""
        self.logger.info("Triple blink detected -> LAND")
        self._drone_land()

    def _drone_takeoff(self):
        if not self.enable_drone or not self.drone_connected:
            self.logger.warning("Drone not connected; takeoff skipped.")
            return
        if self.drone_in_air:
            self.logger.warning("Drone already in air.")
            return

        try:
            self.drone.takeoff()
            self.drone_in_air = True
        except Exception as e:
            self.logger.error("Takeoff failed: %s", e)

    def _drone_land(self):
        if not self.enable_drone or not self.drone_connected:
            self.logger.warning("Drone not connected; land skipped.")
            return
        if not self.drone_in_air:
            self.logger.warning("Drone already on ground.")
            return

        try:
            self.drone.land()
            self.drone_in_air = False
        except Exception as e:
            self.logger.error("Land failed: %s", e)

def main():
    """Main function to run the blink detector from the command line."""
    serial = sys.argv[1] if len(sys.argv) > 1 else None
    print("==========================================")
    print("  Real-time Modular BCI Blink Detector  ")
    print("==========================================")

    detector = BlinkDetector(favored_serial=serial)
    results = detector.run_complete_session()

    print("\n\n==========================================")
    print("         SESSION FINAL RESULTS          ")
    print("==========================================")
    print(f"Final Status: {results.get('status', 'completed')}")
    if results.get('message'):
        print(f"Message: {results.get('message')}")
    print(f"Blinks Detected: {results.get('blink_count', 'N/A')}")
    print("==========================================")


if __name__ == '__main__':
    main()
