"""
Device connection and electrode quality management.
Clean interface for BrainBit device operations.
"""

import time

from brainbit.session.connection import connect_to_brainbit


class DeviceManager:
    """
    Manages BrainBit device connection and electrode quality.
    
    Expected Output:
    - Connected BrainBit device with good electrode quality
    - Device status monitoring
    - Clean resource management
    """
    
    def __init__(self):
        self.sensor = None
        self.scanner = None
        self.is_connected = False
        self.device_info = None
        
    def connect(self, favored_serial=None, scan_time=10, check_quality=True):
        """
        Connect to BrainBit device with electrode quality check.
        
        Args:
            favored_serial: Preferred device serial number
            scan_time: Device scan time in seconds
            check_quality: Whether to check electrode quality
            
        Returns:
            bool: True if connection successful
            
        Expected Output:
        - Connected device with serial number
        - Electrode quality check passed
        - Device ready for recording
        """
        print("📡 CONNECTING TO BRAINBIT DEVICE")
        print("=" * 50)
        
        # Use existing connect function
        self.sensor, self.scanner = connect_to_brainbit(
            favored_serial, scan_time, check_quality=check_quality
        )
        
        if self.sensor:
            self.is_connected = True
            self.device_info = {
                'serial': favored_serial,
                'connected_at': time.time(),
                'electrode_quality': 'good' if check_quality else 'unknown'
            }
            print("✅ Device connected successfully!")
            return True
        else:
            print("❌ Failed to connect to device")
            return False
    
    def get_device_info(self):
        """
        Get device information and status.
        
        Returns:
            dict: Device information or None if not connected
            
        Expected Output:
        {
            'serial': '131472',
            'connected_at': timestamp,
            'electrode_quality': 'good',
            'is_connected': True
        }
        """
        if not self.is_connected:
            return None
        
        return {
            **self.device_info,
            'is_connected': self.is_connected,
            'connection_duration': time.time() - self.device_info['connected_at']
        }
    
    def disconnect(self):
        """
        Disconnect from device and clean up resources.
        
        Expected Output:
        - Device properly disconnected
        - Resources cleaned up
        - Connection status reset
        """
        print("🔌 Disconnecting from device...")
        
        try:
            if self.sensor:
                self.sensor.disconnect()
            if self.scanner:
                self.scanner.stop()
                
            self.is_connected = False
            self.device_info = None
            print("✅ Device disconnected successfully")
            return True
            
        except Exception as e:
            print(f"⚠️ Warning during disconnect: {e}")
            return False
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures cleanup"""
        self.disconnect()


def test_device_connection():
    """Test device connection functionality"""
    print("Testing Device Connection...")
    
    # Test context manager usage
    with DeviceManager() as device:
        if device.connect("131472"):
            info = device.get_device_info()
            print(f"Device info: {info}")
            time.sleep(2)
            print("✅ Connection test passed!")
        else:
            print("❌ Connection test failed!")


if __name__ == '__main__':
    test_device_connection()