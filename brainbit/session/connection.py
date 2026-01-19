import time
import threading
from neurosdk.scanner import Scanner, SensorFamily, SensorCommand

def check_electrode_quality(sensor, check_duration=10, continuous=False):
    """
    Check electrode placement quality by measuring resistance.
    
    Args:
        sensor: Connected BrainBit sensor
        check_duration: Duration in seconds to check resistance
        
    Returns:
        dict: Resistance values for each channel and quality assessment
    """
    print(f"Checking electrode quality for {check_duration} seconds...")
    print("Real-time feedback (press Ctrl+C to stop early):")
    
    resistance_data = []
    last_status = {'O1': '❌', 'O2': '❌', 'T3': '❌', 'T4': '❌'}
    
    def on_resistance_data_received(_, data):
        nonlocal last_status
        resistance_values = {
            'O1': data.O1,
            'O2': data.O2,
            'T3': data.T3,
            'T4': data.T4
        }
        resistance_data.append(resistance_values)
        
        # Real-time feedback
        current_status = {}
        for channel, resistance in resistance_values.items():
            if resistance == float('inf'):
                current_status[channel] = '❌'
            elif resistance > 100000:  # Very high resistance
                current_status[channel] = '🔴'
            elif resistance > 10000:   # High resistance
                current_status[channel] = '🟡'
            elif resistance > 2500:    # Moderate resistance
                current_status[channel] = '🟠'
            else:                      # Good resistance
                current_status[channel] = '✅'
        
        # Only print if status changed
        if current_status != last_status:
            status_line = f"  O1:{current_status['O1']} O2:{current_status['O2']} T3:{current_status['T3']} T4:{current_status['T4']}"
            print(f"\r{status_line}", end='', flush=True)
            last_status = current_status.copy()
    
    # Set up resistance callback
    sensor.resistDataReceived = on_resistance_data_received
    
    try:
        # Start resistance measurement
        sensor.exec_command(SensorCommand.StartResist)
        print("Starting resistance measurement...")
        
        # Collect data for specified duration
        time.sleep(check_duration)
        
        # Stop resistance measurement
        sensor.exec_command(SensorCommand.StopResist)
        sensor.resistDataReceived = None
        
        if not resistance_data:
            print("No resistance data received")
            return None
        
        # Calculate average resistance values
        avg_resistance = {
            'O1': sum(d['O1'] for d in resistance_data) / len(resistance_data),
            'O2': sum(d['O2'] for d in resistance_data) / len(resistance_data),
            'T3': sum(d['T3'] for d in resistance_data) / len(resistance_data),
            'T4': sum(d['T4'] for d in resistance_data) / len(resistance_data)
        }
        
        # Quality assessment (BrainBit upper limit is 2500 Ohm)
        quality_threshold = 2500
        quality_assessment = {}
        
        print("\nElectrode Quality Report:")
        print("=" * 30)
        
        for channel, resistance in avg_resistance.items():
            if resistance == float('inf'):
                quality = "Poor - No contact"
                status = "❌"
            elif resistance > quality_threshold:
                quality = "Poor - High resistance"
                status = "❌"
            elif resistance > quality_threshold * 0.8:  # 80% of threshold
                quality = "Fair - Moderate resistance"
                status = "⚠️"
            else:
                quality = "Good - Low resistance"
                status = "✅"
            
            quality_assessment[channel] = {
                'resistance': resistance,
                'quality': quality,
                'status': status
            }
            
            print(f"{channel}: {resistance:.1f} Ω - {quality} {status}")
        
        # Overall assessment
        good_channels = sum(1 for q in quality_assessment.values() if "Good" in q['quality'])
        total_channels = len(quality_assessment)
        
        print(f"\nOverall: {good_channels}/{total_channels} channels have good contact")
        
        if good_channels == total_channels:
            print("✅ All electrodes have good contact - Ready to record!")
        elif good_channels >= total_channels * 0.5:
            print("⚠️ Most electrodes have acceptable contact - Consider adjusting placement")
        else:
            print("❌ Poor electrode contact - Please adjust electrode placement")
        
        return {
            'avg_resistance': avg_resistance,
            'quality_assessment': quality_assessment,
            'good_channels': good_channels,
            'total_channels': total_channels,
            'overall_quality': good_channels / total_channels
        }
        
    except Exception as e:
        print(f"Error during resistance measurement: {e}")
        # Make sure to stop resistance measurement and cleanup
        try:
            sensor.exec_command(SensorCommand.StopResist)
            sensor.resistDataReceived = None
        except:
            pass
        return None


def continuous_quality_monitor(sensor):
    """
    Continuously monitor electrode quality until all channels are good.
    Press 'q' + Enter to quit, 'c' + Enter to continue with current quality.
    """
    print("CONTINUOUS ELECTRODE QUALITY MONITOR")
    print("=" * 50)
    print("Monitor will run until all electrodes show ✅ (good contact)")
    print("Controls:")
    print("  - 'q' + Enter: Quit and abort connection")
    print("  - 'c' + Enter: Continue with current quality")
    print("  - Adjust headband and wait for all ✅ to appear")
    print("=" * 50)
    
    import select
    import sys
    
    resistance_data = []
    last_status = {'O1': '❌', 'O2': '❌', 'T3': '❌', 'T4': '❌'}
    all_good = False
    
    def on_resistance_data_received(_, data):
        nonlocal last_status, all_good
        resistance_values = {
            'O1': data.O1,
            'O2': data.O2,
            'T3': data.T3,
            'T4': data.T4
        }
        resistance_data.append(resistance_values)
        
        # Real-time feedback
        current_status = {}
        for channel, resistance in resistance_values.items():
            if resistance == float('inf'):
                current_status[channel] = '❌'
            elif resistance > 100000:  # Very high resistance
                current_status[channel] = '🔴'
            elif resistance > 10000:   # High resistance
                current_status[channel] = '🟡'
            elif resistance > 2500:    # Moderate resistance
                current_status[channel] = '🟠'
            else:                      # Good resistance
                current_status[channel] = '✅'
        
        # Check if all channels are good
        all_good = all(status == '✅' for status in current_status.values())
        
        # Only print if status changed
        if current_status != last_status:
            status_line = f"  O1:{current_status['O1']} O2:{current_status['O2']} T3:{current_status['T3']} T4:{current_status['T4']}"
            if all_good:
                status_line += " 🎉 ALL GOOD! Press Enter to continue"
            print(f"\r{status_line}", end='', flush=True)
            last_status = current_status.copy()
    
    # Set up resistance callback
    sensor.resistDataReceived = on_resistance_data_received
    
    try:
        # Start resistance measurement
        sensor.exec_command(SensorCommand.StartResist)
        print("Starting continuous resistance monitoring...")
        
        while True:
            # Check for keyboard input (non-blocking)
            if sys.stdin in select.select([sys.stdin], [], [], 0.1)[0]:
                user_input = input().strip().lower()
                if user_input == 'q':
                    print("\nUser requested quit.")
                    return False
                elif user_input == 'c':
                    print("\nUser requested continue with current quality.")
                    break
                elif all_good:
                    print("\n✅ All electrodes have good contact! Continuing...")
                    break
            
            # If all channels are good, auto-continue after showing message
            if all_good:
                time.sleep(2)  # Show the success message for 2 seconds
                print("\n✅ All electrodes have good contact! Continuing...")
                break
                
            time.sleep(0.1)  # Small delay to prevent busy waiting
        
        # Stop resistance measurement
        sensor.exec_command(SensorCommand.StopResist)
        sensor.resistDataReceived = None
        return True
        
    except KeyboardInterrupt:
        print("\nContinuous monitoring interrupted by user.")
        sensor.exec_command(SensorCommand.StopResist)
        sensor.resistDataReceived = None
        return False
    except Exception as e:
        print(f"\nError during continuous monitoring: {e}")
        try:
            sensor.exec_command(SensorCommand.StopResist)
            sensor.resistDataReceived = None
        except:
            pass
        return False


def connect_to_brainbit(favored_serial=None, scan_time=15, check_quality=False):
    """
    Scans for BrainBit devices for a specified time and connects to the first one found.
    
    Args:
        favored_serial: Preferred device serial number
        scan_time: Device scan time in seconds
        check_quality: Whether to check electrode quality after connection
        
    Returns:
        tuple: (sensor, scanner) or (None, None) if failed.
        The scanner is kept alive to maintain connection stability.
    """
    scanner = Scanner([SensorFamily.LEBrainBit])
    print(f"Scanning for BrainBit devices for {scan_time} seconds...")
    scanner.start()
    time.sleep(scan_time)
    # Keep scanner alive - don't stop it here!

    sensors_info = scanner.sensors()
    if not sensors_info:
        print("No BrainBit devices found.")
        scanner.stop()
        return None, None

    print(f"Found {len(sensors_info)} device(s):")
    for s in sensors_info:
        print(f"  - {s.Name} (Serial: {s.SerialNumber})")

    # Select device based on favored serial or first available
    selected_sensor = None
    if favored_serial:
        for s in sensors_info:
            if str(s.SerialNumber) == str(favored_serial):
                selected_sensor = s
                print(f"Selected favored device: {s.Name} ({s.SerialNumber})")
                break
        if not selected_sensor:
            print(f"Favored serial {favored_serial} not found, using first available device")
    
    if not selected_sensor:
        selected_sensor = sensors_info[0]
        print(f"Selected device: {selected_sensor.Name} ({selected_sensor.SerialNumber})")

    sensor_info = selected_sensor

    sensor_ref = {"sensor": None}
    def create_and_connect():
        try:
            print(f"Creating sensor for {sensor_info.Name}...")
            # According to the documentation, the device is automatically connected upon creation.
            sensor = scanner.create_sensor(sensor_info)

            # This callback handles subsequent state changes, like a disconnection.
            def on_sensor_state_changed(s, state):
                print(f'Sensor {sensor_info.Name} state changed to: {state}')

            sensor.sensorStateChanged = on_sensor_state_changed
            print(f"Sensor for {sensor_info.Name} created successfully and is connected.")
            sensor_ref["sensor"] = sensor
        except Exception as e:
            print(f"Failed to create sensor: {e}")

    conn_thread = threading.Thread(target=create_and_connect)
    conn_thread.start()
    conn_thread.join()

    sensor = sensor_ref["sensor"]
    
    # Check electrode quality if requested
    if check_quality and sensor:
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            print("\n" + "="*50)
            print(f"ELECTRODE QUALITY CHECK (Attempt {retry_count + 1}/{max_retries})")
            print("="*50)
            quality_result = check_electrode_quality(sensor)
            
            if quality_result and quality_result['overall_quality'] >= 0.5:
                print("✅ Electrode quality is acceptable!")
                break
            elif quality_result:
                print(f"\n❌ Poor electrode quality: {quality_result['good_channels']}/{quality_result['total_channels']} channels have good contact")
                
                if retry_count < max_retries - 1:
                    print("\nPlease adjust the headband positioning:")
                    print("- Ensure electrodes make good contact with skin")
                    print("- Clean electrode surfaces if needed")
                    print("- Apply conductive gel if available")
                    
                    retry_response = input(f"\nOptions: (r)etry / (c)ontinuous monitor / (s)kip / (n)o: ")
                    if retry_response.lower() in ['n', 'no']:
                        print("Connection aborted by user.")
                        sensor.disconnect()
                        scanner.stop()
                        return None, None
                    elif retry_response.lower() in ['skip', 's']:
                        print("Skipping quality check and continuing...")
                        break
                    elif retry_response.lower() in ['c', 'continuous']:
                        print("Starting continuous monitoring...")
                        if continuous_quality_monitor(sensor):
                            print("✅ Continuous monitoring completed successfully!")
                            break
                        else:
                            print("Continuous monitoring aborted.")
                            sensor.disconnect()
                            scanner.stop()
                            return None, None
                    
                    retry_count += 1
                else:
                    # Last attempt
                    response = input("\nFinal attempt failed. Continue anyway? (y/n): ")
                    if response.lower() not in ['y', 'yes']:
                        print("Connection aborted due to poor electrode quality.")
                        sensor.disconnect()
                        scanner.stop()
                        return None, None
                    break
            else:
                print("❌ Could not measure electrode quality")
                if retry_count < max_retries - 1:
                    retry_response = input(f"\nRetry quality check? (y/n): ")
                    if retry_response.lower() not in ['y', 'yes']:
                        break
                    retry_count += 1
                else:
                    break
        
        print("="*50)
    
    return sensor, scanner
