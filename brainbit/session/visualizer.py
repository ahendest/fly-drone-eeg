import time
import threading
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
mplstyle.use('fast')


class LiveVisualizer:
    def __init__(self, update_rate=20):
        self.update_rate = update_rate  # FPS
        self.update_interval = 1.0 / update_rate
        
        self.running = False
        self.recorder = None
        
        # Matplotlib objects
        self.fig = None
        self.axes = None
        self.lines = None
        
        # Channel configuration
        self.channels = ['O1', 'O2', 'T3', 'T4']
        self.colors = ['cyan', 'red', 'lime', 'orange']
        
    def setup_plot(self):
        """Setup matplotlib figure and axes"""
        plt.ion()  # Interactive mode
        
        self.fig, self.axes = plt.subplots(4, 1, figsize=(12, 8), facecolor='black')
        self.fig.suptitle('Real-time BrainBit EEG Signal', color='white', fontsize=14)
        
        self.lines = []
        
        for i, (ax, channel, color) in enumerate(zip(self.axes, self.channels, self.colors)):
            ax.set_facecolor('black')
            ax.set_title(f'{channel} Channel', color='white', fontsize=10)
            ax.set_ylabel('Voltage (V)', color='white', fontsize=8)
            ax.tick_params(colors='white')
            ax.grid(True, alpha=0.3, color='gray')
            
            # Create line object for fast updating
            line, = ax.plot([], [], color=color, linewidth=1)
            self.lines.append(line)
        
        self.axes[-1].set_xlabel('Time (seconds)', color='white', fontsize=8)
        plt.tight_layout()
        plt.subplots_adjust(top=0.95)
    
    def update_plot(self, time_data, channel_data):
        """Update the plot with new data"""
        if not self.fig or not self.lines:
            return
            
        # Update each line
        for i, (line, channel) in enumerate(zip(self.lines, self.channels)):
            line.set_data(time_data, channel_data[channel])
            
            # Update axis limits
            self.axes[i].set_xlim(time_data[0], time_data[-1])
            
            # Auto-scale y-axis centered around 0
            y_data = channel_data[channel]
            if len(y_data) > 0:
                # Remove DC offset by centering around mean
                y_mean = np.mean(y_data)
                y_centered = y_data - y_mean
                y_std = np.std(y_centered)
                
                if y_std > 0:
                    # Set symmetric limits around 0
                    y_range = 3 * y_std
                    self.axes[i].set_ylim(-y_range, y_range)
                    
                    # Add a horizontal line at y=0 for reference
                    if not hasattr(self.axes[i], '_zero_line'):
                        self.axes[i]._zero_line = self.axes[i].axhline(y=0, color='white', 
                                                                       alpha=0.3, linewidth=0.5)
                    
                    # Update the plotted data to be centered around 0
                    line.set_data(time_data, y_centered)
        
        # Redraw
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
    
    def start_visualization(self, recorder):
        """Start real-time visualization"""
        if self.running:
            return False
            
        self.recorder = recorder
        self.running = True
        
        # Setup plot
        self.setup_plot()
        
        # Wait for initial data
        print("Waiting for initial data...")
        time.sleep(2)
        
        print("Starting visualization...")
        print("Press Ctrl+C to stop.")
        
        try:
            while self.running:
                if self.recorder and self.recorder.is_recording():
                    plot_data = self.recorder.get_realtime_data()
                    
                    if plot_data is not None:
                        time_data, channel_data = plot_data
                        self.update_plot(time_data, channel_data)
                
                time.sleep(self.update_interval)
                
        except KeyboardInterrupt:
            print("\nStopping visualization...")
        finally:
            self.stop_visualization()
        
        return True
    
    def stop_visualization(self):
        """Stop visualization"""
        self.running = False
        if self.fig:
            plt.close(self.fig)
            self.fig = None
            self.axes = None
            self.lines = None
    
    def is_running(self):
        """Check if visualization is running"""
        return self.running
    
    def set_update_rate(self, rate):
        """Set visualization update rate (FPS)"""
        self.update_rate = rate
        self.update_interval = 1.0 / rate
    
    def get_status(self):
        """Get visualization status"""
        return {
            'running': self.running,
            'update_rate': self.update_rate,
            'recorder_connected': self.recorder is not None,
            'recorder_recording': self.recorder.is_recording() if self.recorder else False
        }