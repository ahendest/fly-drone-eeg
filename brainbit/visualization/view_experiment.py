import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from datetime import datetime
import argparse


class ExperimentViewer:
    def __init__(self, csv_file):
        """
        Initialize the experiment viewer with CSV data.
        
        Args:
            csv_file: Path to the experiment CSV file
        """
        self.csv_file = csv_file
        self.data = None
        self.channels = ['O1', 'O2', 'T3', 'T4']
        self.colors = ['cyan', 'red', 'lime', 'orange']
        
        # Load data
        self.load_data()
    
    def load_data(self):
        """Load and validate CSV data"""
        if not os.path.exists(self.csv_file):
            print(f"Error: File {self.csv_file} not found!")
            return False
        
        try:
            self.data = pd.read_csv(self.csv_file)
            print(f"📊 Loaded {len(self.data)} samples from {self.csv_file}")
            
            # Validate required columns
            required_cols = ['window', 'label', 'experiment_time', 'O1', 'O2', 'T3', 'T4']
            missing_cols = [col for col in required_cols if col not in self.data.columns]
            if missing_cols:
                print(f"Warning: Missing columns: {missing_cols}")
            
            # Show data summary
            self.show_summary()
            return True
            
        except Exception as e:
            print(f"Error loading CSV: {e}")
            return False
    
    def show_summary(self):
        """Display experiment summary statistics"""
        if self.data is None:
            return
        
        print("\n" + "=" * 60)
        print("EXPERIMENT SUMMARY")
        print("=" * 60)
        
        # Basic stats
        total_samples = len(self.data)
        total_windows = self.data['window'].nunique()
        total_time = self.data['experiment_time'].max()
        
        print(f"Total samples: {total_samples}")
        print(f"Total windows: {total_windows}")
        print(f"Duration: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
        
        # Label distribution
        label_counts = self.data['label'].value_counts().sort_index()
        print(f"\nLabel Distribution:")
        for label, count in label_counts.items():
            label_name = "REST" if label == 0 else "BLINK"
            percentage = (count / total_samples) * 100
            print(f"  {label} ({label_name}): {count} samples ({percentage:.1f}%)")
        
        # Window analysis
        print(f"\nWindow Analysis:")
        window_counts = self.data.groupby('window').size()
        print(f"  Average samples per window: {window_counts.mean():.1f}")
        print(f"  Min samples per window: {window_counts.min()}")
        print(f"  Max samples per window: {window_counts.max()}")
        
        # Data quality
        print(f"\nData Quality:")
        for channel in self.channels:
            if channel in self.data.columns:
                channel_data = self.data[channel]
                print(f"  {channel}: Range {channel_data.min():.6f} to {channel_data.max():.6f}")
    
    def plot_full_recording(self, save_plot=False):
        """
        Plot the entire recording with labels.
        """
        if self.data is None:
            return
        
        print("\n📈 Plotting full recording...")
        
        # Create figure
        fig, axes = plt.subplots(len(self.channels), 1, figsize=(15, 10))
        fig.suptitle(f'Full EEG Recording\n{os.path.basename(self.csv_file)}', fontsize=14)
        
        # Plot each channel
        for i, (channel, color) in enumerate(zip(self.channels, self.colors)):
            if channel not in self.data.columns:
                continue
                
            ax = axes[i]
            
            # Plot signal
            ax.plot(self.data['experiment_time'], self.data[channel], 
                   color=color, linewidth=0.5, alpha=0.8)
            
            # Add label background
            rest_mask = self.data['label'] == 0
            blink_mask = self.data['label'] == 1
            
            # Background coloring for labels
            if rest_mask.any():
                ax.fill_between(self.data['experiment_time'], 
                               self.data[channel].min(), self.data[channel].max(),
                               where=rest_mask, alpha=0.1, color='green', label='REST')
            
            if blink_mask.any():
                ax.fill_between(self.data['experiment_time'], 
                               self.data[channel].min(), self.data[channel].max(),
                               where=blink_mask, alpha=0.1, color='red', label='BLINK')
            
            # Formatting
            ax.set_title(f'{channel} Channel', fontsize=12)
            ax.set_ylabel('Voltage (V)', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Only show legend on first subplot
            if i == 0:
                ax.legend(loc='upper right')
        
        # Final formatting
        axes[-1].set_xlabel('Time (seconds)', fontsize=10)
        plt.tight_layout()
        
        if save_plot:
            save_name = f"{os.path.splitext(self.csv_file)[0]}_full_recording.png"
            plt.savefig(save_name, dpi=300, bbox_inches='tight')
            print(f"💾 Plot saved to {save_name}")
        
        plt.show()
    
    def plot_by_window(self, window_start=0, window_count=10, save_plot=False):
        """
        Plot specific windows side by side.
        
        Args:
            window_start: Starting window index
            window_count: Number of windows to plot
            save_plot: Whether to save the plot
        """
        if self.data is None:
            return
        
        print(f"\n📊 Plotting windows {window_start} to {window_start + window_count - 1}...")
        
        # Calculate subplot grid
        cols = min(5, window_count)
        rows = (window_count + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
        fig.suptitle(f'EEG Windows {window_start}-{window_start + window_count - 1}\n{os.path.basename(self.csv_file)}', fontsize=14)
        
        # Ensure axes is always 2D
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Plot each window
        for i in range(window_count):
            window_idx = window_start + i
            row = i // cols
            col = i % cols
            
            # Get window data
            window_data = self.data[self.data['window'] == window_idx]
            
            if len(window_data) == 0:
                axes[row, col].text(0.5, 0.5, f'Window {window_idx}\nNo Data', 
                                   ha='center', va='center', transform=axes[row, col].transAxes)
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
                continue
            
            # Get label and time
            label = window_data['label'].iloc[0]
            label_name = "REST" if label == 0 else "BLINK"
            label_color = 'green' if label == 0 else 'red'
            
            # Plot all channels
            for channel, color in zip(self.channels, self.colors):
                if channel in window_data.columns:
                    # Center the signal around its mean
                    signal = window_data[channel].values
                    signal_centered = signal - np.mean(signal)
                    
                    axes[row, col].plot(window_data['experiment_time'], signal_centered, 
                                       color=color, linewidth=1, alpha=0.7, label=channel)
            
            # Formatting
            axes[row, col].set_title(f'Window {window_idx}\n{label_name}', 
                                    color=label_color, fontweight='bold')
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].set_ylabel('Voltage (V)', fontsize=8)
            
            # Only show legend on first subplot
            if i == 0:
                axes[row, col].legend(loc='upper right', fontsize=8)
        
        # Hide empty subplots
        for i in range(window_count, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_plot:
            save_name = f"{os.path.splitext(self.csv_file)[0]}_windows_{window_start}-{window_start + window_count - 1}.png"
            plt.savefig(save_name, dpi=300, bbox_inches='tight')
            print(f"💾 Plot saved to {save_name}")
        
        plt.show()
    
    def plot_label_comparison(self, save_plot=False):
        """
        Plot REST vs BLINK comparison.
        """
        if self.data is None:
            return
        
        print("\n🔍 Plotting label comparison...")
        
        # Separate data by label
        rest_data = self.data[self.data['label'] == 0]
        blink_data = self.data[self.data['label'] == 1]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'REST vs BLINK Comparison\n{os.path.basename(self.csv_file)}', fontsize=14)
        
        # Plot each channel
        for i, (channel, color) in enumerate(zip(self.channels, self.colors)):
            if channel not in self.data.columns:
                continue
                
            row = i // 2
            col = i % 2
            ax = axes[row, col]
            
            # Plot histograms
            if len(rest_data) > 0:
                ax.hist(rest_data[channel], bins=50, alpha=0.6, color='green', 
                       label=f'REST (n={len(rest_data)})', density=True)
            
            if len(blink_data) > 0:
                ax.hist(blink_data[channel], bins=50, alpha=0.6, color='red', 
                       label=f'BLINK (n={len(blink_data)})', density=True)
            
            # Statistics
            if len(rest_data) > 0 and len(blink_data) > 0:
                rest_mean = rest_data[channel].mean()
                rest_std = rest_data[channel].std()
                blink_mean = blink_data[channel].mean()
                blink_std = blink_data[channel].std()
                
                ax.axvline(rest_mean, color='green', linestyle='--', alpha=0.8)
                ax.axvline(blink_mean, color='red', linestyle='--', alpha=0.8)
                
                ax.text(0.02, 0.98, f'REST: μ={rest_mean:.6f}, σ={rest_std:.6f}', 
                       transform=ax.transAxes, va='top', fontsize=8, color='green')
                ax.text(0.02, 0.90, f'BLINK: μ={blink_mean:.6f}, σ={blink_std:.6f}', 
                       transform=ax.transAxes, va='top', fontsize=8, color='red')
            
            # Formatting
            ax.set_title(f'{channel} Channel Distribution', fontsize=12)
            ax.set_xlabel('Voltage (V)', fontsize=10)
            ax.set_ylabel('Density', fontsize=10)
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            save_name = f"{os.path.splitext(self.csv_file)[0]}_label_comparison.png"
            plt.savefig(save_name, dpi=300, bbox_inches='tight')
            print(f"💾 Plot saved to {save_name}")
        
        plt.show()
    
    def interactive_menu(self):
        """Interactive menu for viewing data"""
        while True:
            print("\n" + "=" * 60)
            print("EXPERIMENT VIEWER - INTERACTIVE MENU")
            print("=" * 60)
            print("1. Show summary")
            print("2. Plot full recording")
            print("3. Plot specific windows")
            print("4. Plot label comparison")
            print("5. Exit")
            
            choice = input("\nEnter choice (1-5): ").strip()
            
            if choice == '1':
                self.show_summary()
            elif choice == '2':
                save = input("Save plot? (y/n): ").strip().lower() == 'y'
                self.plot_full_recording(save_plot=save)
            elif choice == '3':
                try:
                    start = int(input("Start window (0-based): ").strip())
                    count = int(input("Number of windows: ").strip())
                    save = input("Save plot? (y/n): ").strip().lower() == 'y'
                    self.plot_by_window(start, count, save_plot=save)
                except ValueError:
                    print("Invalid input. Please enter numbers.")
            elif choice == '4':
                save = input("Save plot? (y/n): ").strip().lower() == 'y'
                self.plot_label_comparison(save_plot=save)
            elif choice == '5':
                print("Goodbye!")
                break
            else:
                print("Invalid choice. Please try again.")


def find_csv_files():
    """Find all CSV files in the current directory"""
    import glob
    csv_files = glob.glob("*.csv")
    return sorted(csv_files)

def select_csv_file():
    """Interactive CSV file selection"""
    csv_files = find_csv_files()
    
    if not csv_files:
        print("No CSV files found in current directory!")
        return None
    
    print("\n📁 Available CSV files:")
    print("=" * 50)
    for i, file in enumerate(csv_files, 1):
        # Get file size and modification time
        file_size = os.path.getsize(file)
        mod_time = datetime.fromtimestamp(os.path.getmtime(file))
        
        print(f"{i}. {file}")
        print(f"   Size: {file_size:,} bytes | Modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    while True:
        try:
            choice = input(f"\nSelect file (1-{len(csv_files)}): ").strip()
            if choice.isdigit():
                index = int(choice) - 1
                if 0 <= index < len(csv_files):
                    return csv_files[index]
            print("Invalid choice. Please try again.")
        except KeyboardInterrupt:
            print("\nCancelled.")
            return None

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='View EEG experiment data')
    parser.add_argument('csv_file', nargs='?', help='Path to experiment CSV file (optional)')
    parser.add_argument('--plot', choices=['full', 'windows', 'comparison'], 
                       help='Plot type to generate')
    parser.add_argument('--window-start', type=int, default=0,
                       help='Starting window for window plot')
    parser.add_argument('--window-count', type=int, default=10,
                       help='Number of windows to plot')
    parser.add_argument('--save', action='store_true',
                       help='Save plots to files')
    
    args = parser.parse_args()
    
    # Get CSV file
    csv_file = args.csv_file
    if not csv_file:
        csv_file = select_csv_file()
        if not csv_file:
            return
    
    # Create viewer
    viewer = ExperimentViewer(csv_file)
    
    if args.plot:
        # Non-interactive mode
        if args.plot == 'full':
            viewer.plot_full_recording(save_plot=args.save)
        elif args.plot == 'windows':
            viewer.plot_by_window(args.window_start, args.window_count, save_plot=args.save)
        elif args.plot == 'comparison':
            viewer.plot_label_comparison(save_plot=args.save)
    else:
        # Interactive mode
        viewer.interactive_menu()


if __name__ == '__main__':
    main()