#!/usr/bin/env python3
"""
Classification validation script for testing preprocessing effectiveness.
Selects REST baseline windows and tests classification on both BLINK and REST windows.
"""

import numpy as np
import pandas as pd
import glob
from bci.preprocessing_fixed import FixedRealTimePreprocessor as OfflinePreprocessor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


class ClassificationValidator:
    """
    Validates preprocessing effectiveness by testing classification accuracy
    using REST baseline and both BLINK/REST test windows.
    """
    
    def __init__(self, csv_file):
        self.csv_file = csv_file
        self.preprocessor = OfflinePreprocessor()
        self.data = None
        self.features = None
        self.window_labels = None
        
    def load_and_preprocess(self):
        """Load CSV data and extract preprocessed features"""
        print(f"Loading data from {self.csv_file}...")
        
        # Load raw data
        self.data = pd.read_csv(self.csv_file)
        print(f"Loaded {len(self.data)} samples")
        
        # Check if we have enough data for preprocessing
        min_samples_required = 250  # At least 1 second of data at 250Hz
        if len(self.data) < min_samples_required:
            raise ValueError(f"Insufficient data: {len(self.data)} samples < {min_samples_required} required")
        
        # Extract signals and apply preprocessing
        raw_signals = self.data[['O1', 'O2', 'T3', 'T4']].values
        filtered_signals = self.preprocessor.apply_filters(raw_signals)
        
        # Extract features
        self.features = self.preprocessor.extract_features(filtered_signals)
        
        # Get corresponding labels for feature windows
        window_size = 250  # 1 second windows
        self.window_labels = []
        
        for i in range(len(self.features)):
            start_idx = i * window_size
            if start_idx < len(self.data):
                window_label = self.data.iloc[start_idx]['label']
                self.window_labels.append(window_label)
        
        self.window_labels = np.array(self.window_labels)
        
        print(f"Extracted {len(self.features)} feature windows")
        print(f"REST windows: {np.sum(self.window_labels == 0)}")
        print(f"BLINK windows: {np.sum(self.window_labels == 1)}")
        
        return True
    
    def select_baseline_windows(self, n_baseline=5):
        """
        Select REST windows to use as baseline for threshold setting.
        
        Args:
            n_baseline: Number of REST windows to use as baseline
            
        Returns:
            baseline_features: Features from baseline windows
            baseline_indices: Indices of selected baseline windows
        """
        rest_indices = np.where(self.window_labels == 0)[0]
        
        if len(rest_indices) < n_baseline:
            print(f"Warning: Only {len(rest_indices)} REST windows available, using all")
            n_baseline = len(rest_indices)
        
        # Select first n_baseline REST windows for consistency
        baseline_indices = rest_indices[:n_baseline]
        baseline_features = self.features[baseline_indices]
        
        print(f"Selected {len(baseline_indices)} REST windows as baseline")
        return baseline_features, baseline_indices
    
    def calculate_baseline_thresholds(self, baseline_features, threshold_multiplier=2.5):
        """
        Calculate feature thresholds based on baseline statistics.
        
        Args:
            baseline_features: Feature matrix from baseline windows
            threshold_multiplier: How many standard deviations above mean
            
        Returns:
            thresholds: Threshold values for each feature
            baseline_stats: Mean and std of baseline features
        """
        baseline_mean = np.mean(baseline_features, axis=0)
        baseline_std = np.std(baseline_features, axis=0)
        
        # Set thresholds as mean + threshold_multiplier * std
        thresholds = baseline_mean + threshold_multiplier * baseline_std
        
        baseline_stats = {
            'mean': baseline_mean,
            'std': baseline_std,
            'threshold_multiplier': threshold_multiplier
        }
        
        return thresholds, baseline_stats
    
    def classify_windows(self, test_features, thresholds, min_features_exceeded=3):
        """
        Classify test windows based on feature thresholds.
        
        Args:
            test_features: Feature matrix for test windows
            thresholds: Threshold values for each feature
            min_features_exceeded: Minimum features that must exceed threshold
            
        Returns:
            predictions: Binary predictions (0=REST, 1=BLINK)
        """
        # Check which features exceed thresholds
        exceeded = test_features > thresholds
        
        # Count features exceeded per window
        n_exceeded = np.sum(exceeded, axis=1)
        
        # Classify as BLINK if enough features exceed threshold
        predictions = (n_exceeded >= min_features_exceeded).astype(int)
        
        return predictions, n_exceeded
    
    def validate_classification(self, baseline_ratio=0.3, threshold_multiplier=2.5):
        """
        Complete validation pipeline: baseline selection, threshold setting, and testing.
        
        Args:
            baseline_ratio: Fraction of REST windows to use as baseline
            threshold_multiplier: Multiplier for threshold calculation
            
        Returns:
            results: Dictionary with validation results
        """
        if self.features is None:
            self.load_and_preprocess()
        
        print("\n" + "=" * 60)
        print("CLASSIFICATION VALIDATION")
        print("=" * 60)
        
        # Select baseline windows
        rest_indices = np.where(self.window_labels == 0)[0]
        n_baseline = max(1, int(len(rest_indices) * baseline_ratio))
        baseline_features, baseline_indices = self.select_baseline_windows(n_baseline)
        
        # Calculate thresholds
        thresholds, baseline_stats = self.calculate_baseline_thresholds(
            baseline_features, threshold_multiplier
        )
        
        # Prepare test set (excluding baseline windows)
        all_indices = np.arange(len(self.features))
        test_indices = np.setdiff1d(all_indices, baseline_indices)
        test_features = self.features[test_indices]
        test_labels = self.window_labels[test_indices]
        
        print(f"\nTest set: {len(test_indices)} windows")
        print(f"  REST: {np.sum(test_labels == 0)}")
        print(f"  BLINK: {np.sum(test_labels == 1)}")
        
        # Test different minimum feature thresholds
        best_accuracy = 0
        best_min_features = 3
        results = {}
        
        print(f"\nTesting classification with different minimum feature requirements:")
        print("-" * 60)
        
        for min_features in range(1, 8):
            predictions, n_exceeded = self.classify_windows(test_features, thresholds, min_features)
            accuracy = accuracy_score(test_labels, predictions)
            
            print(f"Min features = {min_features}: Accuracy = {accuracy:.3f}")
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_min_features = min_features
            
            results[min_features] = {
                'accuracy': accuracy,
                'predictions': predictions,
                'n_exceeded': n_exceeded
            }
        
        # Detailed results for best parameters
        best_predictions = results[best_min_features]['predictions']
        best_n_exceeded = results[best_min_features]['n_exceeded']
        
        print(f"\n" + "=" * 40)
        print(f"BEST RESULTS (min_features = {best_min_features})")
        print("=" * 40)
        print(f"Overall Accuracy: {best_accuracy:.3f}")
        
        # Per-class accuracy
        rest_mask = test_labels == 0
        blink_mask = test_labels == 1
        
        if np.any(rest_mask):
            rest_accuracy = accuracy_score(test_labels[rest_mask], best_predictions[rest_mask])
            print(f"REST Accuracy: {rest_accuracy:.3f}")
        
        if np.any(blink_mask):
            blink_accuracy = accuracy_score(test_labels[blink_mask], best_predictions[blink_mask])
            print(f"BLINK Accuracy: {blink_accuracy:.3f}")
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, best_predictions)
        print(f"\nConfusion Matrix:")
        print(f"              Predicted")
        print(f"              REST  BLINK")
        print(f"Actual REST   {cm[0,0]:4d}  {cm[0,1]:4d}")
        print(f"      BLINK   {cm[1,0]:4d}  {cm[1,1]:4d}")
        
        # Feature analysis
        print(f"\nFeature Analysis:")
        feature_names = self.preprocessor._get_feature_names()
        feature_importance = np.mean(test_features > thresholds, axis=0)
        
        # Top 5 most triggered features
        top_features = np.argsort(feature_importance)[-5:]
        print("Top 5 most frequently triggered features:")
        for i, feat_idx in enumerate(reversed(top_features)):
            print(f"  {i+1}. {feature_names[feat_idx]}: {feature_importance[feat_idx]:.3f}")
        
        # Store complete results
        validation_results = {
            'best_accuracy': best_accuracy,
            'best_min_features': best_min_features,
            'threshold_multiplier': threshold_multiplier,
            'baseline_ratio': baseline_ratio,
            'confusion_matrix': cm,
            'all_results': results,
            'baseline_stats': baseline_stats,
            'thresholds': thresholds,
            'feature_importance': feature_importance,
            'test_labels': test_labels,
            'best_predictions': best_predictions
        }
        
        return validation_results
    
    def plot_results(self, validation_results, save_plot=False):
        """Plot validation results"""
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'Classification Validation Results\n{self.csv_file}', fontsize=14)
        
        # 1. Accuracy vs minimum features
        min_features_list = list(validation_results['all_results'].keys())
        accuracies = [validation_results['all_results'][mf]['accuracy'] for mf in min_features_list]
        
        axes[0,0].plot(min_features_list, accuracies, 'bo-')
        axes[0,0].axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Random')
        axes[0,0].set_xlabel('Minimum Features Required')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].set_title('Accuracy vs Feature Threshold')
        axes[0,0].grid(True, alpha=0.3)
        axes[0,0].legend()
        
        # 2. Confusion matrix heatmap
        cm = validation_results['confusion_matrix']
        im = axes[0,1].imshow(cm, cmap='Blues')
        axes[0,1].set_xticks([0, 1])
        axes[0,1].set_yticks([0, 1])
        axes[0,1].set_xticklabels(['REST', 'BLINK'])
        axes[0,1].set_yticklabels(['REST', 'BLINK'])
        axes[0,1].set_xlabel('Predicted')
        axes[0,1].set_ylabel('Actual')
        axes[0,1].set_title('Confusion Matrix')
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                axes[0,1].text(j, i, str(cm[i, j]), ha="center", va="center")
        
        # 3. Feature importance
        feature_importance = validation_results['feature_importance']
        top_10_idx = np.argsort(feature_importance)[-10:]
        feature_names = self.preprocessor._get_feature_names()
        
        axes[1,0].barh(range(10), feature_importance[top_10_idx])
        axes[1,0].set_yticks(range(10))
        axes[1,0].set_yticklabels([feature_names[i] for i in top_10_idx], fontsize=8)
        axes[1,0].set_xlabel('Trigger Frequency')
        axes[1,0].set_title('Top 10 Most Important Features')
        
        # 4. Performance summary text
        axes[1,1].axis('off')
        summary_text = f"""
VALIDATION SUMMARY

Best Accuracy: {validation_results['best_accuracy']:.3f}
Best Min Features: {validation_results['best_min_features']}
Threshold Multiplier: {validation_results['threshold_multiplier']}
Baseline Ratio: {validation_results['baseline_ratio']:.1%}

Confusion Matrix:
  Predicted:  REST  BLINK
Actual REST:  {cm[0,0]:3d}   {cm[0,1]:3d}
     BLINK:   {cm[1,0]:3d}   {cm[1,1]:3d}

Classification Performance:
{'✅ EXCELLENT' if validation_results['best_accuracy'] > 0.85 else 
 '✅ GOOD' if validation_results['best_accuracy'] > 0.75 else
 '⚠️ MODERATE' if validation_results['best_accuracy'] > 0.65 else
 '❌ POOR'}
        """
        
        axes[1,1].text(0.1, 0.9, summary_text, transform=axes[1,1].transAxes, 
                      fontsize=10, va='top', ha='left', fontfamily='monospace')
        
        plt.tight_layout()
        
        if save_plot:
            save_name = f"{self.csv_file.replace('.csv', '')}_classification_validation.png"
            plt.savefig(save_name, dpi=300, bbox_inches='tight')
            print(f"💾 Plot saved to {save_name}")
        
        plt.show()


def test_all_csv_files():
    """Test classification on all available CSV files"""
    csv_files = glob.glob("*.csv")
    
    if not csv_files:
        print("No CSV files found!")
        print("Please run the blink experiment first to generate data.")
        return
    
    print("CLASSIFICATION VALIDATION - ALL FILES")
    print("=" * 60)
    print(f"Found {len(csv_files)} CSV files to test")
    
    all_results = {}
    
    for i, csv_file in enumerate(csv_files):
        print(f"\n[{i+1}/{len(csv_files)}] Testing: {csv_file}")
        print("-" * 40)
        
        try:
            validator = ClassificationValidator(csv_file)
            results = validator.validate_classification()
            all_results[csv_file] = results
            
            # Show quick summary
            accuracy = results['best_accuracy']
            print(f"✅ Result: {accuracy:.3f} accuracy")
            
        except Exception as e:
            print(f"❌ Error processing {csv_file}: {e}")
            all_results[csv_file] = {'error': str(e)}
    
    # Overall summary
    successful_tests = [r for r in all_results.values() if 'error' not in r]
    if successful_tests:
        avg_accuracy = np.mean([r['best_accuracy'] for r in successful_tests])
        print(f"\n{'='*60}")
        print(f"OVERALL SUMMARY")
        print(f"{'='*60}")
        print(f"Successfully tested: {len(successful_tests)}/{len(csv_files)} files")
        print(f"Average accuracy: {avg_accuracy:.3f}")
        
        if avg_accuracy > 0.8:
            print("🎉 EXCELLENT preprocessing effectiveness!")
        elif avg_accuracy > 0.7:
            print("✅ GOOD preprocessing effectiveness")
        else:
            print("⚠️ Preprocessing may need improvement")
    
    return all_results


def quick_test_latest():
    """Quick test on the most recent CSV file"""
    csv_files = sorted(glob.glob("*.csv"))
    if not csv_files:
        print("No CSV files found!")
        return None
    
    latest_file = csv_files[-1]
    print(f"QUICK CLASSIFICATION TEST")
    print(f"File: {latest_file}")
    print("=" * 60)
    
    validator = ClassificationValidator(latest_file)
    results = validator.validate_classification()
    validator.plot_results(results)
    
    return results


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'all':
            test_all_csv_files()
        elif sys.argv[1] == 'quick':
            quick_test_latest()
        elif sys.argv[1].endswith('.csv'):
            # Test specific file
            csv_file = sys.argv[1]
            validator = ClassificationValidator(csv_file)
            results = validator.validate_classification()
            validator.plot_results(results, save_plot=True)
        else:
            print("Usage: python test_classification.py [all|quick|filename.csv]")
    else:
        # Default: quick test
        quick_test_latest()