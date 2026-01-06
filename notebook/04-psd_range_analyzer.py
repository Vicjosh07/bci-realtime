"""
PSD Range Analysis: Understanding Power Differences Between Conditions
Why does left hand show different power range than right hand?
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
import seaborn as sns

def analyze_baseline_vs_task_power(epochs, condition_names):
    """
    Compare absolute power levels across conditions
    This helps understand if differences are baseline or task-related
    """
    print("=" * 60)
    print("ANALYSIS 1: Baseline Power Comparison")
    print("=" * 60)
    
    # Get motor channels
    ch_names = epochs.ch_names
    motor_channels = ['C3..', 'Cz..', 'C4..']
    motor_indices = [ch_names.index(ch) for ch in motor_channels]
    
    results = {}
    
    for condition in condition_names:
        condition_epochs = epochs[condition]
        
        # Extract data
        data = condition_epochs.get_data()  # (n_trials, n_channels, n_times)
        
        # Calculate PSD for each trial
        powers = []
        for trial in data:
            trial_powers = []
            for ch_idx in motor_indices:
                freqs, psd = welch(trial[ch_idx, :], 
                                  fs=epochs.info['sfreq'], 
                                  nperseg=epochs.info['sfreq']*2)
                
                # Get mu band (8-13 Hz)
                mu_idx = (freqs >= 8) & (freqs <= 13)
                mu_power = np.mean(psd[mu_idx])
                trial_powers.append(mu_power)
            
            powers.append(np.mean(trial_powers))  # Average across motor channels
        
        results[condition] = powers
    
    # Visualize
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Box plot
    positions = range(len(condition_names))
    bp = ax1.boxplot([results[cond] for cond in condition_names],
                     labels=condition_names,
                     patch_artist=True)
    
    # Color boxes
    colors = ['lightblue', 'lightcoral', 'lightgreen']
    for patch, color in zip(bp['boxes'], colors[:len(condition_names)]):
        patch.set_facecolor(color)
    
    ax1.set_ylabel('Mu Power (μV²/Hz)')
    ax1.set_title('Power Distribution by Condition')
    ax1.grid(True, alpha=0.3)
    
    # Print statistics
    print("\nPower Statistics:")
    for condition in condition_names:
        powers = results[condition]
        print(f"\n{condition}:")
        print(f"  Min:    {np.min(powers):.1f}")
        print(f"  Max:    {np.max(powers):.1f}")
        print(f"  Mean:   {np.mean(powers):.1f}")
        print(f"  Std:    {np.std(powers):.1f}")
        print(f"  Median: {np.median(powers):.1f}")
    
    # Violin plot (shows distribution shape)
    parts = ax2.violinplot([results[cond] for cond in condition_names],
                           positions=positions,
                           showmeans=True,
                           showmedians=True)
    
    ax2.set_xticks(positions)
    ax2.set_xticklabels(condition_names)
    ax2.set_ylabel('Mu Power (μV²/Hz)')
    ax2.set_title('Power Distribution Shape')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('power_distribution_comparison.png', dpi=150)
    print("\n✓ Saved 'power_distribution_comparison.png'")
    
    # Statistical test
    from scipy.stats import mannwhitneyu
    
    if len(condition_names) == 2:
        stat, p_value = mannwhitneyu(results[condition_names[0]], 
                                     results[condition_names[1]])
        print(f"\nMann-Whitney U test (are distributions different?):")
        print(f"  Statistic: {stat:.2f}")
        print(f"  P-value: {p_value:.4f}")
        if p_value < 0.05:
            print("  → Distributions are SIGNIFICANTLY different")
            print("    (This is EXPECTED for motor imagery - shows task effect)")
        else:
            print("  → Distributions are similar")
            print("    (Might indicate weak task engagement)")
    
    return results


def analyze_channel_specific_power(epochs, condition_names):
    """
    Check if power differences are channel-specific
    """
    print("\n" + "=" * 60)
    print("ANALYSIS 2: Per-Channel Power Analysis")
    print("=" * 60)
    
    ch_names = epochs.ch_names
    motor_channels = ['C3..', 'C4..']  # Compare left vs right motor
    motor_indices = [ch_names.index(ch) for ch in motor_channels]
    
    fig, axes = plt.subplots(len(condition_names), 2, figsize=(12, 4*len(condition_names)))
    
    if len(condition_names) == 1:
        axes = axes.reshape(1, -1)
    
    for cond_idx, condition in enumerate(condition_names):
        condition_epochs = epochs[condition]
        data = condition_epochs.get_data()
        
        for ch_idx, (ch_name, ch_pos) in enumerate(zip(motor_channels, motor_indices)):
            powers = []
            
            for trial in data:
                freqs, psd = welch(trial[ch_pos, :], 
                                  fs=epochs.info['sfreq'],
                                  nperseg=epochs.info['sfreq']*2)
                
                mu_idx = (freqs >= 8) & (freqs <= 13)
                mu_power = np.mean(psd[mu_idx])
                powers.append(mu_power)
            
            ax = axes[cond_idx, ch_idx]
            ax.hist(powers, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax.axvline(np.mean(powers), color='red', linestyle='--', 
                      linewidth=2, label=f'Mean: {np.mean(powers):.1f}')
            ax.set_xlabel('Mu Power (μV²/Hz)')
            ax.set_ylabel('Count')
            ax.set_title(f'{condition} - {ch_name}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            print(f"\n{condition} - {ch_name}:")
            print(f"  Range: {np.min(powers):.1f} to {np.max(powers):.1f}")
            print(f"  Mean: {np.mean(powers):.1f} ± {np.std(powers):.1f}")
    
    plt.tight_layout()
    plt.savefig('per_channel_power_histograms.png', dpi=150)
    print("\n✓ Saved 'per_channel_power_histograms.png'")


def analyze_erd_ers_patterns(epochs, condition_names, baseline_epochs=None):
    """
    Calculate ERD/ERS relative to baseline
    This is the GOLD STANDARD way to analyze motor imagery
    
    ERD = Event-Related Desynchronization (power DECREASE)
    ERS = Event-Related Synchronization (power INCREASE)
    """
    print("\n" + "=" * 60)
    print("ANALYSIS 3: ERD/ERS Calculation (Relative to Baseline)")
    print("=" * 60)
    
    ch_names = epochs.ch_names
    motor_channels = ['C3..', 'C4..']
    motor_indices = [ch_names.index(ch) for ch in motor_channels]
    
    # If no baseline provided, use pre-stimulus period
    if baseline_epochs is None:
        print("  Using pre-stimulus period as baseline (first 0.5s of each trial)")
        use_internal_baseline = True
    else:
        print("  Using provided rest epochs as baseline")
        use_internal_baseline = False
    
    results = {}
    
    for condition in condition_names:
        condition_epochs = epochs[condition]
        data = condition_epochs.get_data()
        
        condition_erd = {ch: [] for ch in motor_channels}
        
        for trial in data:
            for ch_name, ch_idx in zip(motor_channels, motor_indices):
                if use_internal_baseline:
                    # Split trial into baseline and task
                    # Assuming trial starts at 0.5s before task
                    baseline_samples = int(0.5 * epochs.info['sfreq'])
                    baseline_data = trial[ch_idx, :baseline_samples]
                    task_data = trial[ch_idx, baseline_samples:]
                else:
                    # Use separate baseline epochs
                    baseline_data = baseline_epochs.get_data()[0, ch_idx, :]
                    task_data = trial[ch_idx, :]
                
                # Compute PSD for baseline
                freqs, baseline_psd = welch(baseline_data, 
                                           fs=epochs.info['sfreq'],
                                           nperseg=min(len(baseline_data), epochs.info['sfreq']*2))
                
                # Compute PSD for task
                _, task_psd = welch(task_data,
                                   fs=epochs.info['sfreq'],
                                   nperseg=min(len(task_data), epochs.info['sfreq']*2))
                
                # Get mu band
                mu_idx = (freqs >= 8) & (freqs <= 13)
                baseline_mu = np.mean(baseline_psd[mu_idx])
                task_mu = np.mean(task_psd[mu_idx])
                
                # Calculate ERD/ERS (%)
                # Negative = ERD (desynchronization)
                # Positive = ERS (synchronization)
                erd_pct = ((task_mu - baseline_mu) / baseline_mu) * 100
                condition_erd[ch_name].append(erd_pct)
        
        results[condition] = condition_erd
    
    # Visualize
    fig, axes = plt.subplots(1, len(motor_channels), figsize=(12, 5))
    
    if len(motor_channels) == 1:
        axes = [axes]
    
    for ch_idx, ch_name in enumerate(motor_channels):
        ax = axes[ch_idx]
        
        # Plot ERD for each condition
        positions = range(len(condition_names))
        data_to_plot = [results[cond][ch_name] for cond in condition_names]
        
        bp = ax.boxplot(data_to_plot, labels=condition_names, patch_artist=True)
        
        colors = ['lightblue', 'lightcoral', 'lightgreen']
        for patch, color in zip(bp['boxes'], colors[:len(condition_names)]):
            patch.set_facecolor(color)
        
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_ylabel('ERD/ERS (%)')
        ax.set_title(f'{ch_name} (Negative = ERD)')
        ax.grid(True, alpha=0.3)
        
        # Add shaded regions
        ax.axhspan(-100, 0, alpha=0.1, color='blue', label='ERD (desync)')
        ax.axhspan(0, 100, alpha=0.1, color='red', label='ERS (sync)')
        ax.legend(loc='upper right', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('erd_ers_analysis.png', dpi=150)
    print("\n✓ Saved 'erd_ers_analysis.png'")
    
    # Print results
    print("\nERD/ERS Results (negative = desynchronization):")
    for condition in condition_names:
        print(f"\n{condition}:")
        for ch_name in motor_channels:
            erd_values = results[condition][ch_name]
            mean_erd = np.mean(erd_values)
            print(f"  {ch_name}: {mean_erd:.1f}% (±{np.std(erd_values):.1f}%)")
            
            if mean_erd < -10:
                print(f"    → Strong ERD (good motor imagery!)")
            elif mean_erd < -5:
                print(f"    → Moderate ERD")
            elif mean_erd > 10:
                print(f"    → ERS (unexpected - check data)")
            else:
                print(f"    → Weak modulation")
    
    print("\n💡 INTERPRETATION:")
    print("  For MOTOR IMAGERY:")
    print("    • Left hand → expect ERD in C4 (right hemisphere)")
    print("    • Right hand → expect ERD in C3 (left hemisphere)")
    print("  Typical ERD values: -15% to -40%")
    print("  If you see ERS or weak ERD, might indicate:")
    print("    - Poor task engagement")
    print("    - Wrong time window")
    print("    - Need better artifact removal")
    
    return results


# USAGE EXAMPLE
if __name__ == "__main__":
    print("""
HOW TO USE THESE ANALYSIS TOOLS:

# After loading your motor imagery epochs:
epochs = mne.Epochs(...)  # Your left/right hand epochs

# Run all three analyses:
analyze_baseline_vs_task_power(epochs, ['left_hand', 'right_hand'])
analyze_channel_specific_power(epochs, ['left_hand', 'right_hand'])
analyze_erd_ers_patterns(epochs, ['left_hand', 'right_hand'])

This will show you:
1. WHY power ranges differ (baseline vs task effects)
2. WHERE differences occur (which channels)
3. HOW MUCH change happens (ERD percentage - the proper metric!)

The ERD/ERS analysis is most important - it normalizes for baseline
differences and shows TRUE task-related modulation.
    """)
