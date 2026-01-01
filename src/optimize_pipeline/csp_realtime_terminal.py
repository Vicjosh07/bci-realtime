"""
csp_realtime_terminal.py - Complete diagnostic streaming for optimization pipeline with CSP
"""

import pickle
from src.simulator import EEGSimulator
from src.optimize_pipeline.classifier import EventAlignedBCI

# ============================================
# CONFIGURATION
# ============================================

EDF_FILE = 'data/S034R04.edf'  # Adjust path
MODEL_PKL = 'models/model_csp_bundle.pkl'  # Adjust path
CHUNK_DURATION = 0.2 # seconds
MOTOR_CHANNELS = [1, 3, 5, 8, 10, 12, 15, 17, 19]  # C3, Cz, C4 indices (adjust for your data!)

# ============================================
# LOAD MODEL
# ============================================

print("Loading trained model...")
import numpy as np


with open(MODEL_PKL, "rb") as f:
            saved = pickle.load(f)

model = saved["model"]
scaler = saved["scaler"]

# Extract CSP parameters
csp_data = saved["csp_data"]
csp_filters = csp_data["filters_"]   # (n_components_full, n_channels)
csp_mean = csp_data["mean_"]         # (n_components,)
csp_std = csp_data["std_"]           # (n_components,)
csp_log = csp_data["log"]            # True/False
n_components = csp_data.get("n_components", len(csp_mean))  # Number of CSP components

# ============================================
# CREATE SIMULATOR
# ============================================

print("Creating EEG simulator...")
sim = EEGSimulator(EDF_FILE, chunk_duration=CHUNK_DURATION)

# Get events for BCI
events, event_dict = sim.get_event()

if len(events) == 0:
    print("⚠ ERROR: No events found in EDF file!")
    print("This file may not have motor imagery trials.")
    exit(1)

# ============================================
# CREATE BCI
# ============================================

print("\nCreating Event-Aligned BCI...")
bci = EventAlignedBCI(
        model=model,
        scaler=scaler,
        csp_filters=csp_filters,
        csp_mean=csp_mean,
        csp_std=csp_std,
        csp_log=csp_log,
        n_components=n_components,
        events=events,
        event_dict=event_dict,
        sf=int(sim.sf),
        motor_channels=MOTOR_CHANNELS
    )

# ============================================
# STREAMING CALLBACK
# ============================================

def on_chunk(chunk):
    """
    Called for each chunk of data.
    Displays real-time diagnostics!
    """
    result = bci.process_chunk(chunk)
    
    if result is None:
        return  # Buffer not ready yet
    
    if result['status'] == 'skipped':
        # Not in imagery period - show gray dot
        print(".", end="", flush=True)
        return
    
    # We have a classification!
    pred = result['pred_label']
    true = result['true_label_name']
    conf = result['confidence']
    correct = result['correct']
    time = result['time']
    
    # Visual feedback
    symbol = "✓" if correct else "✗"
    color_code = "\033[92m" if correct else "\033[91m"  # Green if correct, red if wrong
    reset_code = "\033[0m"
    
    # Print formatted output
    print(f"\n{color_code}[{time:6.1f}s] {symbol} "
          f"Pred: {pred:12s} | "
          f"True: {true:12s} | "
          f"Conf: {conf:.2f}{reset_code}")

# ============================================
# START STREAMING
# ============================================

print("\n" + "="*60)
print("STARTING REAL-TIME CLASSIFICATION")
print("="*60)
print("Legend:")
print("  . = Skipped (rest period)")
print("  ✓ = Correct prediction")
print("  ✗ = Incorrect prediction")
print("="*60 + "\n")

try:
    sim.stream(on_chunk, real_time=False)  # Set to True for real-time speed
except KeyboardInterrupt:
    print("\n\n⚠ Streaming interrupted by user")

# ============================================
# FINAL STATISTICS
# ============================================

bci.print_stats()

# ============================================
# OPTIONAL: Save results log
# ============================================

# If you want to save results for later analysis:
import json
with open('results/results_log_csp.json', 'w') as f:
    json.dump(bci.stats, f, indent=2)
print("\n✓ Streaming finished.")