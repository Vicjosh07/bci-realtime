"""
real_time_simulator.py
Simulates streaming EEG data from saved files
"""

import numpy as np
import mne
# from mne.io import read_raw_edf
import time
from collections import deque
import threading

class EEGSimulator:
    """
    Simulates real-time EEG streaming from a saved file.
    Pretends to be live hardware by releasing data chunk-by-chunk.
    """
    
    def __init__(self, edf_file, chunk_duration=0.1):
        """
        Args:
            edf_file: Path to PhysioNet .edf file
            chunk_duration: How much data to release per update (seconds)
        """
        # Load full file

        self.raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)
        # Apply SAME preprocessing as training
        self.raw.filter(l_freq=8, h_freq=30, fir_design='firwin', verbose=False)
        self.raw.notch_filter(freqs=60, verbose=False)
        self.raw.set_eeg_reference('average', projection=True, verbose=False)
        self.raw.apply_proj(verbose=False)
        
        self.sf = self.raw.info['sfreq']
        self.chunk_size = int(chunk_duration * self.sf)
        
        # Get data as numpy array
        self.data = self.raw.get_data()  # shape: (n_channels, n_samples)
        self.n_channels, self.n_samples = self.data.shape
        self.current_idx = 0
        
        self.is_streaming = False
        self.stream_thread = None

        # CRITICAL: Extract events/annotations
        self.events, self.event_dict = mne.events_from_annotations(self.raw, verbose=False)
        # events shape: (n_events, 3) → [sample_idx, 0, event_code]
        # event_dict: {'T0': 1, 'T1': 2, 'T2': 3, ...}
        
        print(f"Found {len(self.events)} events:")
        for event_name, event_code in self.event_dict.items():
            count = np.sum(self.events[:, 2] == event_code)
            print(f"  {event_name} (code {event_code}): {count} occurrences")
        
        print(f"Simulator initialized:")
        print(f"  Channels: {self.n_channels}")
        print(f"  Samples: {self.n_samples}")
        print(f"  Duration: {self.n_samples/self.sf:.1f}s")
        print(f"  Chunk size: {self.chunk_size} samples ({chunk_duration}s)")
    
    def get_event(self):
        """Returns the event dictionary."""
        return self.events, self.event_dict

    def get_current_ground_truth(self):
        """
        Returns the TRUE label at current streaming position.
        Based on event markers, not predictions.
        """
        # Find most recent event before current_idx
        past_events = self.events[self.events[:, 0] <= self.current_idx]
        
        if len(past_events) == 0:
            return None, "Pre-task"
        
        latest_event = past_events[-1]
        event_sample = latest_event[0]
        event_code = latest_event[2]
        
        # Time since event
        time_since_event = (self.current_idx - event_sample) / self.sf
        
        # Decode event
        event_name = [k for k, v in self.event_dict.items() if v == event_code][0]
        
        # PhysioNet structure:
        # T0 = rest
        # T1 = onset of imagery (label T1=left fist, T2=right fist typically)
        # Imagery lasts ~4 seconds after T1/T2
        
        if event_name == 'T0':
            return 'Rest', time_since_event
        elif event_name == 'T1':  # Left fist imagery
            if time_since_event < 4.0:
                return 'Left Hand', time_since_event
            else:
                return 'Rest (post-imagery)', time_since_event
        elif event_name == 'T2':  # Right fist imagery
            if time_since_event < 4.0:
                return 'Right Hand', time_since_event
            else:
                return 'Rest (post-imagery)', time_since_event
        
        return 'Unknown', time_since_event

    def get_chunk(self):
        """
        Get next chunk of data (simulates hardware sending data).
        Returns: (n_channels, chunk_size) array or None if finished
        """
        if self.current_idx >= self.n_samples:
            return None
        
        end_idx = min(self.current_idx + self.chunk_size, self.n_samples)
        chunk = self.data[:, self.current_idx:end_idx]
        self.current_idx = end_idx
        
        return chunk
    
    def stream(self, callback, real_time=True):
        """
        Start streaming data to a callback function.
        
        Args:
            callback: Function to call with each chunk
            real_time: If True, wait between chunks to simulate real-time
        """
        self.is_streaming = True
        self.current_idx = 0
        
        while self.is_streaming and self.current_idx < self.n_samples:
            chunk = self.get_chunk()
            if chunk is not None:
                callback(chunk)
                
                if real_time:
                    time.sleep(self.chunk_size / self.sf)  # Wait realistic time
        
        self.is_streaming = False
        print("Streaming finished.")
    
    def start_stream_thread(self, callback):
        """Start streaming in background thread."""
        self.stream_thread = threading.Thread(target=self.stream, args=(callback,))
        self.stream_thread.start()
    
    def stop_stream(self):
        """Stop streaming."""
        self.is_streaming = False
        if self.stream_thread:
            self.stream_thread.join()



# ============================================
# Example Usage
# ============================================
if __name__ == "__main__":
    # Create simulator
    sim = EEGSimulator('data/S029R04.edf', chunk_duration=0.1)
    
    # Define what to do with each chunk
    chunk_count = 0
    def process_chunk(chunk):
        global chunk_count
        chunk_count += 1
        print(f"Received chunk {chunk_count}: shape {chunk.shape}")
        # In real system: filter, extract features, classify!
    
    # Start streaming
    print("\nStarting stream...")
    sim.stream(process_chunk, real_time=True)