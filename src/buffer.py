from .simulator import EEGSimulator
import numpy as np
import mne
from mne.io import read_raw_edf
from collections import deque

class RealTimeBuffer:
    """
    Maintains a sliding window of recent EEG data.
    """
    
    def __init__(self, window_duration=4.0, sf=160):
        """
        Args:
            window_duration: How much data to keep (seconds)
            sf: Sampling frequency
        """
        self.window_size = int(window_duration * sf)
        self.sf = sf
        self.buffer = None  # Will initialize when first data arrives
        
    def update(self, chunk):
        """
        Add new chunk and remove oldest data.
        
        Args:
            chunk: (n_channels, chunk_size) array
        """
        if self.buffer is None:
            # Initialize buffer with correct number of channels
            n_channels = chunk.shape[0]
            self.buffer = np.zeros((n_channels, self.window_size))
        
        chunk_size = chunk.shape[1]
        
        # Shift buffer left (remove old data)
        self.buffer[:, :-chunk_size] = self.buffer[:, chunk_size:]
        
        # Add new data to right
        self.buffer[:, -chunk_size:] = chunk
        
    def get_window(self):
        """Get current window of data."""
        return self.buffer.copy()
    
    def is_ready(self):
        """Check if buffer is full enough to process."""
        return self.buffer is not None


# Example usage
if __name__ == "__main__":
    buffer = RealTimeBuffer(window_duration=4.0, sf=160)

    def process_chunk(chunk):
        buffer.update(chunk)
        
        if buffer.is_ready():
            window = buffer.get_window()
            print(f"Buffer ready! Window shape: {window.shape}")
            # Now you can extract features and classify this window!

    sim = EEGSimulator('data/S029R04.edf', motor_channels_names=['FC3', 'FCz', 'FC4', 'C3', 'Cz', 'C4', 'CP3', 'CPz', 'CP4'])
    sim.stream(process_chunk, real_time=False)  # Fast for testing