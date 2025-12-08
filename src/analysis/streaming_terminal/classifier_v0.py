"""
classifier_v2.py - Event-Aligned Real-Time BCI
"""

import numpy as np
from scipy.signal import welch, butter, filtfilt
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


class EventAlignedBCI:
    """
    Real-time BCI that ONLY classifies during known imagery periods.
    Provides ground truth for every prediction!
    """
    
    def __init__(self, model, scaler, events, event_dict, sf=160, 
                 motor_channels=None):
        """
        Args:
            model: Trained sklearn classifier
            scaler: Fitted StandardScaler
            events: numpy array from mne.events_from_annotations (n_events, 3)
            event_dict: dict mapping event names to codes
            sf: Sampling frequency
            motor_channels: list of channel indices for motor cortex (e.g., [10, 11, 12])
        """
        self.model = model
        self.scaler = scaler
        self.sf = sf
        self.events = events
        self.event_dict = event_dict
        
        # Default motor channels if not provided (C3, Cz, C4 for 64-channel system)
        self.motor_channels = motor_channels if motor_channels is not None else [10, 11, 12]
        
        # Build list of imagery trials
        self._build_imagery_trials()
        
        # Buffer for 4 seconds of data
        self.buffer = RealTimeBuffer(window_duration=3.5, sf=sf)
        self.current_sample = 0
        
        # Filter coefficients (compute once, reuse)
        self.b_bp, self.a_bp = butter(4, [8, 30], btype='band', fs=sf)
        self.b_notch, self.a_notch = butter(4, [59, 61], btype='bandstop', fs=sf)
        
        # Statistics tracking
        self.stats = {
            'total_predictions': 0,
            'correct_predictions': 0,
            'skipped_chunks': 0,
            'imagery_chunks': 0
        }
    
    def _build_imagery_trials(self):
        """
        Parse events to find imagery periods.
        Creates list of trials with start/end times and true labels.
        """
        self.imagery_trials = []
        
        # Reverse lookup: code -> name
        code_to_name = {v: k for k, v in self.event_dict.items()}
        
        for event in self.events:
            event_sample, _, event_code = event
            event_name = code_to_name.get(event_code, 'Unknown')
            
            # Only process T1 (left) and T2 (right) imagery events
            if event_name in ['T1', 'T2']:
                # Define imagery window: 0.5s to 4.5s after event onset
                # (skip first 0.5s for movement preparation)
                start_sample = event_sample + int(0.5 * self.sf)
                end_sample = event_sample + int(4.0 * self.sf)
                
                # Map event to label
                # T1 = Left hand (label 0), T2 = Right hand (label 1)
                true_label = 0 if event_name == 'T1' else 1
                label_name = 'Left Hand' if event_name == 'T1' else 'Right Hand'
                
                self.imagery_trials.append({
                    'start': start_sample,
                    'end': end_sample,
                    'label': true_label,
                    'label_name': label_name,
                    'event_name': event_name
                })
        
        print(f"\n✓ Built {len(self.imagery_trials)} imagery trials:")
        left_count = sum(1 for t in self.imagery_trials if t['label'] == 0)
        right_count = sum(1 for t in self.imagery_trials if t['label'] == 1)
        print(f"  Left hand trials: {left_count}")
        print(f"  Right hand trials: {right_count}")
    
    def is_in_imagery_period(self, sample_idx):
        """
        Check if current position is inside an imagery trial.
        
        Returns:
            in_imagery: bool
            true_label: int (0=left, 1=right) or None
            label_name: str or None
        """
        for trial in self.imagery_trials:
            if trial['start'] <= sample_idx <= trial['end']:
                return True, trial['label'], trial['label_name']
        
        return False, None, None
    
    def extract_features(self, data):
        """
        Extract features from current window.
        
        Args:
            data: (n_channels, n_samples) array
        Returns:
            features: 1D array of features
        """
        features = []
        
        for ch_idx in self.motor_channels:
            ch_data = data[ch_idx, :]
            
            # Compute PSD
            freqs, psd = welch(ch_data, self.sf, nperseg=int(self.sf*2))
            
            # Mu band power (8-13 Hz)
            mu_idx = (freqs >= 8) & (freqs <= 13)
            mu_power = np.mean(psd[mu_idx])
            
            # Beta band power (13-30 Hz)
            beta_idx = (freqs >= 13) & (freqs <= 30)
            beta_power = np.mean(psd[beta_idx])
            
            features.extend([mu_power, beta_power])
        
        return np.array(features)
    
    def classify(self, features):
        """
        Classify features and return prediction.
        
        Args:
            features: 1D array
        Returns:
            prediction: int (0=left, 1=right)
            confidence: float (0-1)
        """
        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        
        # Get confidence (if model supports predict_proba)
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(features_scaled)[0]
            confidence = np.max(proba)
        else:
            confidence = 1.0  # Default
        
        return prediction, confidence
    
    def process_chunk(self, chunk):
        """
        Main processing function - called for each new chunk.
        ONLY classifies during imagery periods!
        
        Args:
            chunk: (n_channels, chunk_size) array
        Returns:
            result: dict with prediction info, or None if skipped
        """
        # Update buffer
        self.buffer.update(chunk)
        self.current_sample += chunk.shape[1]
        
        if not self.buffer.is_ready():
            return None
        
        # Check if we're in an imagery period
        in_imagery, true_label, label_name = self.is_in_imagery_period(self.current_sample)
        
        if not in_imagery:
            self.stats['skipped_chunks'] += 1
            return {
                'status': 'skipped',
                'reason': 'Not in imagery period'
            }
        
        # We're in imagery period - classify!
        self.stats['imagery_chunks'] += 1
        
        # Get current window
        window = self.buffer.get_window()
        
        # Extract features
        features = self.extract_features(window)
        
        # Classify
        prediction, confidence = self.classify(features)
        
        # Convert prediction to label name
        pred_label_name = 'Left Hand' if prediction == 0 else 'Right Hand'
        
        # Check correctness
        correct = (prediction == true_label)
        
        # Update statistics
        self.stats['total_predictions'] += 1
        if correct:
            self.stats['correct_predictions'] += 1
        
        # Return result
        result = {
            'status': 'classified',
            'prediction': prediction,
            'pred_label': pred_label_name,
            'true_label': true_label,
            'true_label_name': label_name,
            'confidence': confidence,
            'correct': correct,
            'time': self.current_sample / self.sf
        }
        
        return result
    
    def get_accuracy(self):
        """Calculate current accuracy."""
        if self.stats['total_predictions'] == 0:
            return 0.0
        return self.stats['correct_predictions'] / self.stats['total_predictions']
    
    def print_stats(self):
        """Print final statistics."""
        accuracy = self.get_accuracy()
        print(f"\n{'='*60}")
        print(f"FINAL STATISTICS")
        print(f"{'='*60}")
        print(f"Total chunks processed: {self.stats['imagery_chunks'] + self.stats['skipped_chunks']}")
        print(f"  Imagery chunks (classified): {self.stats['imagery_chunks']}")
        print(f"  Skipped chunks (rest periods): {self.stats['skipped_chunks']}")
        print(f"\nPredictions made: {self.stats['total_predictions']}")
        print(f"Correct predictions: {self.stats['correct_predictions']}")
        print(f"Accuracy: {accuracy:.1%}")
        print(f"{'='*60}\n")