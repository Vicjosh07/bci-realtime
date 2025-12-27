"""
classifier.py - Event-Aligned Real-Time BCI
"""

import numpy as np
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
    
    def __init__(self, model, scaler, 
                 csp_filters, csp_mean, csp_std, csp_log,
                 events, event_dict, sf=160, 
                 motor_channels=None, n_components=None):
        """
        Args:
            model: Trained sklearn classifier
            scaler: Fitted StandardScaler
            csp_filters: CSP filters (n_components_full, n_channels)
            csp_mean: Mean for CSP feature normalization (n_components,)
            csp_std: Stddev for CSP feature normalization (n_components,)
            csp_log: Whether to log-transform CSP features (bool)
            events: numpy array from mne.events_from_annotations (n_events, 3)
            event_dict: dict mapping event names to codes
            sf: Sampling frequency
            motor_channels: list of channel indices for motor cortex (e.g., [10, 11, 12])
            n_components: Number of CSP components to use (defaults to len(csp_mean))
        """
        self.model = model
        self.scaler = scaler
        self.sf = sf
        self.events = events
        self.event_dict = event_dict

        # Determine number of CSP components from mean/std shape if not provided
        self.n_components = n_components if n_components is not None else len(csp_mean)
        
        # CSP filters should be (n_components, n_channels) for direct matrix multiply
        # If shape is (n_channels, n_channels), we need to slice ROWS
        # If shape is already (n_components, n_channels), use as-is

        # if csp_filters.shape[0] == csp_filters.shape[1]:
        #     # Full filter matrix - slice first n_components ROWS
        #     self.csp_filters = csp_filters[:self.n_components, :]
        
        if csp_filters.shape[0] == csp_filters.shape[1]:
            # MNE slices the 'top' and 'bottom' components
            # For n_components=6, this takes rows [0, 1, 2] and rows [-3, -2, -1]
            half = self.n_components // 2
            top_filters = csp_filters[:half, :]
            bottom_filters = csp_filters[-half:, :]
            self.csp_filters = np.vstack([top_filters, bottom_filters])

        elif csp_filters.shape[0] == self.n_components:
            # Already correct shape
            self.csp_filters = csp_filters
        else:
            raise ValueError(f"CSP filters shape {csp_filters.shape} doesn't match expected. "
                           f"Expected ({self.n_components}, n_channels) or (n_channels, n_channels)")
        
        print(f"  CSP filters shape: {self.csp_filters.shape}")  # Should be (6, 9)
        
        self.csp_mean = csp_mean        # (n_components,)
        self.csp_std = csp_std          # (n_components,)
        self.csp_log = csp_log          # True
        
        # Default motor channels if not provided (C3, Cz, C4 for 64-channel system)
        self.motor_channels = motor_channels if motor_channels is not None else [10, 11, 12]
        
        # Build list of imagery trials
        self._build_imagery_trials()
        
        # Buffer for 4 seconds of data
        self.buffer = RealTimeBuffer(window_duration=3.5, sf=sf)
        self.current_sample = 0
        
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
                
                # Map event to label - MUST match training labels!
                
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
        Apply CSP transform to extract features.
        Replicates MNE's CSP.transform() behavior exactly.
        
        Args:
            data: (n_channels, n_samples) array - full 64 channels from buffer
        Returns:
            features: (n_components,) CSP features
        """
        # Step 1: Select motor channels (e.g., 9 channels)
        motor_data = data[self.motor_channels, :]  # (n_motor_channels, n_samples)
        
        # Step 2: Apply CSP spatial filters
        # filters_ shape is (n_components, n_channels)
        # So: (n_components, n_channels) @ (n_channels, n_samples) = (n_components, n_samples)
        filtered_signals = self.csp_filters @ motor_data
        
        # Step 3: Compute average power per CSP component
        # MNE uses: (X**2).mean(axis=2) - i.e., mean squared value, NOT variance!
        avg_power = np.mean(filtered_signals ** 2, axis=1)  # (n_components,)
        
        # Step 4: Log transform (if used during training)
        # MNE just does log(avg_power), no normalization by total
        if self.csp_log:
            features = np.log(avg_power + 1e-10)
        else:
            features = avg_power
        
        # NOTE: Do NOT normalize here with csp_mean/csp_std!
        # The StandardScaler in classify() will handle all normalization.
        
        return features  # (n_components,)
        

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
        # Model outputs: 0 = Left Hand, 1 = Right Hand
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