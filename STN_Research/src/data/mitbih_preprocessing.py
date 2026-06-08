import os
import wfdb
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class MITBIHLoader:
    """
    Downloads and preprocesses the MIT-BIH Arrhythmia Database.
    Extracts R-peak centered heartbeats (default 90 before, 90 after).
    Prioritizes Lead II, falls back to MLII or the first available lead.
    """
    def __init__(self, data_dir="datasets/mitbih", window_before=90, window_after=90, random_state=42):
        self.data_dir = data_dir
        self.window_before = window_before
        self.window_after = window_after
        self.random_state = random_state
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Standard MIT-BIH Arrhythmia Database records
        self.records = [
            '100', '101', '102', '103', '104', '105', '106', '107', '108', '109',
            '111', '112', '113', '114', '115', '116', '117', '118', '119', '121',
            '122', '123', '124', '200', '201', '202', '203', '205', '207', '208',
            '209', '210', '212', '213', '214', '215', '217', '219', '220', '221',
            '222', '223', '228', '230', '231', '232', '233', '234'
        ]
        
        # AAMI standard heartbeat classes mapped to integer labels
        # N: Normal, S: Supraventricular, V: Ventricular, F: Fusion, Q: Unknown
        self.annotation_map = {
            'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
            'A': 1, 'a': 1, 'J': 1, 'S': 1,
            'V': 2, 'E': 2,
            'F': 3,
            '/': 4, 'f': 4, 'Q': 4
        }

    def _get_target_lead_index(self, sig_names):
        """
        Determines the best lead to use.
        Rule: Lead II -> MLII -> First available.
        """
        upper_names = [name.upper() for name in sig_names]
        if 'II' in upper_names:
            return upper_names.index('II')
        elif 'MLII' in upper_names:
            return upper_names.index('MLII')
        else:
            return 0 # Fallback

    def _extract_beats(self, record_name):
        """
        Downloads a record if not present, and extracts heartbeats.
        """
        record_path = os.path.join(self.data_dir, record_name)
        
        # Download if not exists locally
        if not os.path.exists(record_path + '.dat'):
            print(f"Downloading MIT-BIH record {record_name}...")
            wfdb.dl_database('mitdb', self.data_dir, records=[record_name])
            
        record = wfdb.rdrecord(record_path)
        annotation = wfdb.rdann(record_path, 'atr')
        
        lead_idx = self._get_target_lead_index(record.sig_name)
        signal = record.p_signal[:, lead_idx]
        
        beats = []
        labels = []
        
        for r_peak, sym in zip(annotation.sample, annotation.symbol):
            if sym in self.annotation_map:
                start = r_peak - self.window_before
                end = r_peak + self.window_after
                
                # Check boundaries
                if start >= 0 and end < len(signal):
                    beat_signal = signal[start:end]
                    beats.append(beat_signal)
                    labels.append(self.annotation_map[sym])
                    
        return beats, labels

    def load_dataset(self, test_size=0.2, val_size=0.1, max_records=None):
        """
        Extracts beats from all records and returns standard splits.
        """
        all_beats = []
        all_labels = []
        
        records_to_process = self.records[:max_records] if max_records else self.records
        
        for record_name in records_to_process:
            beats, labels = self._extract_beats(record_name)
            all_beats.extend(beats)
            all_labels.extend(labels)
            
        X = np.array(all_beats)
        y = np.array(all_labels)
        
        if len(X) == 0:
            raise ValueError("No valid heartbeats extracted.")
            
        # Split: Train+Val / Test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Split: Train / Val
        if val_size > 0:
            val_ratio = val_size / (1.0 - test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio, random_state=self.random_state, stratify=y_temp
            )
        else:
            X_train, y_train = X_temp, y_temp
            X_val, y_val = np.empty((0, *X_temp.shape[1:])), np.empty((0,), dtype=y_temp.dtype)
        
        # Z-normalization (fit on train, apply to all)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val) if X_val.shape[0] > 0 else X_val.copy()
        X_test_scaled = scaler.transform(X_test) if X_test.shape[0] > 0 else X_test.copy()
        
        print(f"MIT-BIH Dataset Loaded:")
        print(f"  Train: {X_train_scaled.shape}, Classes: {len(np.unique(y))}")
        print(f"  Val:   {X_val_scaled.shape}")
        print(f"  Test:  {X_test_scaled.shape}")
        
        return {
            "train": (X_train_scaled, y_train),
            "val": (X_val_scaled, y_val),
            "test": (X_test_scaled, y_test),
            "num_classes": len(np.unique(y))
        }
