# Technical Notes — Running the Project

---

## 1. Environment Setup

Before running any scripts, set up and activate the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Running the Real-Time BCI

### Streaming Terminal (lightweight)
```bash
PYTHONPATH=. python3 src/analysis/streaming_terminal/run_realtime_bci.py
```

### Streaming Dashboard (Streamlit)
```bash
PYTHONPATH=. streamlit run src/analysis/streaming_dashboard/bci_realtime_dashboard_streamlit.py
```

### CSP-Optimized Pipeline — Terminal
```bash
PYTHONPATH=. python3 src/optimize_pipeline/csp_realtime_terminal.py
```

### CSP-Optimized Pipeline — Dashboard
```bash
PYTHONPATH=. streamlit run src/optimize_pipeline/bci_realtime_csp.py
```

---

## 3. Exploring Other Subjects

The current model is trained on a specific subject from PhysioNet EEGMMID. If you want to explore a different subject:

1. **Download the subject's EDF files** from [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/)
2. **Add the files to the `data/` folder**
3. **Retrain the model** on the new subject using the notebooks (start with `05-post-real_time-debug.ipynb`)
4. **Update the script paths** — edit the `EDF_FILE` variable in the streaming scripts to point to your new data:
   - `src/optimize_pipeline/csp_realtime_terminal.py`
   - Or the corresponding dashboard scripts

Example path change:
```python
EDF_FILE = 'data/S045R04.edf'  # Change subject number as needed
```

---

## 4. Loading a Saved Model and Scaler

```python
import pickle

with open("models/motor_imagery_model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
scaler = saved["scaler"]
```

---

## 5. Notes on File Naming

PhysioNet EEGMMID uses the format `SXXXRYY.edf`:
- `XXX` = Subject number (e.g., 034)
- `YY` = Run number
  - `R04`, `R08`, `R12` = Left/right hand motor imagery
  - `R03`, `R07`, `R11` = Left/right hand actual movement
  - `R01` = Baseline eyes open
  - `R02` = Baseline eyes closed


