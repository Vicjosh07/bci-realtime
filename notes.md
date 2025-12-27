### Tips to Note
**to load my saved model and Scaler**

```python
import pickle

with open("svc_bundle.pkl", "rb") as f:
    saved = pickle.load(f)
svc_model = saved["model"]
standard_scaler = saved["scaler"]
```

##Commit 1
**Streaming Dashboard**
- `/PYTHONPATH=. streamlit run src/analysis/streaming_dashboard/bci_realtime_dashboard_streamlit.py`

**streaming Terminal**
- `PYTHONPATH=. python3 src/analysis/streaming_terminal/run_realtime_bci.py`

##Commit 2
**Optimization with CSP Pipeline streaming Dashboard**
- `PYTHONPATH=. streamlit run src/optimize_pipeline/bci_realtime_csp.py`

**Optimization with CSP Pipeline TERMINAL Output**
- `PYTHONPATH=. python3 src/optimize_pipeline/csp_realtime_terminal.py`


