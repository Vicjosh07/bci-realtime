# Phase 1: Neural Signal Foundation

**A Brain–Computer Interface (BCI) Learning Entry Point**

> _This repository documents Phase 1 of a longer-term roadmap toward Human–AI Symbiosis — systems that tightly couple human intent, digital environments, and physical devices. Phase 1 is not about symbiosis itself; it is about mastering the neural input layer required for it._

---

## Vision & Roadmap Context

This project is the first stage in building systems where human cognitive intent directly interfaces with AI-augmented digital and physical environments. The long-term vision includes:

- **Phase 1 (this repo):** Neural signal processing, pattern recognition, real-time BCI architecture
- **Phase 2+:** Spatial computing integration, smart device control, adaptive feedback loops

Phase 1 focuses entirely on **learning to read the brain** — reliably decoding motor imagery and cognitive states from EEG signals, first offline, then in real-time.

---

## Phase 1 Goals & Scope

### What This Phase Covers

1. **EEG signal fundamentals** — filtering, referencing, epoching, spectral analysis
2. **Pattern recognition** — detecting motor imagery (left/right hand), attention states, mental workload
3. **Feature extraction** — Power Spectral Density (PSD), Common Spatial Patterns (CSP)
4. **Lightweight ML classifiers** — SVM with offline-trained feature pipelines
5. **Real-time architecture** — streaming simulation, buffering, sliding windows, live inference

### Constraints

- **No live hardware yet** — all streaming is simulated from recorded EEG files
- **Single-subject focus** — experiments use PhysioNet EEGMMID dataset (Subject 034, others for validation)
- **Proof of concept** — prioritizes learning and iteration over production readiness

### Learning Objectives

- Understand EEG signal characteristics and preprocessing requirements
- Build intuition for neural patterns underlying motor imagery and attention
- Design and debug a real-time inference pipeline
- Document failures and iterations as part of the engineering process

---

## The Learning Journey

This repository represents a **progression from offline exploration to real-time system design**. The work is documented across notebooks and source code, capturing both successes and debugging sessions.

### Milestone 1: Offline Pattern Recognition

Early notebooks explore fundamental EEG analysis:

| Notebook | Focus |
|----------|-------|
| `01-motor-signal-analysis` | Motor imagery detection via PSD analysis of C3/C4 channels |
| `02-attention-classifier` | Alpha wave suppression as attention indicator |
| `03-mental-workload` | Theta/alpha ratio for cognitive load estimation |

**Key insight:** Motor imagery produces Event-Related Desynchronization (ERD) — the mu rhythm (8–13 Hz) decreases over the motor cortex contralateral to the imagined movement.

### Milestone 2: First Real-Time Integration

Initial streaming implementation revealed critical issues:

- Real-time accuracy dropped to ~54%
- Feature space collapsed — classes became non-separable
- Root cause: preprocessing and windowing misalignment between training and inference

**Documented in:** `05-post-realtime-debug.ipynb`

### Milestone 3: CSP Pipeline Optimization

Addressed feature collapse through:

- Common Spatial Patterns (CSP) for spatially-aware feature extraction
- Event-aligned windowing to match training epochs
- Consistent preprocessing between offline training and online inference

**Result:** Functional real-time classification with improved separability.

---

## Repository Structure

```
├── notebook/                    # Learning experiments (chronological)
│   ├── 01-motor-signal-analysis.ipynb   # EEG fundamentals + motor imagery
│   ├── 02-attention-classifier.ipynb    # Alpha-based attention detection
│   ├── 03-mental-workload.ipynb         # Theta/alpha workload analysis
│   ├── 04-psd_range_analyzer.py         # Utility for frequency band analysis
│   └── 05-post-realtime-debug.ipynb     # Debugging first streaming attempt
│
├── src/                         # Real-time pipeline components
│   ├── simulator.py             # EEG streaming simulation from .edf files
│   ├── buffer.py                # Sliding window buffer for real-time data
│   ├── analysis/
│   │   ├── streaming_dashboard/ # Legacy script for Streamlit-based live visualization
│   │   └── streaming_terminal/  # Legacy script for Terminal-based real-time inference
│   └── optimize_pipeline/       # Current CSP-optimized streaming realtime implementation
│
├── data/                        # PhysioNet .edf files (motor imagery runs)
├── models/                      # Saved classifiers and scalers
├── results/                     # Experiment logs (JSON)
├── notes/                       # Technical notes + run instructions
│   ├── notes.md                 # Commands to run streaming scripts
│   └── early-exploration.md     # Phase 1 journal — concepts learned
└── trash/                       # Deprecated experiments (kept for reference)
```

### Key Directories Explained

**`notebook/`** — The learning lab. Each notebook represents a discrete experiment, progressing from basic signal analysis to debugging real-time issues. These are not cleaned tutorials; they contain raw exploration with annotations.

**`src/`** — Production-oriented code for the real-time pipeline. Key abstractions:
- `EEGSimulator`: Streams pre-recorded EEG chunk-by-chunk, simulating live hardware
- `RealTimeBuffer`: Maintains a sliding window of recent samples for inference
- `Classifiers`: Event-aligned classification with ground truth comparison

**`notes/`** — Technical journal and operational notes. The `early-exploration.md` file documents conceptual learnings from each notebook. The `notes.md` file contains commands to run the streaming scripts.

---

## Real-Time BCI Architecture

### High-Level Design

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐     ┌────────────┐
│  EDF File       │────▶│  Simulator   │────▶│  Ring Buffer    │────▶│ Classifier │
│  (recorded EEG) │     │  (chunked)   │     │  (sliding win)  │     │ (CSP+SVM)  │
└─────────────────┘     └──────────────┘     └─────────────────┘     └────────────┘
                              │                      │                      │
                              ▼                      ▼                      ▼
                         Preprocessing         Window Ready?          Prediction
                         (8-30 Hz BP,          (4s buffer)            + Confidence
                          60 Hz notch,                                + Ground Truth
                          avg reference)                               Comparison
```

### Data Flow

1. **Simulator** reads an EDF file and releases data in small chunks (e.g., 0.1–0.2s), mimicking real-time hardware
2. **Preprocessing** applies band-pass filtering (8–30 Hz), notch filtering (60 Hz), and average referencing — identical to offline training
3. **Buffer** accumulates chunks into a sliding window (typically 4s)
4. **Classifier** extracts features (PSD or CSP) and runs inference when the buffer is ready
5. **Output** displays prediction, confidence, and comparison against event-aligned ground truth

### Key Design Decisions

- **Event alignment:** Classifications are only made during labeled imagery periods, enabling ground truth comparison
- **Consistent preprocessing:** The simulator applies the same filters used during model training to avoid distribution shift
- **Chunk-based streaming:** Simulates realistic latency and data arrival patterns

---

## Running the System

### Prerequisites

```bash
pip install -r requirements.txt  # mne, numpy, scipy, scikit-learn, streamlit
```

### Streaming Modes

**Terminal output  v1.0 (lightweight) - Legacy version:**
```bash
PYTHONPATH=. python3 src/analysis/streaming_terminal/run_realtime_bci.py
```

**Dashboard v1.0 (Streamlit visualization) - Legacy version:**
```bash
PYTHONPATH=. streamlit run src/analysis/streaming_dashboard/bci_realtime_dashboard_streamlit.py
```

**CSP-optimized pipeline v1.1: Current streaming Version**
```bash
PYTHONPATH=. python3 src/optimize_pipeline/csp_realtime_terminal.py      # Terminal
PYTHONPATH=. streamlit run src/optimize_pipeline/bci_realtime_csp.py     # Dashboard
```

> See [notes/notes.md](notes/notes.md) for additional run configurations.

---

## What Comes Next

Phase 1 establishes the foundation. Future phases will build on this work:

| Phase | Focus |
|-------|-------|
| **Phase 2** | Spatial computing interfaces, XR integration |
| **Phase 3** | Hardware integration (LSL streaming), multi-subject generalization |
| **Phase 4** | Smart device control, closed-loop adaptive systems |

The goal is not just to classify brain signals, but to use them as a **reliable input modality** for human–AI collaborative systems.

---

## Technical References

**Data Source:**
- [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
- 64-channel EEG, 160 Hz sampling rate
- Motor imagery tasks: left hand, right hand, feet, rest

**Tools & Libraries:**
- MNE-Python — EEG processing and analysis
- Scikit-learn — Classification (SVM, preprocessing)
- Streamlit — Real-time dashboard
- NumPy, SciPy — Numerical operations

**Key Concepts:**
- Event-Related Desynchronization (ERD)
- Common Spatial Patterns (CSP)
- Power Spectral Density (PSD)
- Mu rhythm (8–13 Hz) and motor cortex lateralization

---

_This repository is a learning artifact. It documents not just what works, but what didn't — and why. Phase 1 is complete when the neural input layer is understood well enough to build on._
