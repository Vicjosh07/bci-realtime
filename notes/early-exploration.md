# Phase 1 Journal — Early Exploration & Pattern Recognition

**Phase:** Neural Signal Foundation  
**Core Goal:**  
> **Master the input layer** — learn to reliably decode human intent from brain signals.

This document captures my **early hands-on exploration** of EEG signal analysis, feature extraction, and pattern recognition before full real-time integration.

---

## 01 — Motor Imagery Signal Analysis  
**Notebook:** `01-motor-signal-analysis.ipynb`

### Concepts & Tools Learned (MNE)

- **Low-pass filtering**  
  Used to retain EEG frequencies *below* a chosen threshold and remove high-frequency noise.

- **High-pass filtering**  
  Used to retain EEG frequencies *above* a chosen threshold and remove slow signal drift.

- **Referencing**  
  EEG measures voltage differences, not absolute values.  
  A stable reference electrode is required to:
  - Reduce environmental noise
  - Isolate meaningful neural activity
  - Normalize channel comparisons

- **Epoching**  
  Segmenting continuous EEG into time-locked trials around events.  
  This enables analysis of:
  - *What* happened  
  - *When* it happened  
  - *Why* it happened (event-specific responses)

- **Power Spectral Density (PSD)**  
  PSD answers the question:  
  > “How much power exists at each frequency?”

  It converts time-domain signals into frequency-domain representations.

### Key Insight — Motor Imagery

- When imagining **left-hand movement**, the **mu rhythm (8–13 Hz)** decreases over the **right motor cortex**
- When imagining **right-hand movement**, the same rhythm decreases over the **left motor cortex**

This phenomenon is known as **Event-Related Desynchronization (ERD)**.

By comparing **C3 (left motor)** vs **C4 (right motor)** power:
- Motor intent becomes detectable
- PSD acts as a *thought detector*

---

## 02 — Attention Classifier  
**Notebook:** `02-attention-classifier.ipynb`

### Theoretical Basis

- **Alpha waves (8–13 Hz)** decrease with focused attention
- Alpha waves increase during relaxation or eyes-closed states

### Relevant Channels & Bands

- **Channels:** O1, O2, Pz  
- **Band:** Alpha (8–13 Hz)

> Mental effort → Alpha suppression

### Observations from PSD Topomap

From my analysis:

- **Alert state:**  
  Alpha power suppressed to approximately **524 – 345 μV²/Hz**

- **Relaxed state:**  
  Alpha power increased to approximately **8572 – 4809 μV²/Hz**

Across all trials:
- Alertness consistently led to **alpha suppression**
- Relaxation consistently led to **alpha amplification**

---

## 03 — Mental Workload Analysis  
**Notebook:** `03-mental-workload.ipynb`

### Theory

As cognitive load increases:

- **Theta (4–8 Hz)** increases
- **Alpha (8–13 Hz)** decreases

### EEG Signature of Mental Effort

- **Channels:** Fz, Pz, F3 (frontal and parietal regions)
- **Pattern:** High **theta / alpha ratio**
- **Interpretation:** Increased mental workload

### Dataset Limitation (Important Note)

I did **not** use a dedicated mental workload dataset.  
Instead, I experimentally repurposed runs from **PhysioNet EEGMMID**.

Even with this limitation, I observed:

- Right-hand imagery (task): Alpha suppression around **962 – 614 μV²**
- Rest runs: Alpha power around **3299 – 2503 μV²**

This validated the *direction* of the theory, though not its rigor.

---

## 05 — Post Real-Time Debugging  
**Notebook:** `05-post-realtime-debug.ipynb`

This notebook was created **after the first successful real-time motor imagery integration**.

### Problem Observed

- Real-time accuracy dropped to ~**54%**
- Other evaluation metrics degraded

### Hypotheses Investigated

- Window misalignment between training and streaming
- Signal quality mismatch between offline and real-time pipelines
- Preprocessing inconsistencies

### Root Cause Identified

- **Feature space collapse**

Observations:
- Each class was internally similar
- Both classes were also similar *to each other*
- Class centroids overlapped heavily
- Inter-class distance < intra-class variance

**Conclusion:**  
The model failed due to **non-separability**, not classifier weakness.

This insight directly informed:
- CSP pipeline refinement
- Event alignment strategy
- Later real-time optimizations

---

## Closing Reflection

These early explorations built the **signal intuition** required for real-time BCI work.

Without this phase:
- Later CSP optimizations would have been guesswork
- Real-time debugging would have lacked grounding
- Feature decisions would not have been principled

This phase laid the foundation for everything that followed.
