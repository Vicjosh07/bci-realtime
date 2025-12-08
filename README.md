# Real-Time EEG Motor Imagery BCI System

A lightweight experimental Brain–Computer Interface pipeline designed to classify motor imagery (left vs right hand) in real-time using EEG signals.

## 🎯 Current Focus

* Real-time EEG data streaming (simulated for now)
* Sliding-window preprocessing (8–30 Hz band-pass)
* CSP feature extraction (offline-trained)
* SVM classification
* Interactive visualization dashboard (Streamlit)

## 🧩 Tech Stack

* Python, MNE, NumPy, SciKit-Learn
* Streamlit for live dashboard
* Matplotlib for brain-signal visualization

## 🧠 Source of Data

* PhysioNet EEG Motor Movement/Imagery Dataset (BCI Competition III subset)

## 📡 Real-Time Simulation

Window-buffered streaming mimicking incoming EEG data:

* 9 motor cortex channels
* 560-sample sliding windows (~2s)
* Per-window inference + live plot update

## 🚧 Upcoming Enhancements

* Fully integrated CSP transform using learned filter bank
* Real-device streaming support (LSL planned)
* Confidence calibration + adaptive smoothing
* Improved UX and visual feedback in dashboard

## 🏗️ Intended Long-Term Goal

A foundation for human–AI symbiosis systems:

* Robust online BCI loop
* Spatial computing & smart-device control
* Event-driven neural UI interactions

---

