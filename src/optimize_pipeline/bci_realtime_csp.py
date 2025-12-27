"""
Implementation of CSP for optimized BCI real-time processing.
Tweaking and integrating the pipeline to accomodate real-time constraints.
Optimizing the Real-BCI system streaming to improve performance for next phase.
"""

import mne
from mne.decoding import CSP
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from collections import deque
import numpy as np
import pickle
import time
import queue

# --- Config ---
PLOT_MAXLEN = 200
POLL_INTERVAL = 0.1  # seconds

# --- Thread-safe queue for incoming results from the simulator thread ---
results_q = queue.Queue()

# --- Helpers: defaults stored in st.session_state for persistence across reruns ---
if "pred_history" not in st.session_state:
    st.session_state.pred_history = deque(maxlen=PLOT_MAXLEN)
if "true_history" not in st.session_state:
    st.session_state.true_history = deque(maxlen=PLOT_MAXLEN)
if "time_points" not in st.session_state:
    st.session_state.time_points = deque(maxlen=PLOT_MAXLEN)
if "correct_history" not in st.session_state:
    st.session_state.correct_history = deque(maxlen=PLOT_MAXLEN)
if "current_time" not in st.session_state:
    st.session_state.current_time = 0.0
if "total_predictions" not in st.session_state:
    st.session_state.total_predictions = 0
if "correct_predictions" not in st.session_state:
    st.session_state.correct_predictions = 0
if "running" not in st.session_state:
    st.session_state.running = False

# --- UI layout ---
st.set_page_config(page_title="BCI Dashboard (Streamlit)", layout="wide", initial_sidebar_state="auto")
st.title("🧠 Real-Time BCI Dashboard — Lean & Modern")

left_col, mid_col, right_col = st.columns([2, 3, 2])

with left_col:
    st.subheader("Current Prediction")
    pred_placeholder = st.empty()
    truth_placeholder = st.empty()
    status_placeholder = st.empty()

with mid_col:
    st.subheader("Confidence")
    conf_bar = st.empty()
    conf_text = st.empty()
    st.write("")  # spacer
    st.subheader("Accuracy")
    acc_placeholder = st.empty()

with right_col:
    st.subheader("Controls")
    start_button = st.button("Start Stream")
    stop_button = st.button("Stop Stream")
    st.write("")
    st.write("Model file:")
    st.text("/data/motor_imagery_model.pkl (edit path below if needed)")
    st.write("")
    st.write("Tip: close the Codespaces forwarded port to stop.")

plot_placeholder = st.empty()

# --- Functions to render UI components ---
def render_prediction_block(pred_label_str, true_label_str, confidence, correct, status_str="Classifying"):
    # Prediction box
    if pred_label_str is None:
        pred_text = "Waiting..."
    else:
        symbol = "✓" if correct else "✗"
        pred_text = f"{symbol} {pred_label_str}"
    pred_placeholder.markdown(f"**{pred_text}**", unsafe_allow_html=True)
    truth_placeholder.markdown(f"**True:** {true_label_str}", unsafe_allow_html=True)
    # Status + confidence
    status_placeholder.markdown(f"**Status:** {status_str}")
    conf_pct = confidence * 100 if confidence is not None else 0.0
    conf_text.markdown(f"**{conf_pct:.1f}%**")
    # Draw a horizontal bar using matplotlib inside streamlit (simple)
    fig_conf, ax_conf = plt.subplots(figsize=(6, 0.35))
    ax_conf.barh([0], [conf_pct], height=0.6)
    ax_conf.set_xlim(0, 100)
    ax_conf.set_yticks([])
    ax_conf.set_xticks([0,25,50,75,100])
    ax_conf.set_xlabel("Confidence (%)")
    plt.tight_layout()
    conf_bar.pyplot(fig_conf)
    plt.close(fig_conf)

def render_accuracy():
    total = st.session_state.total_predictions
    correct = st.session_state.correct_predictions
    if total == 0:
        acc_placeholder.markdown("**Accuracy:** --- (0 / 0 predictions)")
    else:
        acc = (correct / total) * 100
        acc_placeholder.markdown(f"**Accuracy:** {acc:.1f}%  ({correct} / {total} correct)")

def render_history_plot():
    times = list(st.session_state.time_points)
    preds = list(st.session_state.pred_history)
    truths = list(st.session_state.true_history)
    corrects = np.array(list(st.session_state.correct_history), dtype=bool)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    if len(times) > 0:
        ax.plot(times, truths, linestyle='--', marker='s', label='Ground Truth', alpha=0.6)
        # scatter correct vs wrong
        times_arr = np.array(times)
        preds_arr = np.array(preds)
        if corrects.any():
            ax.scatter(times_arr[corrects], preds_arr[corrects], label='Correct', zorder=3, color='green')
        if (~corrects).any():
            ax.scatter(times_arr[~corrects], preds_arr[~corrects], label='Wrong', zorder=3, color='red')
    ax.set_ylim(-0.3, 1.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Left Hand', 'Right Hand'])
    ax.set_xlabel('Time (s)')
    ax.set_title('Prediction History (Green=Correct, Red=Wrong, Gold=Truth)')
    ax.grid(True, alpha=0.2)
    ax.legend(loc='upper left')
    plt.tight_layout()
    plot_placeholder.pyplot(fig)
    plt.close(fig)

# --- Integration helpers for simulator thread to call ---
def enqueue_result(result, ground_truth=None):
    """
    Call this from your simulator/C++ streaming callback thread.
    Example (inside simulator thread):
        result = bci.process_chunk(chunk)
        gt = sim.get_current_ground_truth()
        results_q.put((result, gt))
    """
    results_q.put((result, ground_truth))

# --- Start / stop handling ---
def start_streaming():
    if st.session_state.running:
        st.warning("Already running.")
        return
    st.session_state.running = True

    
    try:
        from src.simulator import EEGSimulator
        from src.optimize_pipeline.classifier import EventAlignedBCI
    except Exception as e:
        st.error(f"Error importing simulator/classifier: {e}")
        st.session_state.running = False
        return

    # Adjust these paths if your workspace layout differs
    EDF_FILE = "data/S072R04.edf"
    MODEL_PKL = "models/model_csp_bundle.pkl"
    MOTOR_CHANNELS = [1, 3, 5, 8, 10, 12, 15, 17, 19]

    # Load model
    try:
        with open(MODEL_PKL, "rb") as f:
            saved = pickle.load(f)

        model = saved["model"]
        scaler = saved["scaler"]

        # Extract CSP parameters
        csp_data = saved["csp_data"]
        csp_filters = csp_data["filters_"]   # (n_components_full, n_channels)
        csp_mean = csp_data["mean_"]         # (n_components,)
        csp_std = csp_data["std_"]           # (n_components,)
        csp_log = csp_data["log"]            # True/False
        n_components = csp_data.get("n_components", len(csp_mean))  # Number of CSP components
    except Exception as e:
        st.error(f"Failed loading model pkl: {e}")
        st.session_state.running = False
        return

    # Build simulator and BCI
    try:
        sim = EEGSimulator(EDF_FILE, chunk_duration=0.2)
        events, event_dict = sim.get_event()
        if len(events) == 0:
            st.error("No events found in EDF file.")
            st.session_state.running = False
            return
        bci = EventAlignedBCI(
            model=model,
            scaler=scaler,
            csp_filters=csp_filters,
            csp_mean=csp_mean,
            csp_std=csp_std,
            csp_log=csp_log,
            n_components=n_components,
            events=events,
            event_dict=event_dict,
            sf=int(sim.sf),
            motor_channels=MOTOR_CHANNELS
        )
    except Exception as e:
        st.error(f"Error creating simulator/BCI: {e}")
        st.session_state.running = False
        return

    # Callback used by simulator to push to queue
    def on_chunk(chunk):
        try:
            result = bci.process_chunk(chunk)
            gt = sim.get_current_ground_truth()
            results_q.put((result, gt))
        except Exception as e:
            # Put a safe None so UI doesn't crash; you can inspect logs
            results_q.put((None, None))
            print("on_chunk error:", e)

    # Start streaming thread
    sim.start_stream_thread(on_chunk)

    # Store sim reference to session so we can stop it later
    st.session_state._sim = sim
    st.session_state._bci = bci

def stop_streaming():
    if not st.session_state.running:
        st.info("Not running.")
        return
    st.session_state.running = False
    sim = st.session_state.get("_sim", None)
    if sim:
        try:
            sim.stop_stream()
        except Exception as e:
            print("Error stopping sim:", e)
    st.success("Stream stopped.")

# --- Buttons ---
if start_button:
    start_streaming()
if stop_button:
    stop_streaming()

# --- Main polling loop (UI refresh) ---
# This loop will run as long as the app is active. It polls the queue and updates UI state,
# then redraws the widgets. It's intentionally simple and robust.
try:
    while True:
        updated = False
        try:
            item = results_q.get(timeout=POLL_INTERVAL)
        except queue.Empty:
            item = None

        if item is not None:
            result, ground_truth = item
            # if simulation sent a None marker, skip it
            if result is None:
                # render 'idle' UI (no new classification)
                render_prediction_block(None, "...", 0.0, False, status_str="Idle/Error")
            else:
                # Extract fields using same keys your TK version expected
                status = result.get("status", "")
                if status == "skipped":
                    render_prediction_block(None, "(Not classifying)", 0.0, False, status_str="Rest")
                elif status != "classified":
                    # buffer not ready
                    render_prediction_block(None, "...", 0.0, False, status_str="Buffer")
                else:
                    pred_label = result.get("pred_label", "Unknown")
                    true_label_name = result.get("true_label_name", "Unknown")
                    confidence = float(result.get("confidence", 0.0))
                    correct = bool(result.get("correct", False))
                    pred_value = int(result.get("prediction", 0))
                    true_value = int(result.get("true_label", 0))

                    # Update session histories
                    st.session_state.pred_history.append(pred_value)
                    st.session_state.true_history.append(true_value)
                    st.session_state.correct_history.append(correct)
                    st.session_state.time_points.append(st.session_state.current_time)
                    st.session_state.current_time += 0.1

                    # Update accuracy counters
                    st.session_state.total_predictions += 1
                    if correct:
                        st.session_state.correct_predictions += 1

                    # Render UI blocks
                    render_prediction_block(pred_label, true_label_name, confidence, correct, status_str="Classifying")
                    render_accuracy()
                    render_history_plot()
            updated = True

        # If nothing new, still update small parts so UI feels alive
        if not updated:
            render_accuracy()
            render_history_plot()

        # Break the loop if user has stopped streaming
        if not st.session_state.running:
            break

        # Sleep a bit before next poll
        time.sleep(POLL_INTERVAL)

except Exception as e:
    st.error(f"Runtime error in dashboard loop: {e}")
    # ensure simulator stopped
    try:
        sim = st.session_state.get("_sim", None)
        if sim:
            sim.stop_stream()
    except Exception:
        pass

# End message when stopped
if not st.session_state.running:
    st.write("Stream is not running. Click **Start Stream** to begin.")


