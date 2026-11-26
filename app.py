import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Turbine Fleet Health & RUL Monitor",
    page_icon="⚙️",
    layout="wide",
)

# ---------------------------------------------------------
# 2. Model Definition (Matches Training Architecture)
# ---------------------------------------------------------
class LSTMReg(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def find_file(filename):
    for path in [os.path.join("data", filename), filename]:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find {filename} in root or data/ folder.")


@st.cache_resource
def load_artifacts():
    meta = joblib.load("artifacts/preprocess.joblib")
    scaler = meta["scaler"]
    sensors = (
        meta.get("sensors")
        or meta.get("sensor_cols")
        or list(getattr(scaler, "feature_names_in_", []))
        or ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
    )
    seq_len = meta.get("seq_len", 30)
    rul_cap = meta.get("rul_cap", 125.0)

    model = LSTMReg(n_features=len(sensors), hidden=64)
    state_dict = torch.load("artifacts/lstm_rul.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, scaler, sensors, seq_len, rul_cap


@st.cache_data
def load_test_data():
    cols = ["engine_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    test_df = pd.read_csv(find_file("test_FD001.txt"), sep=r"\s+", header=None, names=cols)
    rul_df = pd.read_csv(find_file("RUL_FD001.txt"), header=None, names=["RUL"])
    return test_df, rul_df


def predict_engine_trajectory(model, scaler, engine_df, sensors, seq_len, rul_cap):
    scaled = scaler.transform(engine_df[sensors]).astype(np.float32)
    n_cycles = len(scaled)
    windows = []

    for end in range(1, n_cycles + 1):
        if end < seq_len:
            pad = np.repeat(scaled[:1], seq_len - end, axis=0)
            win = np.vstack([pad, scaled[:end]])
        else:
            win = scaled[end - seq_len : end]
        windows.append(win)

    X_seq = np.array(windows, dtype=np.float32)
    with torch.no_grad():
        preds = model(torch.from_numpy(X_seq)).numpy()

    return np.clip(preds * rul_cap, 0, rul_cap)


# ---------------------------------------------------------
# 3. Load Model & Telemetry Data
# ---------------------------------------------------------
try:
    model, scaler, sensors, seq_len, rul_cap = load_artifacts()
    test_df, rul_df = load_test_data()
except Exception as e:
    st.error(f"Startup Error: {e}")
    st.info("Ensure 'artifacts/lstm_rul.pt', 'artifacts/preprocess.joblib', and the FD001 text files are present.")
    st.stop()

# ---------------------------------------------------------
# 4. Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("Fleet Telemetry Controls")

engine_ids = sorted(test_df["engine_id"].unique())
selected_engine = st.sidebar.selectbox(
    "Select Gas Turbine Unit (Test Fleet)",
    engine_ids,
    format_func=lambda x: f"Turbine Unit #{x:03d}",
)

engine_data = test_df[test_df["engine_id"] == selected_engine].reset_index(drop=True)
max_cycle = int(engine_data["cycle"].max())
true_final_rul = int(rul_df.iloc[selected_engine - 1]["RUL"])

current_cycle = st.sidebar.slider(
    "Simulated Operating Cycle",
    min_value=1,
    max_value=max_cycle,
    value=max_cycle,
    help="Scrub through operating cycles to simulate live sensor telemetry up to cutoff.",
)

alert_threshold = st.sidebar.slider(
    "Maintenance Alert Threshold (Cycles)",
    min_value=10,
    max_value=60,
    value=30,
    step=5,
    help="Triggers a maintenance warning when predicted RUL falls below this limit.",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "**Model:** PyTorch Sequence LSTM (30-cycle lookback, 14 sensors)\n\n"
    "**Dataset:** NASA C-MAPSS FD001 Turbofan Degradation"
)

# ---------------------------------------------------------
# 5. Header & Tabs
# ---------------------------------------------------------
st.title("Gas Turbine Predictive Maintenance & RUL Monitor")
st.markdown(
    "Condition-based monitoring dashboard forecasting **Remaining Useful Life (RUL)** "
    "from multi-sensor telemetry to prevent unplanned rotating-equipment downtime."
)

tab1, tab2 = st.tabs(["Live Turbine Health Monitor", "Model Benchmarks & Methodology"])

# =========================================================
# TAB 1: LIVE TURBINE HEALTH MONITOR
# =========================================================
with tab1:
    rul_preds = predict_engine_trajectory(model, scaler, engine_data, sensors, seq_len, rul_cap)
    current_pred_rul = float(rul_preds[current_cycle - 1])

    # Status classification
    if current_pred_rul <= alert_threshold * 0.6:
        status_label = "CRITICAL — SCHEDULE IMMEDIATE OVERHAUL"
        status_color = "error"
    elif current_pred_rul <= alert_threshold:
        status_label = "WARNING — PLAN PREVENTIVE MAINTENANCE"
        status_color = "warning"
    else:
        status_label = "HEALTHY — NORMAL OPERATION"
        status_color = "success"

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Asset", f"Unit #{selected_engine:03d}")
    c2.metric("Current Cycle", f"{current_cycle} / {max_cycle}")
    c3.metric(
        "Predicted RUL",
        f"{current_pred_rul:.1f} cycles",
        delta=f"{current_pred_rul - alert_threshold:+.1f} vs threshold",
    )
    if current_cycle == max_cycle:
        c4.metric(
            "Actual RUL at Cutoff",
            f"{true_final_rul} cycles",
            delta=f"Error: {current_pred_rul - true_final_rul:+.1f} cycles",
            delta_color="off",
        )
    else:
        c4.metric("Lookback Window", f"{min(current_cycle, seq_len)} cycles", delta="Active LSTM buffer", delta_color="off")

    if status_color == "error":
        st.error(f"**Asset Status:** {status_label}")
    elif status_color == "warning":
        st.warning(f"**Asset Status:** {status_label}")
    else:
        st.success(f"**Asset Status:** {status_label}")

    # Plots Row
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Predicted RUL Trajectory")
        fig1, ax1 = plt.subplots(figsize=(7, 4.2))
        cycles_arr = engine_data["cycle"].values[:current_cycle]
        preds_arr = rul_preds[:current_cycle]

        ax1.plot(cycles_arr, preds_arr, color="#1f77b4", linewidth=2.2, label="LSTM Predicted RUL")
        ax1.axhline(alert_threshold, color="#d62728", linestyle="--", linewidth=1.5, label=f"Alert Threshold ({alert_threshold} cyc)")
        ax1.scatter([current_cycle], [current_pred_rul], color="#1f77b4", s=60, zorder=5)

        if current_cycle == max_cycle:
            ax1.scatter([max_cycle], [true_final_rul], color="#2ca02c", s=70, marker="D", zorder=6, label=f"True Cutoff RUL ({true_final_rul} cyc)")

        ax1.set_xlim(1, max(max_cycle + 5, 35))
        ax1.set_ylim(0, rul_cap + 15)
        ax1.set_xlabel("Operating Cycle")
        ax1.set_ylabel("Remaining Useful Life (Cycles)")
        ax1.grid(True, alpha=0.25)
        ax1.legend(loc="upper right", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig1)

    with col_right:
        st.subheader("Key Sensor Drift & Window")
        key_sensors = ["s2", "s4", "s11", "s12"]
        sensor_names = {
            "s2": "s2 (LPC Outlet Temp)",
            "s4": "s4 (LPT Outlet Temp)",
            "s11": "s11 (HPC Static Pressure)",
            "s12": "s12 (Fuel Flow Ratio)",
        }

        fig2, axes = plt.subplots(2, 2, figsize=(7, 4.2), sharex=True)
        win_start = max(1, current_cycle - seq_len + 1)

        for ax, s in zip(axes.ravel(), key_sensors):
            ax.plot(engine_data["cycle"].values[:current_cycle], engine_data[s].values[:current_cycle], color="#333333", linewidth=1.3)
            ax.axvspan(win_start, current_cycle, color="#ff7f0e", alpha=0.22, label="LSTM Window")
            ax.set_title(sensor_names[s], fontsize=9, fontweight="bold")
            ax.grid(True, alpha=0.25)

        axes[1, 0].set_xlabel("Cycle", fontsize=8)
        axes[1, 1].set_xlabel("Cycle", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig2)

    st.caption(
        f"The shaded orange region shows the active {seq_len}-cycle sequence window currently processed by the LSTM."
    )

# =========================================================
# TAB 2: MODEL BENCHMARKS & METHODOLOGY
# =========================================================
with tab2:
    st.subheader("Experimental Benchmark Results (NASA C-MAPSS FD001)")
    st.markdown(
        "All models were evaluated using a **leak-free engine-level split** (holding out 20% of engines entirely for validation) "
        "and scored on the official 100-engine test set at each turbine's final recorded cycle."
    )

    results_df = pd.DataFrame(
        [
            {"Model": "Mean Predictor (Baseline)", "Input Representation": "Constant training mean", "Val RMSE": "41.72", "Test RMSE": "43.07", "NASA Asymmetric Score": "33,629.2"},
            {"Model": "Random Forest Regressor", "Input Representation": "Single cycle (28 engineered features)", "Val RMSE": "16.51", "Test RMSE": "19.23", "NASA Asymmetric Score": "1,136.1"},
            {"Model": "XGBoost Regressor", "Input Representation": "Single cycle (28 engineered features)", "Val RMSE": "16.40", "Test RMSE": "17.88", "NASA Asymmetric Score": "851.4"},
            {"Model": "Sequence LSTM (Deployed)", "Input Representation": "30-cycle sliding window (14 sensors)", "Val RMSE": "11.82*", "Test RMSE": "15.62", "NASA Asymmetric Score": "476.7"},
        ]
    )
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.caption("*LSTM validation RMSE excludes the first 29 cycles of each validation engine; test metrics are evaluated identically across all 100 test engines.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Why Sequence Modeling Wins")
        st.markdown(
            "- **Cumulative Wear Capture:** Mechanical degradation is path-dependent. Processing 30-cycle trajectories allows the LSTM to detect subtle acceleration in temperature and pressure drift.\n"
            "- **Fewer Dangerous Late Predictions:** Compared to XGBoost, the LSTM cuts the asymmetric NASA penalty score by **44%** (from `851.4` to `476.7`), avoiding over-optimistic RUL estimates near failure."
        )
    with col_b:
        st.markdown("#### Industrial Reliability Framing")
        st.markdown(
            "- **Piecewise RUL Target (125-cycle cap):** Early in a turbine's lifecycle, sensor behavior is flat and healthy. Capping RUL at 125 cycles focuses model capacity on the active wear-out regime.\n"
            "- **Asymmetric Risk Penalty:** In rotating-equipment operations, predicting failure *too late* risks unplanned shutdowns and safety incidents, making the NASA score critical alongside RMSE."
        )