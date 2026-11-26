# Gas Turbine Predictive Maintenance & Remaining Useful Life (RUL) Monitor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://gas-turbine-health-monitor-dashboard.streamlit.app/)

An end-to-end **Condition-Based Monitoring (CBM)** and **Predictive Maintenance** pipeline built on the **NASA C-MAPSS (FD001)** turbofan engine degradation dataset, paired with an interactive **Streamlit Fleet Health Dashboard**.

> **Industrial Context:** Rotating equipment such as gas turbines and compressors forms the backbone of upstream and downstream oil & gas operations. Unplanned failures carry severe safety risks and costly production downtime. This project demonstrates how sequence-based deep learning forecasts equipment degradation early enough to schedule preventive maintenance while minimizing dangerous late-failure predictions.

---

## Live Interactive Dashboard

Explore the **Turbine Fleet Health & RUL Monitor** live here: **[Launch Dashboard](https://gas-turbine-health-monitor-dashboard.streamlit.app/)**

### Dashboard Capabilities
* **Simulated Live Telemetry Replay:** Select any of the 100 unseen test turbines (`Unit #001` – `Unit #100`) and scrub through operating cycles to observe real-time RUL predictions.
* **Dynamic Maintenance Alerts:** Configure custom alert thresholds (e.g., 30 cycles before failure) that trigger traffic-light operational statuses (**Healthy**, **Warning**, **Critical**).
* **30-Cycle Sliding Window Visualization:** Inspect live drift across key thermodynamic and pressure sensors (`s2`, `s4`, `s11`, `s12`) alongside the active 30-cycle lookback window processed by the LSTM.

---

## Model Benchmark Results (NASA C-MAPSS FD001)

All models were trained and evaluated using a **leak-free engine-level split** (holding out 20% of engines entirely for validation) and scored on the official 100-engine test set at each turbine's final recorded cycle.

| Model | Input Representation | Val RMSE (Cycles) | Test RMSE (Cycles) | NASA Asymmetric Score ↓ |
| :--- | :--- | :---: | :---: | :---: |
| **Mean Predictor (Baseline)** | Constant training mean | 41.72 | 43.07 | 33,629.2 |
| **Random Forest Regressor** | Single timestep (28 engineered features) | 16.51 | 19.23 | 1,136.1 |
| **XGBoost Regressor** | Single timestep (28 engineered features) | 16.40 | 17.88 | 851.4 |
| **Sequence LSTM (Deployed)** | **30-cycle sliding window (14 sensors)** | **11.82\*** | **15.62** | **476.7** |

*\*Note: The LSTM validation RMSE excludes the first 29 cycles of each validation engine due to the 30-cycle sequence window; all test metrics are evaluated identically across all 100 test engines.*

### Key Engineering Takeaways
1. **Sequence Modeling Captures Cumulative Wear:** Mechanical degradation is path-dependent. Processing 30-cycle sensor trajectories enables the PyTorch LSTM to learn rate-of-drift trends directly, outperforming single-timestep tree models on both RMSE and NASA score.
2. **44% Reduction in Late-Failure Penalty:** Compared to XGBoost (`851.4`), the LSTM lowers the asymmetric NASA penalty score to `476.7`—significantly reducing high-risk overpredictions when an engine is close to failure.
3. **Piecewise Linear RUL Target (125-Cycle Cap):** Early in a turbine's lifecycle, sensor readings remain stationary. Capping training RUL at 125 cycles focuses model capacity on the active wear-out regime where degradation signals emerge.

---

## Visual Overview

### Multi-Sensor Degradation Trends
Sensors `s2`, `s3`, `s4`, and `s11` drift steadily upward as turbines wear out, while `s7` and `s12` decline consistently. Individual units follow similar physical degradation shapes but fail at different operating lifetimes.

![Sensor Degradation Trends](figures/sensor_plots.png)

### Predicted vs. Actual RUL Across Test Fleet
Comparison of Random Forest, XGBoost, and LSTM predictions against true RUL across all 100 test engines (sorted by actual RUL). The LSTM tracks true RUL most smoothly near the critical failure zone (`< 40` cycles).

![Model Comparison](figures/predicted_vs_actual.png)

---

## Methodology & Pipeline

1. **Data Exploration & Feature Selection:** Inspected 21 sensor streams and 3 operating settings across 100 training engines (`20,631` cycles) and 100 test engines (`13,096` cycles). Removed constant/uninformative sensors, retaining **14 informative sensors** (`s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`).
2. **Leak-Free Validation Strategy:** Used `GroupShuffleSplit` grouped by `engine_id` so cycles from the same turbine never appeared in both training and validation sets.
3. **Evaluation Metrics:**
   * **RMSE:** Measures typical cycle prediction error.
   * **NASA Asymmetric Scoring Function:** Penalizes *late* predictions (predicting an engine has more life left than it actually does) exponentially more heavily than early maintenance warnings.
4. **Model Progression:** Benchmarked a Mean Baseline $\rightarrow$ Random Forest $\rightarrow$ XGBoost $\rightarrow$ PyTorch Sequence LSTM (`hidden=64`, `seq_len=30`), retraining the winning LSTM on all 100 training engines before final test evaluation and deployment.

---

## Project Structure

```text
├── app.py                     # Streamlit Turbine Fleet Health & RUL Monitor
├── artifacts/
│   ├── lstm_rul.pt            # Trained PyTorch LSTM model weights
│   └── preprocess.joblib      # Fitted MinMaxScaler and sequence metadata
├── data/
│   ├── train_FD001.txt        # NASA C-MAPSS FD001 training telemetry
│   ├── test_FD001.txt         # NASA C-MAPSS FD001 test telemetry
│   └── RUL_FD001.txt          # Ground-truth test RUL values
├── figures/
│   ├── sensor_plots.png      # Sensor degradation curves across engines
│   └── predicted_vs_actual.png   # Predicted vs. Actual RUL comparison plot
├── notebooks/
│   └── predictive_maintenance_fd001.ipynb
├── requirements.txt
└── README.md
```

---

## Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sumayahx/gas-turbine-health-monitor.git
   cd gas-turbine-health-monitor
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## Limitations & Future Work
* **Operating Regime Generalization:** `FD001` covers a single operating condition and fault mode. Extending to `FD002`–`FD004` would require operating-condition clustering/normalization prior to sequence modeling.
* **Uncertainty Quantification:** Adding Monte Carlo Dropout or quantile prediction intervals to the LSTM would give maintenance planners confidence bounds around every RUL estimate.
