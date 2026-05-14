# Stockout Prediction using Multi-Modal Data Fusion

**Master's Thesis Project** *Retail Demand Forecasting & Anomaly Detection System*

---

## 📌 Project Overview

This project implements a **Deep Learning system** designed to predict and prevent stockouts in a retail environment. Unlike traditional forecasting methods that rely solely on sales history, this system uses **Data Fusion** to incorporate external context (Oil Prices, Holidays, Transactions) and static item identity (Product Families, Store Clusters).

The core model is a **Multi-Input Hybrid Neural Network** that combines:

1. **LSTM (Long Short-Term Memory):** To capture temporal trends and seasonality from dynamic time-series data.
2. **Entity Embeddings:** To learn latent representations of categorical variables (Item ID, Store ID, Family).

The system outputs a "Baseline Demand Forecast" and compares it against real-time volatility to identify **High-Risk Stockout Events** before they happen.

---

## 📂 Project Structure

```text
Stockout_Prediction_Project/
│
├── data/
│   ├── raw/                  # Original dataset (sales, oil, holidays)
│   └── processed/            # Cleaned data & Numpy arrays (X_seq.npy, etc.)
│
├── models/
│   └── final_model_mae.keras # The trained Multi-Input Model (Saved Artifact)
│
├── images/                   # Generated graphs and visualizations
│
├── src/                      # Source Code
│   ├── 01_preprocess...py    # Data Cleaning scripts
│   ├── 02_data_fusion.py     # Merges Sales + External Factors
│   ├── 03_multi_input...py   # Prepares 3D Tensors for LSTM
│   ├── 04_train_model.py     # Training loop (Time-Based Split)
│   ├── 06_stockout_report.py # Generates the Business Risk Report
│   ├── 07_debug_model.py     # Validates model on historical data
│   └── 12_forecast_future.py # Generates 14-day future forecasts
│
├── requirements.txt          # Python dependencies
└── README.md                 # This file

```

---

## 🚀 Installation & Setup

### 1. Prerequisites

* Python 3.8 or higher.
* A computer with at least 8GB RAM (16GB recommended for data processing).

### 2. Install Dependencies

Open your terminal/command prompt in the project folder and run:

```bash
pip install -r requirements.txt

```

*(Note: The `requirements.txt` should include: `numpy`, `pandas`, `tensorflow`, `matplotlib`, `seaborn`, `scikit-learn`)*

---

## 💻 How to Run

You can run the full pipeline or just the inference scripts to see the results.

### Option A: Quick Start (Generate Results Only)

*Use this option if the model is already trained and you want to see the analytics.*

**1. Generate the Historical Validation Graph**
Visualizes the "Best Seller" item to prove the model learned temporal patterns (Blue Line vs Orange Line).

```bash
python src/07_debug_model_v2.py

```

*Output:* Check `images/best_seller_analysis.png`

**2. Generate the Future Forecast (Deployment Mode)**
Simulates a real-world scenario by predicting the next 14 days into the unknown future (Orange Line only).

```bash
python src/12_b_forecast_robust.py

```

*Output:* Check `images/future_forecast_fixed.png`

**3. Generate the Critical Stockout Report**
Scans the test set to identify items with the highest "Stockout Severity."

```bash
python src/06_stockout_report.py

```

*Output:* A table printed in the console and saved to `final_stockout_report.csv`.

---

### Option B: Full Reproduction (Training Pipeline)

*Use this option to rebuild the project from raw data.*

1. **Clean Data:** Run `src/01_preprocess_metadata.py` and `src/01_b_clean_sales.py`.
2. **Fuse Data:** Run `src/02_data_fusion.py` to create the master dataset.
3. **Prepare Tensors:** Run `src/03_multi_input_prep.py` to generate `.npy` files for the Neural Network.
4. **Train Model:** Run `src/04_multi_input_train_time_split.py`.
* *Note:* Training takes approx. 20-40 minutes depending on GPU availability.



---

## 📊 Key Results & Insights

### 1. The "Conservative Bias"

The model successfully predicts the **direction** of demand trends but consistently under-predicts extreme spikes. This is a known property of L2/L1 loss functions in retail, acting as a "Safe Baseline."

### 2. Stockout Detection

By measuring the gap between the AI's safe baseline and real-world volatility, the system identified a **Stockout Gap**.

* **Insight:** Items in the **GROCERY_I** family experience the most frequent stockouts due to high volume.
* **Insight:** Items in the **PRODUCE** family have the highest prediction error due to unobservable variables (freshness/visual quality).

### 3. Deployment Capability

The system includes a **Recursive Forecasting** module (`src/12_b...`) capable of projecting stable demand curves 14 days into the future, enabling proactive inventory ordering.

---

## 🛠 Technologies Used

* **Language:** Python 3.9
* **Deep Learning:** TensorFlow / Keras (Functional API)
* **Architecture:** Multi-Input (LSTM + Embedding Layers)
* **Data Processing:** Pandas, NumPy, Scikit-Learn
* **Visualization:** Matplotlib, Seaborn

---

## 👤 Author

**Patrick MAALOUF**
Master's Candidate
*Project for Thesis Defense*