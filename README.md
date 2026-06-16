# 🏦 HFT Market Manipulation Detection & Price Prediction

A production-ready deep learning system that detects market manipulation patterns (spoofing & layering) and predicts mid-price direction in High-Frequency Trading using real-time Binance order book data.

---

## 📌 Project Overview

High-Frequency Trading markets operate at millisecond speeds, making them vulnerable to manipulation tactics like **spoofing** and **layering**. This project builds a unified deep learning framework that:

1. **Detects manipulation** — LSTM-based binary classifier that flags suspicious order book activity
2. **Predicts price direction** — CNN+LSTM (DeepLOB-inspired) model that forecasts Up/Down price movement
3. **Fuses both signals** — Manipulation-aware predictions (flags unreliable forecasts made under manipulated conditions)
4. **Visualizes in real-time** — Streamlit dashboard with live alerts and charts

---

## 📊 Results

| Model | Task | Accuracy | F1 Score |
|---|---|---|---|
| LSTM Detector | Manipulation Detection | **79%** | 0.77 |
| DeepLOB | Price Direction (Up/Down) | **65%** | 0.67 |

> Note: Models trained on ~1 hour of real BTC/USDT order book data from Binance.

---

## 🏗️ Project Structure

```
HFT_Project/
├── src/
│   ├── data/
│   │   └── binance_collector.py     ← Real-time LOB data collection
│   ├── features/
│   │   └── feature_builder.py       ← Feature engineering + labeling
│   ├── models/
│   │   ├── lstm_detector.py         ← Manipulation detection model
│   │   ├── deeplob.py               ← Price direction prediction model
│   │   └── saved/                   ← Trained model weights (.pt files)
│   └── fusion/
│       └── combiner.py              ← Fusion layer (coming soon)
├── dashboard/
│   └── app.py                       ← Streamlit dashboard (coming soon)
├── data/
│   ├── LOB_BTCUSDT_*.csv            ← Raw order book snapshots
│   └── features_LOB_BTCUSDT.csv     ← Engineered features
├── logs/                            ← Auto-generated logs
├── notebooks/
│   └── 01_eda.ipynb                 ← Exploratory Data Analysis
├── config/
│   └── settings.py                  ← Centralized configuration
├── tests/                           ← Unit tests (coming soon)
├── .env                             ← Environment variables (not committed)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- Windows / Mac / Linux
- Internet connection (for Binance API)

### Step 1 — Clone the Repository
```bash
git clone https://github.com/yourusername/HFT_Project.git
cd HFT_Project
```

### Step 2 — Create Virtual Environment
```bash
python -m venv hft_env

# Windows
hft_env\Scripts\activate

# Mac/Linux
source hft_env/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Setup Environment Variables
Create a `.env` file in the root directory:
```env
SYMBOL=BTCUSDT
LOB_LEVELS=20
COLLECTION_INTERVAL=0.5
DATA_DIR=data/
LOG_DIR=logs/
```

---

## 🚀 Usage

### 1. Collect Order Book Data
```bash
python -m src.data.binance_collector
```
Collects 5000 LOB snapshots (~42 min) from Binance and saves to `data/`.

### 2. Build Features
```bash
python -m src.features.feature_builder
```
Generates 27 engineered features including price velocity, order imbalance, manipulation score, and price direction labels.

### 3. Train Manipulation Detector
```bash
python -m src.models.lstm_detector
```
Trains a 2-layer LSTM with oversampling to handle class imbalance.

### 4. Train Price Predictor
```bash
python -m src.models.deeplob
```
Trains CNN+LSTM DeepLOB model for Up/Down price direction prediction.

---

## 🧠 Technical Architecture

```
Binance API (Real-time LOB)
          ↓
  Feature Engineering
  (27 features extracted)
          ↓
  ┌───────────────────────────┐
  │                           │
  ▼                           ▼
LSTM Detector            DeepLOB Model
(Manipulation)           (Price Direction)
Binary: 0/1              Binary: Up/Down
  │                           │
  └──────────┬────────────────┘
             ▼
       Fusion Layer
  (Manipulation-aware predictions)
             ↓
    Streamlit Dashboard
  (Real-time alerts + charts)
```

---

## 📐 Feature Engineering

| Feature | Description |
|---|---|
| `price_velocity` | Rate of mid-price change (rolling 5) |
| `price_deviation` | Distance from 10-period MA in std units |
| `order_imbalance` | (bid_vol - ask_vol) / total_vol |
| `extreme_imbalance` | Flag: imbalance > 0.8 (spoofing signal) |
| `large_order_flag` | Flag: volume > mean + 2*std (layering signal) |
| `imbalance_flip` | Rapid buy/sell side switching |
| `manipulation_score` | Composite score (0.0 - 1.0) |
| `price_direction` | Label: Up(1) / Down(0) for next N steps |

---

## 🔍 Manipulation Detection Logic

Suspicious activity is flagged using a composite scoring system:

```python
score += large_order_flag    * 0.3   # Abnormal volume
score += extreme_imbalance   * 0.3   # One-sided order book
score += imbalance_flip      * 0.2   # Rapid order cancellations
score += spread_spike        * 0.1   # Sudden spread widening
score += price_deviation > 2 * 0.1   # Abnormal price jump

# label = 1 if score >= 0.3
```

---

## 📦 Dependencies

```
torch==2.1.0          # Deep learning
pandas==2.1.0         # Data manipulation
numpy==1.24.0         # Numerical computing
scikit-learn==1.3.0   # Preprocessing + metrics
streamlit==1.28.0     # Dashboard
plotly==5.17.0        # Interactive charts
loguru==0.7.2         # Logging
python-dotenv==1.0.0  # Environment management
requests==2.31.0      # Binance API calls
```

---

## 🗓️ Development Roadmap

- [x] Real-time data collection (Binance API)
- [x] Feature engineering pipeline
- [x] LSTM manipulation detector (79% accuracy)
- [x] DeepLOB price predictor (65% accuracy)
- [ ] Fusion layer (manipulation-aware predictions)
- [ ] Streamlit real-time dashboard
- [ ] Unit tests
- [ ] LOBSTER dataset integration (NASDAQ stocks)
- [ ] GNN-based manipulation detector (advanced)
- [ ] Docker containerization

---

## 🎓 Academic Context

This project is developed as part of a Data Science research initiative at **Visvesvaraya National Institute of Technology (VNIT), Nagpur** under faculty supervision.

**Domain:** FinTech | High-Frequency Trading | Deep Learning | Time-Series Analysis

**Research inspiration:**
- DeepLOB: Deep Convolutional Neural Networks for Limit Order Books (Zhang et al., 2019)
- Detecting Spoofing in Financial Markets (Cao et al., 2020)

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It is not intended for live trading or financial advice. All data is sourced from public Binance APIs.

---

## 👨‍💻 Author

**Amar Barade**  
B.Tech Computer Science — VNIT Nagpur  
GitHub: [@amar0219](https://github.com/amar0219)

---

## 📄 License

MIT License — feel free to use for educational purposes.