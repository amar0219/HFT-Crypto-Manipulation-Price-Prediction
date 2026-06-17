import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import torch
from loguru import logger
from config.settings import Config
from src.models.lstm_detector import LSTMDetector, LSTMTrainer
from src.models.deeplob import DeepLOB, DeepLOBTrainer


# ─── Fusion Layer ────────────────────────────────────────────
class FusionLayer:
    """
    Dono models ko combine karta hai —
    LSTM Detector  → Manipulation Flag
    DeepLOB        → Price Direction
    Fusion Output  → Manipulation-aware Price Prediction
    """

    def __init__(self):
        self.device          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lstm_trainer    = LSTMTrainer()
        self.deeplob_trainer = DeepLOBTrainer()
        self.is_ready        = False
        logger.info("FusionLayer initialized")

    # ─── Load Both Models ───────────────────────────────────
    def load_models(self, df):
        """Dono trained models load karta hai"""
        logger.info("Loading both models...")

        seq_len   = Config.SEQUENCE_LENGTH
        feat_cols = self.lstm_trainer.get_feature_cols(df)
        n_feats   = len(feat_cols)

        # LSTM Detector load
        self.lstm_trainer.prepare_data(df, seq_len=seq_len)
        self.lstm_model = LSTMDetector(
            input_size  = n_feats,
            hidden_size = 128,
            num_layers  = 2,
            dropout     = 0.5
        ).to(self.device)
        self.lstm_model.load_state_dict(
            torch.load("src/models/saved/lstm_detector_best.pt",
                       map_location=self.device)
        )
        self.lstm_model.eval()
        logger.info("✅ LSTM Detector loaded")

        # DeepLOB load
        self.deeplob_trainer.prepare_data(df, seq_len=30)
        self.deeplob_model = DeepLOB(
            input_size  = n_feats,
            seq_len     = 30,
            num_classes = 2
        ).to(self.device)
        self.deeplob_model.load_state_dict(
            torch.load("src/models/saved/deeplob_best.pt",
                       map_location=self.device)
        )
        self.deeplob_model.eval()
        logger.info("✅ DeepLOB loaded")

        self.is_ready  = True
        self.feat_cols = feat_cols
        self.seq_len   = seq_len

    # ─── Predict Single Window ──────────────────────────────
    def predict(self, window_df):
        """
        Ek window ka prediction karta hai
        window_df → last N rows ka DataFrame
        Returns dict with:
          - manipulation_flag  : 0/1
          - manipulation_prob  : 0.0-1.0
          - price_direction    : "Up" / "Down"
          - price_prob         : 0.0-1.0
          - signal             : final fused signal
          - reliable           : True/False
        """
        if not self.is_ready:
            raise RuntimeError("Models not loaded! Call load_models() first.")

        # ── LSTM prediction ──────────────────────────
        lstm_seq_len = self.seq_len
        X_lstm = self.lstm_trainer.scaler.transform(
            window_df[self.feat_cols].values
        )
        if len(X_lstm) < lstm_seq_len:
            return None

        X_lstm  = X_lstm[-lstm_seq_len:]
        X_lstm  = torch.tensor(X_lstm, dtype=torch.float32) \
                      .unsqueeze(0).to(self.device)

        with torch.no_grad():
            lstm_out   = self.lstm_model(X_lstm)
            lstm_probs = torch.softmax(lstm_out, dim=1).cpu().numpy()[0]

        manip_flag = int(lstm_probs[1] > 0.5)
        manip_prob = float(lstm_probs[1])

        # ── DeepLOB prediction ───────────────────────
        X_dlob = self.deeplob_trainer.scaler.transform(
            window_df[self.feat_cols].values
        )
        if len(X_dlob) < 30:
            return None

        X_dlob  = X_dlob[-30:]
        X_dlob  = torch.tensor(X_dlob, dtype=torch.float32) \
                      .unsqueeze(0).to(self.device)

        with torch.no_grad():
            dlob_out   = self.deeplob_model(X_dlob)
            dlob_probs = torch.softmax(dlob_out, dim=1).cpu().numpy()[0]

        price_dir  = "Up" if dlob_probs[1] > dlob_probs[0] else "Down"
        price_prob = float(max(dlob_probs))

        # ── Fusion Logic ─────────────────────────────
        # Agar manipulation detect hua → prediction unreliable!
        reliable = manip_flag == 0

        if not reliable:
            signal = "⚠️  MANIPULATION DETECTED — Prediction Unreliable"
        else:
            signal = f"✅ {price_dir} — Reliable Prediction"

        return {
            "manipulation_flag" : manip_flag,
            "manipulation_prob" : round(manip_prob, 4),
            "price_direction"   : price_dir,
            "price_prob"        : round(price_prob, 4),
            "signal"            : signal,
            "reliable"          : reliable
        }

    # ─── Batch Predict ──────────────────────────────────────
    def predict_batch(self, df):
        """
        Poore dataset pe sliding window predictions
        Returns DataFrame with all predictions
        """
        logger.info("Running batch predictions...")
        results  = []
        min_rows = max(self.seq_len, 30)

        for i in range(min_rows, len(df)):
            window = df.iloc[i - min_rows: i]
            pred   = self.predict(window)

            if pred:
                pred["timestamp"] = df.iloc[i]["timestamp"] \
                    if "timestamp" in df.columns else i
                pred["mid_price"] = df.iloc[i]["mid_price"] \
                    if "mid_price" in df.columns else None
                results.append(pred)

        results_df = pd.DataFrame(results)
        logger.info(f"Batch predictions done | Total: {len(results_df)}")

        # Summary
        manip_count    = results_df["manipulation_flag"].sum()
        reliable_count = results_df["reliable"].sum()
        up_count       = (results_df["price_direction"] == "Up").sum()
        down_count     = (results_df["price_direction"] == "Down").sum()

        print(f"\n📊 Fusion Results Summary:")
        print(f"   Total predictions    : {len(results_df)}")
        print(f"   🚨 Manipulation alerts: {manip_count} "
              f"({manip_count/len(results_df)*100:.1f}%)")
        print(f"   ✅ Reliable predictions: {reliable_count} "
              f"({reliable_count/len(results_df)*100:.1f}%)")
        print(f"   📈 Up signals          : {up_count}")
        print(f"   📉 Down signals        : {down_count}")

        return results_df

    def save_results(self, results_df, path=None):
        """Results CSV mein save karo"""
        if path is None:
            path = f"{Config.DATA_DIR}fusion_results.csv"
        results_df.to_csv(path, index=False)
        logger.info(f"💾 Results saved → {path}")
        print(f"\n💾 Saved to: {path}")


# ─── Run ────────────────────────────────────────────────────
if __name__ == "__main__":
    # Data load
    data_path = f"{Config.DATA_DIR}features_LOB_BTCUSDT.csv"
    print(f"📂 Loading: {data_path}")
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = df[df["price_direction"] != -1].reset_index(drop=True)
    print(f"✅ Data loaded | Shape: {df.shape}")

    # Fusion
    fusion = FusionLayer()
    fusion.load_models(df)

    # Single prediction test
    print("\n🔍 Single Prediction Test:")
    window = df.iloc[-60:]
    result = fusion.predict(window)
    print(f"   Manipulation Flag : {result['manipulation_flag']}")
    print(f"   Manipulation Prob : {result['manipulation_prob']}")
    print(f"   Price Direction   : {result['price_direction']}")
    print(f"   Price Prob        : {result['price_prob']}")
    print(f"   Signal            : {result['signal']}")
    print(f"   Reliable          : {result['reliable']}")

    # Batch predictions
    print("\n🚀 Running Batch Predictions...")
    results_df = fusion.predict_batch(df)

    # Save
    fusion.save_results(results_df)

    # Preview
    print("\n📊 Sample Results:")
    print(results_df[["timestamp", "mid_price",
                       "manipulation_flag", "price_direction",
                       "reliable", "signal"]].tail(10).to_string())