import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from loguru import logger
from config.settings import Config

class FeatureBuilder:

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])
        self.df = self.df.sort_values("timestamp").reset_index(drop=True)
        logger.info(f"FeatureBuilder initialized | Rows: {len(self.df)}")

    # --- 1. Price Features ----------------------------------------------
    def add_price_features(self):
        """Price movement related features"""

        # Price change
        self.df["price_change"]    = self.df["mid_price"].diff()
        self.df["price_change_pct"]= self.df["mid_price"].pct_change() * 100

        # Price velocity — kitni tezi se price badal rahi hai
        self.df["price_velocity"]  = self.df["price_change"].rolling(5).mean()

        # Price acceleration — velocity kitni tezi se badal rahi hai
        self.df["price_accel"]     = self.df["price_velocity"].diff()

        # Rolling stats
        self.df["price_ma_10"]     = self.df["mid_price"].rolling(10).mean()
        self.df["price_ma_20"]     = self.df["mid_price"].rolling(20).mean()
        self.df["price_std_10"]    = self.df["mid_price"].rolling(10).std()

        # Distance from moving average — abnormal price moves
        self.df["price_deviation"] = (
            self.df["mid_price"] - self.df["price_ma_10"]
        ) / self.df["price_std_10"]

        logger.info("✅ Price features added")
        return self

    # --- 2. Volume Features ---------------------------------------------
    def add_volume_features(self):
        """Volume aur order size related features"""

        # Total volume
        self.df["total_volume"] = self.df["bid_total_vol"] + self.df["ask_total_vol"]

        # Volume change
        self.df["volume_change"] = self.df["total_volume"].diff()

        # Rolling volume stats
        self.df["vol_ma_10"]     = self.df["total_volume"].rolling(10).mean()
        self.df["vol_std_10"]    = self.df["total_volume"].rolling(10).std()

        # Abnormal volume ratio — normal se kitna zyada hai
        self.df["volume_ratio"]  = self.df["total_volume"] / (
            self.df["vol_ma_10"] + 1e-9
        )

        # Large order detection — 2 std se zyada = suspicious!
        self.df["large_order_flag"] = (
            self.df["total_volume"] >
            (self.df["vol_ma_10"] + 2 * self.df["vol_std_10"])
        ).astype(int)

        logger.info("✅ Volume features added")
        return self

    # --- 3. Order Book Imbalance Features --------------------------------
    def add_imbalance_features(self):
        """Order book imbalance related features"""

        # Imbalance change
        self.df["imbalance_change"] = self.df["order_imbalance"].diff()

        # Imbalance velocity
        self.df["imbalance_velocity"] = self.df["order_imbalance"].rolling(5).mean()

        # Sustained imbalance — kitne time se ek side heavy hai
        self.df["imbalance_ma_10"] = self.df["order_imbalance"].rolling(10).mean()
        self.df["imbalance_std_10"]= self.df["order_imbalance"].rolling(10).std()

        # Extreme imbalance flag — +0.8 ya -0.8 se zyada = suspicious!
        self.df["extreme_imbalance"] = (
            self.df["order_imbalance"].abs() > 0.8
        ).astype(int)

        # Imbalance flip count — kitni baar buy/sell side badla
        self.df["imbalance_flip"] = (
            self.df["order_imbalance"] *
            self.df["order_imbalance"].shift(1) < 0
        ).astype(int)

        logger.info("✅ Imbalance features added")
        return self

    # --- 4. Spread Features ----------------------------------------------
    def add_spread_features(self):
        """Spread related features"""

        self.df["spread_ma_10"]   = self.df["spread"].rolling(10).mean()
        self.df["spread_std_10"]  = self.df["spread"].rolling(10).std()

        # Sudden spread widening — manipulation ka sign
        self.df["spread_spike"]   = (
            self.df["spread"] >
            (self.df["spread_ma_10"] + 2 * self.df["spread_std_10"])
        ).astype(int)

        self.df["spread_change"]  = self.df["spread"].diff()

        logger.info("✅ Spread features added")
        return self

    # --- 5. Manipulation Score ------------------------------------------
    def add_manipulation_score(self):
        """
        Synthetic manipulation score banate hain —
        Multiple suspicious signals ko combine karke
        0 = Normal, 1 = Possible Manipulation
        """

        # Har suspicious signal ko score dete hain
        score = pd.Series(0.0, index=self.df.index)

        # Large abnormal volume
        score += self.df["large_order_flag"] * 0.3

        # Extreme order imbalance
        score += self.df["extreme_imbalance"] * 0.3

        # Rapid imbalance flipping
        score += self.df["imbalance_flip"] * 0.2

        # Sudden spread spike
        score += self.df["spread_spike"] * 0.1

        # Abnormal price deviation
        score += (self.df["price_deviation"].abs() > 2).astype(int) * 0.1

        self.df["manipulation_score"] = score.round(2)

        # Binary label — 0.5 se zyada = manipulation suspected
        self.df["manipulation_label"] = (
            self.df["manipulation_score"] >= 0.3
        ).astype(int)

        manip_count  = self.df["manipulation_label"].sum()
        total        = len(self.df)
        logger.info(
            f"✅ Manipulation labels added | "
            f"Suspicious: {manip_count}/{total} "
            f"({manip_count/total*100:.1f}%)"
        )
        return self

    # --- 6. Price Direction Label ----------------------------------------
    def add_price_direction(self, horizon=5):
        """
        Price prediction ke liye label —
        Agle `horizon` snapshots mein price kahan jayegi?
        0 = Down, 1 = Stable, 2 = Up
        """
        future_price     = self.df["mid_price"].shift(-horizon)
        price_diff       = future_price - self.df["mid_price"]
        threshold        = self.df["price_std_10"] * 0.5

        conditions = [
            price_diff >  0,   # koi bhi upward move
            price_diff <= 0,   # koi bhi downward move
        ]
        choices = [1, 0]  # Up=1, Down=0

        self.df["price_direction"] = np.select(
            conditions, choices, default=0
        )

        # Last horizon rows ka label valid nahi hoga
        self.df.loc[self.df.index[-horizon:], "price_direction"] = -1

        up     = (self.df["price_direction"] == 2).sum()
        stable = (self.df["price_direction"] == 1).sum()
        down   = (self.df["price_direction"] == 0).sum()
        logger.info(f"✅ Price direction | Up:{up} Stable:{stable} Down:{down}")
        return self

    # --- 7. Build All Features --------------------------------------------
    def build(self, horizon=5):
        """Sab features ek saath banata hai"""
        logger.info("🔨 Building all features...")

        self \
            .add_price_features() \
            .add_volume_features() \
            .add_imbalance_features() \
            .add_spread_features() \
            .add_manipulation_score() \
            .add_price_direction(horizon=horizon)

        # NaN rows drop karo (rolling window ki wajah se)
        before = len(self.df)
        self.df = self.df.dropna().reset_index(drop=True)
        after  = len(self.df)
        logger.info(f"Dropped {before - after} NaN rows | Final: {after} rows")

        return self.df

    def save(self, path=None):
        """Processed data save karo"""
        if path is None:
            path = f"{Config.DATA_DIR}features_LOB_BTCUSDT.csv"
        self.df.to_csv(path, index=False)
        logger.info(f"💾 Features saved → {path}")
        return path


# --- Run -------------------------------------------------
if __name__ == "__main__":
    import glob

    # Latest CSV file automatically dhundega
    files = glob.glob(f"{Config.DATA_DIR}LOB_BTCUSDT_*.csv")
    if not files:
        print("❌ No data file found! Pehle collector run karo.")
        exit()

    latest = max(files, key=os.path.getctime)
    print(f"📂 Loading: {latest}")

    df  = pd.read_csv(latest)
    fb  = FeatureBuilder(df)
    out = fb.build(horizon=5)

    print(f"\n✅ Features built! Shape: {out.shape}")
    print(f"\n📊 New columns added:")
    print([c for c in out.columns if c not in df.columns])

    print(f"\n🚨 Manipulation Summary:")
    print(out["manipulation_label"].value_counts())

    print(f"\n📈 Price Direction Summary:")
    print(out["price_direction"].value_counts())

    fb.save()