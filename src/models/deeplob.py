import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from loguru import logger
from config.settings import Config


# ─── 1. Dataset ─────────────────────────────────────────────
class PriceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─── 2. DeepLOB Model ───────────────────────────────────────
class DeepLOB(nn.Module):
    """
    DeepLOB — LOB based price direction predictor
    CNN  → local patterns extract karta hai
    LSTM → temporal dependencies capture karta hai
    Output: Down(0) / Stable(1) / Up(2)
    """

    def __init__(self, input_size, seq_len=30, num_classes=3):
        super(DeepLOB, self).__init__()

        # ── CNN Block ──────────────────────────────
        self.conv_block = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01),
            nn.BatchNorm1d(64),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
        )

        # ── LSTM Block ─────────────────────────────
        self.lstm = nn.LSTM(
            input_size  = 64,
            hidden_size = 64,
            num_layers  = 2,
            batch_first = True,
            dropout     = 0.3
        )

        # ── Output ────────────────────────────────
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)

        # Conv1d expects (batch, features, seq_len)
        x = x.permute(0, 2, 1)

        # CNN
        x = self.conv_block(x)

        # Back to (batch, seq_len, features)
        x = x.permute(0, 2, 1)

        # LSTM
        x, _ = self.lstm(x)
        x     = x[:, -1, :]   # last timestep

        # Output
        x = self.fc(x)
        return x

# ─── 3. Trainer ─────────────────────────────────────────────
class DeepLOBTrainer:

    def __init__(self):
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler  = StandardScaler()
        self.model   = None
        self.history = {"train_loss": [], "val_loss": [],
                        "train_acc":  [], "val_acc":  []}
        logger.info(f"DeepLOB Trainer | Device: {self.device}")

    def get_feature_cols(self, df):
        exclude = [
            "timestamp", "manipulation_label",
            "manipulation_score", "price_direction"
        ]
        return [c for c in df.columns if c not in exclude]

    def create_sequences(self, X, y, seq_len):
        Xs, ys = [], []
        for i in range(len(X) - seq_len):
            Xs.append(X[i:i + seq_len])
            ys.append(y[i + seq_len])
        return np.array(Xs), np.array(ys)

    def prepare_data(self, df, seq_len=30):
        logger.info("Preparing DeepLOB data...")

        feat_cols = self.get_feature_cols(df)
        X = df[feat_cols].values
        y = df["price_direction"].values

        # Normalize
        X = self.scaler.fit_transform(X)

        # Sequences
        X_seq, y_seq = self.create_sequences(X, y, seq_len)
        logger.info(f"Sequences: {X_seq.shape} | Labels: {y_seq.shape}")

        # Train/val split
        split   = int(len(X_seq) * Config.TRAIN_TEST_SPLIT)
        X_train = X_seq[:split]
        X_val   = X_seq[split:]
        y_train = y_seq[:split]
        y_val   = y_seq[split:]

        logger.info(f"Train: {len(X_train)} | Val: {len(X_val)}")

        # Class weights — 3 classes ke liye
        counts  = np.bincount(y_train)
        weights = 1.0 / (counts + 1e-9)
        weights = weights / weights.sum() * len(counts)
        self.class_weights = torch.tensor(
            weights, dtype=torch.float32
        ).to(self.device)
        logger.info(f"Class weights: {weights.round(2)}")

        # DataLoaders
        train_ds          = PriceDataset(X_train, y_train)
        val_ds            = PriceDataset(X_val,   y_val)
        self.train_loader = DataLoader(
            train_ds, batch_size=Config.BATCH_SIZE, shuffle=True
        )
        self.val_loader   = DataLoader(
            val_ds, batch_size=Config.BATCH_SIZE, shuffle=False
        )

        return X_seq.shape[2], seq_len

    def build_model(self, input_size, seq_len):
        self.model = DeepLOB(
            input_size  = input_size,
            seq_len     = seq_len,
            num_classes = 2
        ).to(self.device)

        total = sum(p.numel() for p in self.model.parameters())
        logger.info(f"DeepLOB built | Parameters: {total:,}")
        return self.model

    def train_epoch(self, criterion, optimizer):
        self.model.train()
        total_loss, correct, total = 0, 0, 0

        for X_batch, y_batch in self.train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss    = criterion(outputs, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds       = outputs.argmax(dim=1)
            correct    += (preds == y_batch).sum().item()
            total      += len(y_batch)

        return total_loss / len(self.train_loader), correct / total

    def val_epoch(self, criterion):
        self.model.eval()
        total_loss, correct, total = 0, 0, 0

        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                outputs    = self.model(X_batch)
                loss       = criterion(outputs, y_batch)
                total_loss += loss.item()
                preds       = outputs.argmax(dim=1)
                correct    += (preds == y_batch).sum().item()
                total      += len(y_batch)

        return total_loss / len(self.val_loader), correct / total

    def train(self, df, epochs=30, seq_len=30):
        input_size, seq_len = self.prepare_data(df, seq_len)
        self.build_model(input_size, seq_len)

        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr           = Config.LEARNING_RATE,
            weight_decay = 1e-4
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )

        best_val_acc = 0
        os.makedirs("src/models/saved", exist_ok=True)

        logger.info(f"Training started | Epochs: {epochs}")
        print(f"\n🚀 Training DeepLOB Price Predictor...")
        print(f"{'Epoch':>6} {'Train Loss':>12} {'Train Acc':>10} "
              f"{'Val Loss':>10} {'Val Acc':>10}")
        print("-" * 55)

        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = self.train_epoch(criterion, optimizer)
            vl_loss, vl_acc = self.val_epoch(criterion)
            scheduler.step(vl_loss)

            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(vl_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_acc"].append(vl_acc)

            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                torch.save(
                    self.model.state_dict(),
                    "src/models/saved/deeplob_best.pt"
                )

            if epoch % 5 == 0:
                print(f"{epoch:>6} {tr_loss:>12.4f} {tr_acc:>10.4f} "
                      f"{vl_loss:>10.4f} {vl_acc:>10.4f}")

        print(f"\n✅ Best Val Accuracy: {best_val_acc:.4f}")
        logger.info(f"Training complete | Best Val Acc: {best_val_acc:.4f}")

    def evaluate(self, df, seq_len=30):
        logger.info("Evaluating DeepLOB...")

        feat_cols = self.get_feature_cols(df)
        X = self.scaler.transform(df[feat_cols].values)
        y = df["price_direction"].values

        X_seq, y_seq = self.create_sequences(X, y, seq_len)
        split        = int(len(X_seq) * Config.TRAIN_TEST_SPLIT)
        X_val        = X_seq[split:]
        y_val        = y_seq[split:]

        self.model.load_state_dict(
            torch.load("src/models/saved/deeplob_best.pt",
                       map_location=self.device)
        )
        self.model.eval()

        all_preds = []
        with torch.no_grad():
            for i in range(0, len(X_val), Config.BATCH_SIZE):
                batch = torch.tensor(
                    X_val[i:i + Config.BATCH_SIZE],
                    dtype=torch.float32
                ).to(self.device)
                preds = self.model(batch).argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())

        print("\n📊 Classification Report:")
        print(classification_report(
            y_val, all_preds,
            target_names=["Down", "Up"]   # "Stable" hata do
        ))

        print("🔢 Confusion Matrix:")
        cm = confusion_matrix(y_val, all_preds)
        print(cm)


# ─── Run ────────────────────────────────────────────────────
if __name__ == "__main__":
    data_path = f"{Config.DATA_DIR}features_LOB_BTCUSDT.csv"
    print(f"📂 Loading: {data_path}")

    df = pd.read_csv(data_path)

    # Invalid rows hato
    df = df[df["price_direction"] != -1].reset_index(drop=True)
    print(f"✅ Data loaded | Shape: {df.shape}")

    trainer = DeepLOBTrainer()
    trainer.train(df, epochs=Config.EPOCHS, seq_len=Config.SEQUENCE_LENGTH)
    trainer.evaluate(df, seq_len=Config.SEQUENCE_LENGTH)