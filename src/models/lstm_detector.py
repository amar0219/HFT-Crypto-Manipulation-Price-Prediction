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

# --- 1. Dataset Class -------------------------------------
class LOBDataset(Dataset):
    """PyTorch Dataset — LSTM ke liye sequences banata hai"""

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# --- 2. LSTM Model -------------------------------------
class LSTMDetector(nn.Module):
    """
    Manipulation Detection ke liye LSTM Model
    Input  : (batch, seq_len, features)
    Output : (batch, 2) → Normal ya Manipulation
    """

    def __init__(self, input_size, hidden_size=64, num_layers=2,
                 dropout=0.3, num_classes=2):
        super(LSTMDetector, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0
        )

        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(hidden_size)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Fully connected output layer
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)

        # Last timestep ka output lo
        out = lstm_out[:, -1, :]

        # Batch norm + dropout
        out = self.batch_norm(out)
        out = self.dropout(out)

        # Classification
        out = self.fc(out)
        return out


# --- 3. Trainer Class -------------------------------------
class LSTMTrainer:

    def __init__(self):
        self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler  = StandardScaler()
        self.model   = None
        self.history = {"train_loss": [], "val_loss": [],
                        "train_acc":  [], "val_acc":  []}
        logger.info(f"Device: {self.device}")

    # ── Feature columns select karo ──
    def get_feature_cols(self, df):
        exclude = [
            "timestamp", "manipulation_label",
            "manipulation_score", "price_direction"
        ]
        return [c for c in df.columns if c not in exclude]

    # ── Sequences banao LSTM ke liye ──
    def create_sequences(self, X, y, seq_len):
        """
        LSTM ko sequence chahiye —
        [t-49, t-48, ... t-1, t] → predict t ka label
        """
        Xs, ys = [], []
        for i in range(len(X) - seq_len):
            Xs.append(X[i:i + seq_len])
            ys.append(y[i + seq_len])
        return np.array(Xs), np.array(ys)

    # ── Data prepare karo ──
    def prepare_data(self, df, seq_len=50):
        logger.info("Preparing data...")

        # Features aur labels
        feat_cols = self.get_feature_cols(df)
        X = df[feat_cols].values
        y = df["manipulation_label"].values

        # Normalize
        X = self.scaler.fit_transform(X)

        # Sequences
        X_seq, y_seq = self.create_sequences(X, y, seq_len)
        logger.info(f"Sequences: {X_seq.shape} | Labels: {y_seq.shape}")

        # Train/val split
        split     = int(len(X_seq) * Config.TRAIN_TEST_SPLIT)
        X_train   = X_seq[:split]
        X_val     = X_seq[split:]
        y_train   = y_seq[:split]
        y_val     = y_seq[split:]

        logger.info(f"Train: {len(X_train)} | Val: {len(X_val)}")

        # Class imbalance handle karo — SMOTE style oversampling
        pos   = y_train.sum()
        neg   = len(y_train) - pos
        ratio = neg / (pos + 1e-9)

        # Manipulation samples oversample karo
        manip_idx    = np.where(y_train == 1)[0]
        oversample   = np.random.choice(
            manip_idx,
            size = int(neg * 0.4),  # 40% tak manipulation samples badhao
            replace = True
        )
        X_train = np.concatenate([X_train, X_train[oversample]])
        y_train = np.concatenate([y_train, y_train[oversample]])

        # Shuffle karo
        shuffle_idx = np.random.permutation(len(X_train))
        X_train     = X_train[shuffle_idx]
        y_train     = y_train[shuffle_idx]

        self.class_weights = torch.tensor(
            [1.0, ratio * 0.5], dtype=torch.float32
        ).to(self.device)
        logger.info(
            f"After oversampling | Train: {len(X_train)} | "
            f"Manip samples: {y_train.sum()} | "
            f"Class weights: [1.0, {ratio*0.5:.2f}]"
        )

        # DataLoaders
        train_ds          = LOBDataset(X_train, y_train)
        val_ds            = LOBDataset(X_val,   y_val)
        self.train_loader = DataLoader(
            train_ds, batch_size=Config.BATCH_SIZE, shuffle=True
        )
        self.val_loader   = DataLoader(
            val_ds, batch_size=Config.BATCH_SIZE, shuffle=False
        )

        return X_seq.shape[2]  # input_size return karo

    # ── Model banao ──
    def build_model(self, input_size):
        self.model = LSTMDetector(
            input_size  = input_size,
            hidden_size = 128,
            num_layers  = 2,
            dropout     = 0.5
        ).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model built | Parameters: {total_params:,}")
        return self.model

    # ── Training loop ──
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

            # Gradient clipping
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            preds       = outputs.argmax(dim=1)
            correct    += (preds == y_batch).sum().item()
            total      += len(y_batch)

        return total_loss / len(self.train_loader), correct / total

    # --- Validation loop ---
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

    # --- Full training ----
    def train(self, df, epochs=50, seq_len=50):
        # Data prepare
        input_size = self.prepare_data(df, seq_len)

        # Model
        self.build_model(input_size)

        # Loss + Optimizer
        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )

        # Training loop
        best_val_acc = 0
        os.makedirs("src/models/saved", exist_ok=True)

        logger.info(f"Training started | Epochs: {epochs}")
        print(f"\n🚀 Training LSTM Detector...")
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

            # Best model save karo
            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                torch.save(
                    self.model.state_dict(),
                    "src/models/saved/lstm_detector_best.pt"
                )

            if epoch % 5 == 0:
                print(f"{epoch:>6} {tr_loss:>12.4f} {tr_acc:>10.4f} "
                      f"{vl_loss:>10.4f} {vl_acc:>10.4f}")

        print(f"\n✅ Best Val Accuracy: {best_val_acc:.4f}")
        logger.info(f"Training complete | Best Val Acc: {best_val_acc:.4f}")

    # --- Evaluation ----
    def evaluate(self, df, seq_len=50):
        logger.info("Evaluating model...")

        feat_cols = self.get_feature_cols(df)
        X = self.scaler.transform(df[feat_cols].values)
        y = df["manipulation_label"].values

        X_seq, y_seq = self.create_sequences(X, y, seq_len)
        split        = int(len(X_seq) * Config.TRAIN_TEST_SPLIT)
        X_val        = X_seq[split:]
        y_val        = y_seq[split:]

        # Load best model
        self.model.load_state_dict(
            torch.load("src/models/saved/lstm_detector_best.pt",
                       map_location=self.device)
        )
        self.model.eval()

        all_preds = []
        with torch.no_grad():
            for i in range(0, len(X_val), Config.BATCH_SIZE):
                batch = torch.tensor(
                    X_val[i:i+Config.BATCH_SIZE],
                    dtype=torch.float32
                ).to(self.device)
                preds = self.model(batch).argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())

        print("\n📊 Classification Report:")
        print(classification_report(
            y_val, all_preds,
            target_names=["Normal", "Manipulation"]
        ))

        print("🔢 Confusion Matrix:")
        print(confusion_matrix(y_val, all_preds))


# ----- Run ----------------------------------------------
if __name__ == "__main__":
    # Features load karo
    data_path = f"{Config.DATA_DIR}features_LOB_BTCUSDT.csv"
    print(f"📂 Loading: {data_path}")
    df = pd.read_csv(data_path)

    # Invalid price direction rows hata do
    df = df[df["price_direction"] != -1].reset_index(drop=True)
    print(f"✅ Data loaded | Shape: {df.shape}")

    # Train
    trainer = LSTMTrainer()
    trainer.train(df, epochs=Config.EPOCHS, seq_len=Config.SEQUENCE_LENGTH)

    # Evaluate
    trainer.evaluate(df, seq_len=Config.SEQUENCE_LENGTH)