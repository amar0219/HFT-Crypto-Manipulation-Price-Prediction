from dotenv import load_dotenv
import os

load_dotenv()

class Config:
    SYMBOL              = os.getenv("SYMBOL", "BTCUSDT")
    LOB_LEVELS          = int(os.getenv("LOB_LEVELS", 20))
    INTERVAL            = float(os.getenv("COLLECTION_INTERVAL", 0.5))
    DATA_DIR            = os.getenv("DATA_DIR", "data/")
    LOG_DIR             = os.getenv("LOG_DIR", "logs/")
    MODEL_DIR           = "src/models/saved/"
    SEQUENCE_LENGTH     = 30
    TRAIN_TEST_SPLIT    = 0.8
    BATCH_SIZE          = 64
    EPOCHS              = 30
    LEARNING_RATE       = 0.0005