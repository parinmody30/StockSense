import os
import torch

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

for directory in [MODEL_DIR, LOG_DIR, REPORT_DIR]:
    os.makedirs(directory, exist_ok=True)


# ── Device ────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Data ──────────────────────────────────────────────────────────────────
DATA_PERIOD = "7y"
SEQ_LEN = 60

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

TREND_THRESHOLD = 0.003

# Up/down/neutral labels: a move counts as "neutral" when it is smaller than
# TREND_BAND_K x (daily volatility) x sqrt(horizon).
TREND_BAND_K = 0.25

# Forecast realism: predicted returns are capped at
# MAX_SIGMA_MOVE x (daily volatility) x sqrt(horizon), and the displayed
# expected range is +/- RANGE_SIGMA x (daily volatility) x sqrt(horizon).
MAX_SIGMA_MOVE = 2.0
RANGE_SIGMA = 1.0


# ── Architecture ──────────────────────────────────────────────────────────
LSTM_HIDDEN = 64
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.30

ATTN_HEADS = 4

SENTIMENT_DIM = 6
MACRO_DIM = 8

# Retained for compatibility with any TCN-related modules
TCN_LAYERS = 5
TCN_CHANNELS = 128


# ── Training ──────────────────────────────────────────────────────────────
EPOCHS = 60
BATCH_SIZE = 64

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-3

GRAD_CLIP = 1.0
PATIENCE = 10

LABEL_SMOOTHING = 0.1

TREND_LOSS_WEIGHT = 0.55
PRICE_LOSS_WEIGHT = 0.45

USE_FOCAL_LOSS = False


# ── Augmentation ──────────────────────────────────────────────────────────
# Disabled until implemented and validated in the training pipeline
USE_MIXUP = False
MIXUP_ALPHA = 0.2

NOISE_STD = 0.0


# ── SWA ──────────────────────────────────────────────────────────────────
# Disabled because the current trainer does not implement SWA
USE_SWA = False
SWA_START = 60
SWA_LR = 1e-4


# ── Lookahead ────────────────────────────────────────────────────────────
# Disabled because the current trainer uses standard AdamW
USE_LOOKAHEAD = False
LOOKAHEAD_K = 5
LOOKAHEAD_ALPHA = 0.5


# ── Ensemble ──────────────────────────────────────────────────────────────
ENSEMBLE_FOLDS = 5

ENSEMBLE_WEIGHTS = [
    0.30,
    0.25,
    0.20,
    0.15,
    0.10,
]


# ── Gradient Boosting Meta-Learner ────────────────────────────────────────
# Disabled until stacking is properly implemented in the pipeline
USE_GB_STACKING = False

GB_N_ESTIMATORS = 300
GB_MAX_DEPTH = 4
GB_LEARNING_RATE = 0.0005
GB_SUBSAMPLE = 0.8
GB_COLSAMPLE = 0.8


# ── Sentiment ─────────────────────────────────────────────────────────────
FINBERT_MODEL = "ProsusAI/finbert"

FALLBACK_BERT = (
    "distilbert-base-uncased-finetuned-sst-2-english"
)

NEWS_LOOKBACK_DAYS = 7
MAX_HEADLINES = 50
SENTIMENT_DECAY = 0.85


# ── NIFTY 50 Tickers ────────────────────────────────────────────────────
NIFTY50_TICKERS = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "INFY": "INFY.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "SBIN": "SBIN.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "LT": "LT.NS",
    "AXISBANK": "AXISBANK.NS",
    "ASIANPAINT": "ASIANPAINT.NS",
    "MARUTI": "MARUTI.NS",
    "WIPRO": "WIPRO.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS",
    "NESTLEIND": "NESTLEIND.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "TITAN": "TITAN.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "ONGC": "ONGC.NS",
    "NTPC": "NTPC.NS",
    "POWERGRID": "POWERGRID.NS",
    "M&M": "M&M.NS",
    "TECHM": "TECHM.NS",
    "HCLTECH": "HCLTECH.NS",
    "BAJAJFINSV": "BAJAJFINSV.NS",
    "DRREDDY": "DRREDDY.NS",
    "CIPLA": "CIPLA.NS",
    "EICHERMOT": "EICHERMOT.NS",
    "COALINDIA": "COALINDIA.NS",
    "ADANIPORTS": "ADANIPORTS.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "JSWSTEEL": "JSWSTEEL.NS",
    "BPCL": "BPCL.NS",
    "INDUSINDBK": "INDUSINDBK.NS",
    "GRASIM": "GRASIM.NS",
    "HEROMOTOCO": "HEROMOTOCO.NS",
    "DIVISLAB": "DIVISLAB.NS",
    "BRITANNIA": "BRITANNIA.NS",
    "APOLLOHOSP": "APOLLOHOSP.NS",
    "TATACONSUM": "TATACONSUM.NS",
    "HINDALCO": "HINDALCO.NS",
    "UPL": "UPL.NS",
    "SBILIFE": "SBILIFE.NS",
    "HDFCLIFE": "HDFCLIFE.NS",
    "BAJAJ-AUTO": "BAJAJ-AUTO.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "ADANIENT": "ADANIENT.NS",
    "LTIM": "LTIM.NS",
}