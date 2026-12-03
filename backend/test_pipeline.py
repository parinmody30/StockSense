import numpy as np
from ml.data_pipeline import build_datasets, SEQ, FEATURES

print("=" * 60)
print("STOCKSENSE DATA PIPELINE TEST")
print("=" * 60)

result = build_datasets(
    company="RELIANCE",
    sentiment_series=None,
    return_latest=True
)

ds_train, ds_val, ds_test, scaler_X, scaler_y, latest_X, latest_sentiment, latest_close, latest_date = result

print("\n--- DATASET CHECK ---")
print("Train samples:", len(ds_train))
print("Validation samples:", len(ds_val))
print("Test samples:", len(ds_test))

print("\n--- LATEST FORECAST INPUT ---")
print("Latest sequence shape:", latest_X.shape)
print("Latest sentiment shape:", latest_sentiment.shape)
print("Latest closing price:", latest_close)
print("Latest date:", latest_date)

print("\n--- SAMPLE CHECK ---")
x, s, y_price, y_trend = ds_train[0]

print("X shape:", x.shape)
print("Sentiment shape:", s.shape)
print("Price targets shape:", y_price.shape)
print("Trend targets shape:", y_trend.shape)

print("\n--- VALIDATION ---")

assert len(ds_train) > 0
assert len(ds_val) > 0
assert len(ds_test) > 0

assert latest_X.shape == (1, SEQ, len(FEATURES))
assert latest_sentiment.shape == (1, 6)

assert x.shape == (SEQ, len(FEATURES))
assert s.shape == (6,)
assert y_price.shape == (4,)
assert y_trend.shape == (4,)

assert np.isfinite(latest_X.numpy()).all()
assert np.isfinite(latest_sentiment.numpy()).all()
assert np.isfinite(float(latest_close))

print("\nDATA PIPELINE TEST PASSED")
print("Data fetched and processed successfully.")
print("No model training was performed.")