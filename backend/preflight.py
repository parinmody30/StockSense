import torch
from ml.model import HybridStockModel

print("=" * 50)
print("NIFTYORACLE PREFLIGHT")
print("=" * 50)

model = HybridStockModel(10)

x = torch.randn(2, 90, 10)
sentiment = torch.zeros(2, 6)

with torch.no_grad():
    price_output, trend_output = model(x, sentiment)

print("Price output shape:", price_output.shape)
print("Trend output shape:", trend_output.shape)

assert price_output.shape == (2, 4), "Price output shape incorrect"
assert trend_output.shape == (2, 4, 3), "Trend output shape incorrect"

print("\nMODEL PREFLIGHT PASSED")
print("No stock data fetched.")
print("No training started.")