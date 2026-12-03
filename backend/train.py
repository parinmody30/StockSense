"""
Train StockSense models.

Usage (from the backend/ folder):
    python train.py RELIANCE            # train one stock
    python train.py RELIANCE TCS INFY   # train several
    python train.py --all               # train every supported stock

Trained models and scalers are written to backend/models/.
"""

import argparse
import sys
import time

from app import SUPPORTED_STOCKS
from ml.orchestrator import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Train StockSense models.")
    parser.add_argument("companies", nargs="*", help="NSE symbols, e.g. RELIANCE TCS")
    parser.add_argument("--all", action="store_true", help="Train every supported stock")
    args = parser.parse_args()

    companies = sorted(SUPPORTED_STOCKS) if args.all else [c.upper() for c in args.companies]
    if not companies:
        parser.error("give at least one company symbol, or --all")

    unknown = [c for c in companies if c not in SUPPORTED_STOCKS]
    if unknown:
        parser.error(f"unsupported symbol(s): {', '.join(unknown)}")

    failed = []
    for company in companies:
        start = time.time()
        print(f"\n{'#' * 60}\n# {company}\n{'#' * 60}")
        try:
            run_pipeline(company, mode="train")
            print(f"{company}: done in {time.time() - start:.0f}s")
        except Exception as exc:
            print(f"{company}: FAILED: {exc}")
            failed.append(company)

    if failed:
        print(f"\nFailed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
