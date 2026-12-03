# StockSense 📈
### AI-Powered Stock Forecasting & Market Analytics

StockSense is an end-to-end AI-powered stock forecasting and analytics platform that brings together historical market data, technical analysis, financial sentiment, model-based predictions, and evaluation metrics in an interactive dashboard.

Built as a hands-on machine-learning project, StockSense explores how multiple data signals and prediction approaches can be combined to analyse Indian equities across different forecast horizons. The application includes a Flask backend, machine-learning pipeline, prediction and evaluation services, and a browser-based dashboard.

> **Important:** StockSense is an educational and research project. Predictions are experimental and are not financial advice or investment recommendations.

---


## 📸 Dashboard Preview

### Dashboard
![Dashboard Overview](Screen%20shots/dashboard-overview.png)

*Main dashboard overview*

### Stock Selection
![Stock Selection](Screen%20shots/stock-selection.png)

*Company selection and market overview*

### Prediction Results
![Prediction Results](Screen%20shots/prediction-results.png)

*Multi-horizon prediction output*

### Historical Charts
![Historical Charts](Screen%20shots/price-history.png)

*Historical price and trend visualizations*

### Sentiment Analysis
![Sentiment Analysis](Screen%20shots/model-information.png)

*Financial sentiment information*

### Model Architecture
![Model Architecture](Screen%20shots/architecture.png)

---

## 🚀 Project Overview

StockSense is designed around a complete workflow:

1. Retrieve market data and historical prices.
2. Prepare data and generate model inputs.
3. Run the prediction pipeline.
4. Produce forecasts for multiple horizons.
5. Evaluate historical predictions using classification and regression metrics.
6. Present market data, forecasts, charts, and evaluation information through the dashboard.

The project brings together data engineering, machine learning, API development, evaluation, and frontend visualization in one application.

---

## ✨ Key Features

- **Multi-horizon forecasting:** Prediction views for 1-day, 5-day, 10-day, and 30-day horizons.
- **Market-data integration:** Historical and real-time price information through the data services.
- **Machine-learning pipeline:** Dedicated ML modules for data preparation, model development, training, evaluation, and orchestration.
- **Calibrated forecasts:** Forecasts are weighted by measured skill on held-out data, capped by volatility, and shown with a likely price range.
- **Financial sentiment (experimental):** A FinBERT news-sentiment module is included but not yet connected to training or predictions.
- **Prediction services:** Separate prediction and inference components to support the API and application flow.
- **Model evaluation:** Accuracy, MAPE and range coverage, each shown next to a simple baseline.
- **Caching:** Company-specific cache files to avoid repeatedly performing work when cached results are available.
- **Interactive dashboard:** Frontend for selecting companies and viewing market information, forecasts, charts, and metrics.
- **REST API:** Flask endpoints connect the frontend to the backend services.

---

## 🧠 System Architecture

```text
                   ┌──────────────────────────────┐
                   │       StockSense UI         │
                   │      frontend/index.html    │
                   └──────────────┬──────────────┘
                                  │ HTTP
                                  ▼
                   ┌──────────────────────────────┐
                   │        Flask API            │
                   │          app.py             │
                   └──────────────┬──────────────┘
                                  │
                ┌─────────────────┼─────────────────┐
                ▼                 ▼                 ▼
        ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
        │ Prediction   │  │ Data Service │  │ Evaluation   │
        │ API / Logic │  │              │  │ Service      │
        └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
               │                 │                 │
               ▼                 ▼                 ▼
        ┌────────────────────────────────────────────────┐
        │              ML / Data Pipeline               │
        │ Data preparation • Features • Models • Training│
        │ Evaluation • Orchestration • Sentiment         │
        └──────────────────────────┬─────────────────────┘
                                   │
                                   ▼
                      ┌────────────────────────┐
                      │ Market Data & Signals │
                      │ Historical / Live Data│
                      │ Technical Features    │
                      │ Financial Sentiment   │
                      └────────────────────────┘
```

*Architecture diagram is a high-level representation of the actual repository components.*

---

## 🔄 Prediction Workflow

```text
Market Data Retrieval
        │
        ▼
Data Preparation & Feature Engineering
        │
        ▼
Model Pipeline
        │
        ├── Model / Training Components
        ├── Sentiment Component
        ├── Prediction Components
        └── Ensemble / Stacking Components
        │
        ▼
Prediction Generation
        │
        ├── 1 Day
        ├── 5 Days
        ├── 10 Days
        └── 30 Days
        │
        ▼
Historical Evaluation
        │
        ├── Accuracy
        ├── Weighted F1
        ├── MAPE
        └── Confusion Matrix
        │
        ▼
Dashboard Visualization
```

---

## 🧩 Technical Components

The codebase is organized into separate components for API handling, machine-learning workflows, prediction, inference, data services, evaluation, and application configuration.

### Backend API
The Flask backend provides the application interface and routes requests to the relevant data, prediction, and evaluation components.

### Machine-Learning Pipeline
The `backend/ml/` modules contain the project's machine-learning workflow, including data pipeline, sentiment processing, model, training, evaluation, and orchestration components.

### Prediction & Inference
Prediction-related modules are separated from the training pipeline to support inference and application-level prediction requests.

### Ensemble / Stacking
The repository includes a stacking-related component (`gb_stacker.py`) used as part of the prediction development workflow.

### Evaluation
The evaluation service provides historical performance measurements for supported prediction horizons. Results should be interpreted in the context of the selected stock and evaluation period.

### Frontend
The frontend is a browser-based dashboard implemented in `frontend/index.html` and communicates with the backend API.

---

## 📊 Model Evaluation

StockSense judges itself honestly: every metric is measured on the most recent 15% of price history, which the model never sees during training or calibration, and is shown next to a simple baseline.

### How forecasts are made realistic

Daily stock moves are mostly noise, so a neural network can easily output a confident "+7% in a month" with no real skill behind it. StockSense guards against that:

1. **Scale-free inputs.** The model sees returns, ratios and oscillators, never raw prices, so today's prices are never "out of range" compared with the training years.
2. **Calibration on held-out data.** After training, each horizon's forecasts are compared with what actually happened on a validation period. The model only gets weight (at most 50%) where its correlation with real outcomes is statistically meaningful; otherwise the forecast falls back to a conservative long-run drift (capped at about 10% a year).
3. **Volatility cap.** No forecast can exceed 2 standard deviations of the stock's own volatility over that horizon.
4. **Likely range and probabilities.** Each forecast comes with a ±1σ price range (about 2 in 3 outcomes should land inside it) and up / neutral / down probabilities derived from the same forecast, so the price, trend and confidence never contradict each other.

### Results (test period, calibrated forecasts)

| Stock | Horizon | Trend accuracy | Baseline | MAPE | No-change MAPE | Outcomes inside range |
|---|---|---:|---:|---:|---:|---:|
| RELIANCE | 1 Day | 36.5% | 36.5% | 0.97% | 0.96% | 68% |
| RELIANCE | 5 Days | 38.3% | 38.3% | 2.22% | 2.20% | 68% |
| RELIANCE | 10 Days | 31.9% | 31.9% | 3.10% | 2.99% | 69% |
| RELIANCE | 30 Days | 31.0% | 31.0% | 5.73% | 5.36% | 61% |
| TCS | 30 Days | 34.0% | 34.0% | 9.16% | 8.79% | 59% |
| BAJFINANCE | 30 Days | 43.2% | 43.2% | 8.49% | 7.83% | 59% |

### Metrics

- **Trend accuracy:** share of up / neutral / down calls that matched what happened. The neutral band scales with the stock's volatility and the horizon.
- **Baseline:** accuracy of always predicting the most common class from the training period.
- **MAPE:** mean absolute percentage error of the forecast price. **No-change MAPE** is the error of simply predicting today's price.
- **Outcomes inside range:** share of actual prices that landed inside the ±1σ likely range (target about 68%).

### Interpreting the Results

The model does not beat the simple baselines on these stocks: on unseen data its raw forecasts are close to uncorrelated with real outcomes, so calibration mostly hands the forecast to the long-run trend. That is an honest result, not a bug: short-term stock prices are very hard to predict, and the dashboard says so instead of showing confident numbers. The likely ranges are well calibrated and are the most useful output.

Results depend on the stock and the test period, and are not a guarantee of future performance.

---

## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, PyTorch |
| Sentiment Analysis | FinBERT component (experimental, not yet used in forecasts) |
| Market Data | Yahoo Finance integration |
| Frontend | HTML, CSS, JavaScript |
| API | REST |
| Development | Git, Python virtual environment |

*The exact libraries and versions are listed in `backend/requirements.txt`.*

---

## 📁 Repository Structure

```text
StockSense/
│
├── backend/
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── predict.py
│   │
│   ├── logs/
│   │
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── bert_sentiment.py
│   │   ├── calibration.py
│   │   ├── data_pipeline.py
│   │   ├── data_pipeline_backup.py
│   │   ├── evaluator.py
│   │   ├── model.py
│   │   ├── orchestrator.py
│   │   └── trainer.py
│   │
│   ├── models/
│   │   └── [saved model artifacts]
│   │
│   ├── reports/
│   │   └── [evaluation reports]
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── data_service.py
│   │   ├── evaluation.py
│   │   └── inference.py
│   │
│   ├── app.py
│   ├── config.py
│   ├── gb_stacker.py
│   ├── main.py
│   ├── predictor.py
│   ├── preflight.py
│   ├── requirements.txt
│   ├── test_pipeline.py
│   └── train.py
│
├── frontend/
│   └── index.html
│
├── Screen shots/
│   └── [dashboard screenshots]
│
├── .gitignore
└── README.md
```

*This structure is based on the repository structure shown during development. Generated cache files, model artifacts, reports, and local environment files may vary.*

---

## 📈 Forecast Horizons

StockSense presents forecasts across multiple time horizons:

| Horizon | Intended View |
|---|---|
| 1D | Short-term movement |
| 5D | Near-term trend |
| 10D | Intermediate short-term trend |
| 30D | Longer forecast horizon |

The horizons are intended to provide different perspectives on predicted market movement. Longer horizons naturally involve greater uncertainty.

---

## 🔌 API

The backend exposes API endpoints for stock information, market data, historical prices, predictions, and evaluation.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend health check |
| `GET` | `/api/stocks` | Retrieve supported stocks |
| `GET` | `/api/realtime` | Retrieve real-time market information |
| `GET` | `/api/history` | Retrieve historical market data |
| `GET` | `/api/evaluate` | Retrieve historical evaluation metrics |
| `POST` | `/api/predict` | Generate prediction output |

### Example Requests

**Real-time market information**

```http
GET /api/realtime?company=RELIANCE
```

**Historical data**

```http
GET /api/history?company=RELIANCE
```

**Evaluation metrics**

```http
GET /api/evaluate?company=RELIANCE
```

**Prediction**

```http
POST /api/predict
Content-Type: application/json
```

```json
{
  "company": "RELIANCE"
}
```

*Response details can vary depending on data availability, model artifacts, and the selected company.*

---

## ⚙️ Setup & Installation

### Requirements

- Python 3.10 or a compatible version
- pip
- Git
- Internet connection for market/news data services

### 1. Clone the Repository

```bash
git clone https://github.com/parinmody30/StockSense.git
cd StockSense
```

### 2. Create a Virtual Environment

```bash
cd backend
python -m venv venv
```

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Models

Trained models are not stored in the repository. Train the stocks you want (about 1–2 minutes each on a laptop CPU):

```bash
python train.py RELIANCE TCS INFY
```

or every supported stock:

```bash
python train.py --all
```

Models are saved to `backend/models/`.

### 5. Run the Backend

```bash
python app.py
```

The backend is expected to run locally at:

```text
http://127.0.0.1:5000
```

### 6. Open the Dashboard

The backend serves the dashboard too. With `python app.py` running, open:

```text
http://127.0.0.1:5000/
```

---

## 🧪 Testing & Pipeline Utilities

The repository includes pipeline-related testing and preflight utilities:

- `train.py` — trains, calibrates and evaluates models for one or more stocks
- `test_pipeline.py` — pipeline testing utility
- `preflight.py` — preflight checks
- `main.py` — project entry point / pipeline utility
- `orchestrator.py` — ML workflow orchestration

These components support development, testing, and execution of the project's data and prediction workflow.

---

## 🔮 Future Development

Potential areas for further development include:

- Broader model benchmarking
- More comprehensive walk-forward evaluation
- Stronger baseline comparisons
- Additional explainability tools
- Improved sentiment data coverage
- Additional technical and fundamental signals
- Portfolio-level analysis
- Risk and volatility analysis
- Expanded stock coverage
- Cloud deployment and production monitoring
- Improved dashboard interaction and visual analytics

---

## ⚠️ Limitations

- Stock market movements are influenced by unpredictable events and external factors.
- Historical performance does not guarantee future results.
- Prediction performance may vary by company and forecast horizon.
- Sentiment data can be noisy, incomplete, or delayed.
- The evaluation results currently shown are specific to RELIANCE and the evaluated historical period.
- This is an experimental project and is not a production-grade investment system.

---

## 👨‍💻 Author

**Parin Mody**

B.Tech — Computer Science and Engineering (Data Science)

- GitHub: [@parinmody30](https://github.com/parinmody30)

---

## ⚖️ Disclaimer

StockSense is an educational and research project.

Nothing generated by StockSense should be interpreted as financial advice, investment recommendations, or a guarantee of future market performance. Always conduct independent research and consult a qualified financial professional before making financial decisions.
