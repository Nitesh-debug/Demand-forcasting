# Retail Demand Forecasting and Inventory Planning

End-to-end M5 forecasting project for Walmart store `CA_1`, category `FOODS`. It predicts each item's next 28-day demand and produces an inventory reorder recommendation.

## Measured results

The final holdout is `d_1914` to `d_1941` and was used once. Scope contains **1,437 items**, **2,708,745 item-day rows**, and no null sales, negative sales, or duplicate item-day rows.

| Model | MAE | RMSSE | WAPE | Bias |
|---|---:|---:|---:|---:|
| Seasonal naive | 1.748 | 2.243 | 77.4% | -1.9% |
| Moving average | 1.458 | 1.853 | 64.6% | -0.9% |
| Ridge | 1.417 | 1.756 | 62.8% | -2.3% |
| LightGBM MAE | **1.311** | 1.745 | **58.1%** | -22.5% |
| LightGBM Tweedie | 1.369 | **1.713** | 60.7% | **-2.8%** |

LightGBM MAE minimizes absolute error, while LightGBM Tweedie is the balanced business recommendation because its bias is much lower. Results are genuine outputs from `reports/metrics.csv`.

## What is included

- Leakage-safe lags: 1, 7, 14, 28, and 56 days; rolling demand; calendar, event, SNAP, and price features.
- Seasonal-naive and moving-average baselines, Ridge, LightGBM MAE, and LightGBM Tweedie.
- Three rolling-origin validation folds before the final holdout.
- MAE, RMSSE, WAPE, bias, event test, autocorrelation diagnostic, SHAP, MLflow, EDA, and data-quality checks.
- P50/P95 demand bands, 7-day lead-time reorder point, holding cost, and stockout cost.
- Streamlit dashboard and FastAPI model-serving API.

## Windows setup and run

### Data setup

Raw M5 files size/licensing reasons ki wajah se GitHub repository mein included nahi hain. Kaggle se M5 data download karke ye exact files yahan place karein:

```text
data/raw/calendar.csv
data/raw/sales_train_evaluation.csv
data/raw/sell_prices.csv
```

Raw data ko edit ya commit na karein. Pipeline `CA_1` store aur `FOODS` category ko automatically select karti hai.

```powershell
cd "D:\RETAIL-DEMAND-FORECASTING- AND-INVENTORY-PLANNING"
python -m pip install -r requirements.txt
python -m src.pipeline
python -m pytest -q
```

Start the API in Terminal 1:

```powershell
uvicorn app.api:app --reload
```

Open `http://127.0.0.1:8000/docs`.

Start the dashboard in Terminal 2:

```powershell
streamlit run app/dashboard.py
```

Run the pipeline once before opening the dashboard or API. Raw files in `data/raw/` are read-only.

## API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service and artifact health |
| `GET /model-info` | Model, horizon, scope, and feature metadata |
| `GET /forecast/{item_id}` | Next-day, 28-day, P95, and reorder-point output |
| `POST /batch-forecast` | Forecast several item IDs together |

## Assumptions and limitations

Future price equals the latest known price. Inventory assumes a 7-day lead time and 95% service level; holding cost is `0.10` and stockout cost is `2.00` in `config.yaml`. M5 has no live POS, current inventory, supplier, purchase-order, or real-time promotion feed, so this is a production-style prototype rather than a live retail deployment.

## Project structure

```text
data/raw/          Original M5 CSV files, never modified
data/processed/    Parquet features and saved models
src/pipeline.py    End-to-end training and reporting
src/analysis.py    Validation, EDA, inventory, and event analysis
src/quality.py     Data-quality profiling
app/dashboard.py   Streamlit business dashboard
app/api.py         FastAPI prediction service
reports/           Metrics, charts, SHAP, inventory, and validation outputs
tests/             Automated tests
PROJECT_GUIDE.md   Hinglish project and interview guide
output/pdf/        Hinglish interview handbook PDF
```

M5 data credit: Walmart M5 Forecasting competition data, Makridakis et al. AI coding tools were used to create this project.
