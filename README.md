# Bengaluru Real Estate Price Predictor & Explainable AI Advisor

An end-to-end Machine Learning, Explainable AI (SHAP), REST API, and Multi-Tool Gemini AI Agent platform built on cleaned Bengaluru real estate data (255 localities, 10,000+ listings).

## Architecture
- **ML Pipeline (`train_bengaluru.py`):** Data cleaning, domain outlier removal, `scikit-learn` `ColumnTransformer` + `Pipeline`, 5-fold CV benchmarking (Ridge vs. Random Forest vs. XGBoost), and 10th/90th percentile quantile models for an 80% price confidence interval.
- **Database (`setup_db.py`):** Indexed SQLite database (`bengaluru_real_estate.db`) storing cleaned listings for comparable-property lookups and automatic prediction logging.
- **Backend (`api.py`):** FastAPI server exposing `/predict` (with real-time SHAP attributions), `/comps`, `/locations`, `/market-summary`, `/metrics`, and `/history`.
- **Frontend & AI Agent (`ui.py`):** 3-tab Streamlit dashboard with a SHAP waterfall chart, Plotly market analytics, and a Gemini AI Advisor chaining 3 live tools (ML+SHAP predictor, SQLite comps lookup, and Indian EMI + Karnataka stamp duty calculator).

## Run Locally
```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1 | Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python train_bengaluru.py
python setup_db.py

# Terminal 1
uvicorn api:app --reload

# Terminal 2
python -m streamlit run ui.py