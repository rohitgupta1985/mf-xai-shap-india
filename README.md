# XAI for Mutual Fund Performance Prediction (LJMU MSc AI/ML)

SHAP-based interpretability study on AMFI NAV data: 50 Direct-Growth schemes (17 Equity, 17 Debt, 16 Hybrid),
15 Jun 2023 - 12 Jun 2026, collected from mfapi.in.

## Setup (Windows, VS Code)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Open a notebook, select the `.venv` kernel, Run All. Run the notebooks in order.

## Pipeline
| Step | File | Runtime (CPU) | Main outputs |
|---|---|---|---|
| Data collection | `collect_nav_data.py` | 5-15 min | `data/mutual_fund_nav_data_v2.csv`, `data/scheme_selection_log.csv` |
| 1. EDA | `notebooks/01_eda.ipynb` | < 1 min | dataset tables, `fig4_*` EDA figures |
| 2. Tree models | `notebooks/02_features_and_tree_models.ipynb` | ~5 min | RF / XGBoost / LightGBM, baselines, DM tests |
| 3. Deep learning | `notebooks/03_deep_learning_models.ipynb` | ~20-30 min | LSTM / iTransformer, five-model comparison |
| 3b. Cross-fund iTransformer | `notebooks/03b_itransformer_cross_fund.ipynb` | ~5-10 min | proposal-style iTransformer (schemes as tokens), seven-model comparison, peer-influence SHAP |
| 4. SHAP | `notebooks/04_shap_explainability.ipynb` | ~5 min | global / local / stability SHAP, investor explanations |

Shared code in `src/`: `features.py` (features, targets, split), `evaluation.py` (metrics, Diebold-Mariano),
`dl.py` (LSTM, per-fund iTransformer, training loop), `itransformer_ms.py` (cross-fund iTransformer), `plotstyle.py` (figure style).

## Targets (20 trading days ahead)
* `target_vol` - forward realised volatility, annualised % (main target)
* `target_ret` - forward return, % (secondary target)

## Folders
`results/` tables (CSV; `table4_*` -> Chapter 4, `table5_*` -> Chapter 5) · `figures/` PNG, 300 dpi ·
`models/` trained models (not in git; recreated by the notebooks)
