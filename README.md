# Retail Sales Intelligence & Demand Forecasting Dashboard

> End-to-end retail analytics solution for FMCG sales and inventory planning.

## Project Overview

This project builds a complete data analytics pipeline for a retail FMCG business, covering:
- **Data generation/ingestion** of ~50k sales, inventory, and promotion records
- **Data processing pipeline** — cleaning, transformation, normalization
- **KPI analysis** — revenue trends, regional performance, product rankings, promotion profitability
- **Time-series demand forecasting** — predicting demand and identifying stock-out risks
- **Dashboard-ready exports** — CSV files formatted for Power BI visualization

## Tech Stack

- **Python** (pandas, numpy, scikit-learn, matplotlib, seaborn)
- **Power BI** (for interactive dashboard — see `/output/` for data exports)

## Project Structure

```
retail_project/
├── data/
│   ├── raw_sales_data.csv           # Raw generated/downloaded data
│   ├── processed_sales_data.csv     # Cleaned & enriched data
│   ├── dim_products.csv             # Normalized products dimension
│   ├── dim_stores.csv               # Normalized stores dimension
│   ├── dim_dates.csv                # Normalized dates dimension
│   ├── dim_promotions.csv           # Normalized promotions dimension
│   └── fact_sales.csv               # Normalized sales fact table
├── output/
│   ├── 01_revenue_trends.png
│   ├── 02_regional_performance.png
│   ├── 03_product_rankings.png
│   ├── 04_promotion_analysis.png
│   ├── 05_stockout_risk.png
│   ├── 06_demand_forecast.png
│   ├── 07_feature_importance.png
│   ├── dashboard_*.csv              # Power BI data sources
│   └── model_comparison.csv
├── 01_generate_dataset.py           # Synthetic data generator
├── 02_data_pipeline.py              # Cleaning & normalization
├── 03_kpi_analysis.py               # KPI calculations & charts
├── 04_demand_forecasting.py         # ML forecasting model
└── README.md
```

## How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn

# 2. Generate synthetic dataset (or use a Kaggle dataset)
python 01_generate_dataset.py

# 3. Run data pipeline
python 02_data_pipeline.py

# 4. Generate KPI analysis & charts
python 03_kpi_analysis.py

# 5. Build forecasting model
python 04_demand_forecasting.py
```

## Recommended Kaggle Datasets

Instead of synthetic data, you can use these real-world datasets:

| Dataset | Link | Why it fits |
|---------|------|-------------|
| FMCG Sales Demand Forecasting | [kaggle.com/datasets/krishanukalita/fmcg-sales-demand-forecasting-and-optimization](https://www.kaggle.com/datasets/krishanukalita/fmcg-sales-demand-forecasting-and-optimization) | FMCG-specific, includes demand data |
| Retail Store Inventory Forecasting | [kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset](https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset) | Inventory + sales + forecasting focus |
| Sales and Inventory Dataset | [kaggle.com/datasets/yukisim/sales-and-inventory-dataset](https://www.kaggle.com/datasets/yukisim/sales-and-inventory-dataset) | Combined sales + inventory data |
| Retail Supply Chain Sales | [kaggle.com/datasets/shandeep777/retail-supply-chain-sales-dataset](https://www.kaggle.com/datasets/shandeep777/retail-supply-chain-sales-dataset) | Supply chain + regional data |

To use a Kaggle dataset, download the CSV and place it in `data/raw_sales_data.csv`, then adjust column names in `02_data_pipeline.py` as needed.

## Key Metrics & KPIs

- Revenue trends (monthly, quarterly)
- Month-over-month growth rates
- Regional performance comparison
- Product rankings by revenue, profit, margin
- Promotion ROI and profitability
- Stockout risk scores and restocking prioritization
- Demand forecast accuracy (MAE, RMSE, R², MAPE)
- Discount optimization recommendations
