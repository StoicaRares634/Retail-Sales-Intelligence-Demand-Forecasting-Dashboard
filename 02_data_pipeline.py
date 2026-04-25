"""
=============================================================================
02 - Data Processing Pipeline
=============================================================================
Cleans, transforms, normalizes, and validates the raw sales data.
Covers CV bullet points:
  • Data processing pipelines to clean, transform, normalize ~50k records
  • Data normalization for consistent structure across heterogeneous sources
=============================================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load Raw Data ───────────────────────────────────────────────────────
print("=" * 70)
print("STEP 1: Loading raw data")
print("=" * 70)

df = pd.read_csv('data/raw_sales_data.csv')
print(f"Raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# ── 2. Data Quality Assessment ────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("STEP 2: Data quality assessment")
print("=" * 70)

print(f"\nMissing values:")
missing = df.isnull().sum()
print(missing[missing > 0])

print(f"\nDuplicate rows: {df.duplicated().sum()}")
print(f"Duplicate transaction IDs: {df['transaction_id'].duplicated().sum()}")

# Check inconsistencies
print(f"\nUnique regions (before cleaning): {df['region'].unique()}")
print(f"Products with trailing spaces: {df['product_name'].str.endswith(' ').sum()}")

# ── 3. Data Cleaning ──────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("STEP 3: Cleaning data")
print("=" * 70)

initial_rows = len(df)

# 3a. Remove exact duplicates
df = df.drop_duplicates()
print(f"Removed {initial_rows - len(df)} duplicate rows")

# 3b. Remove duplicate transaction IDs (keep first)
dup_txn = df['transaction_id'].duplicated(keep='first')
df = df[~dup_txn].copy()
print(f"Removed {dup_txn.sum()} duplicate transaction IDs")

# 3c. Standardize text fields
df['region'] = df['region'].str.strip().str.title()
df['product_name'] = df['product_name'].str.strip()
df['category'] = df['category'].str.strip().str.title()
df['promotion_type'] = df['promotion_type'].fillna('None').str.strip()
df['day_of_week'] = df['day_of_week'].str.strip().str.title()
print("Standardized text casing and whitespace")

# 3d. Handle missing values
# stock_on_hand: impute with median per product
stock_missing = df['stock_on_hand'].isnull().sum()
df['stock_on_hand'] = df.groupby('product_name')['stock_on_hand'].transform(
    lambda x: x.fillna(x.median())
)
# any remaining NaN
df['stock_on_hand'] = df['stock_on_hand'].fillna(df['stock_on_hand'].median())
print(f"Imputed {stock_missing} missing stock_on_hand values (median by product)")

# 3e. Data type corrections
df['date'] = pd.to_datetime(df['date'])
df['stock_on_hand'] = df['stock_on_hand'].astype(int)
df['quantity_sold'] = df['quantity_sold'].astype(int)
df['stockout_flag'] = df['stockout_flag'].astype(int)
print("Corrected data types")

# 3f. Validate numeric ranges
invalid_qty = (df['quantity_sold'] <= 0).sum()
invalid_rev = (df['revenue'] < 0).sum()
invalid_price = (df['actual_price'] <= 0).sum()
df = df[df['quantity_sold'] > 0]
df = df[df['revenue'] >= 0]
df = df[df['actual_price'] > 0]
print(f"Removed {invalid_qty + invalid_rev + invalid_price} invalid numeric records")

print(f"\nCleaned dataset: {df.shape[0]} rows")

# ── 4. Feature Engineering ────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("STEP 4: Feature engineering")
print("=" * 70)

# Temporal features
df['year']    = df['date'].dt.year
df['month']   = df['date'].dt.month
df['quarter'] = df['date'].dt.quarter
df['week']    = df['date'].dt.isocalendar().week.astype(int)
df['day']     = df['date'].dt.day
df['is_weekend'] = df['date'].dt.weekday.ge(5).astype(int)

# Year-Month key for time series
df['year_month'] = df['date'].dt.to_period('M').astype(str)

# Profit margin
df['profit_margin_pct'] = ((df['profit'] / df['revenue']) * 100).round(2)

# Stock adequacy
df['stock_after_sale'] = (df['stock_on_hand'] - df['quantity_sold']).clip(lower=0)
df['needs_reorder']    = (df['stock_after_sale'] <= df['reorder_point']).astype(int)

# Promotion flag (binary)
df['has_promotion'] = (df['promotion_type'] != 'None').astype(int)

# Revenue per unit
df['revenue_per_unit'] = (df['revenue'] / df['quantity_sold']).round(2)

print(f"Added {8} new features")
print(f"New columns: year, month, quarter, week, is_weekend, year_month, "
      f"profit_margin_pct, stock_after_sale, needs_reorder, has_promotion, revenue_per_unit")

# ── 5. Data Normalization ─────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("STEP 5: Data normalization (creating normalized tables)")
print("=" * 70)

# 5a. Products dimension table
products_dim = df[['product_name', 'category', 'unit_price', 'unit_cost']].drop_duplicates()
products_dim = products_dim.reset_index(drop=True)
products_dim.index.name = 'product_id'
products_dim = products_dim.reset_index()
print(f"Products dimension: {len(products_dim)} unique products")

# 5b. Stores dimension table
stores_dim = df[['store_id', 'region']].drop_duplicates().reset_index(drop=True)
stores_dim.index.name = 'store_key'
stores_dim = stores_dim.reset_index()
print(f"Stores dimension: {len(stores_dim)} unique stores")

# 5c. Date dimension table
dates_dim = df[['date', 'year', 'month', 'quarter', 'week', 'day',
                'day_of_week', 'is_weekend']].drop_duplicates().reset_index(drop=True)
dates_dim = dates_dim.sort_values('date').reset_index(drop=True)
print(f"Dates dimension: {len(dates_dim)} unique dates")

# 5d. Promotions dimension table
promo_dim = pd.DataFrame({
    'promotion_type': df['promotion_type'].unique()
})
promo_dim['promo_id'] = range(len(promo_dim))
print(f"Promotions dimension: {len(promo_dim)} promotion types")

# 5e. Sales fact table (normalized)
sales_fact = df[[
    'transaction_id', 'date', 'store_id', 'product_name',
    'promotion_type', 'quantity_sold', 'actual_price', 'revenue',
    'total_cost', 'profit', 'discount_pct', 'stock_on_hand',
    'reorder_point', 'stockout_flag'
]].copy()
print(f"Sales fact table: {len(sales_fact)} records")

# ── 6. Save Processed Data ────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("STEP 6: Saving processed data")
print("=" * 70)

# Full processed dataset
df.to_csv('data/processed_sales_data.csv', index=False)
print("Saved: data/processed_sales_data.csv")

# Normalized tables
products_dim.to_csv('data/dim_products.csv', index=False)
stores_dim.to_csv('data/dim_stores.csv', index=False)
dates_dim.to_csv('data/dim_dates.csv', index=False)
promo_dim.to_csv('data/dim_promotions.csv', index=False)
sales_fact.to_csv('data/fact_sales.csv', index=False)
print("Saved normalized dimension and fact tables")

# ── 7. Summary Statistics ─────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("PIPELINE SUMMARY")
print("=" * 70)
print(f"Final record count:     {len(df):,}")
print(f"Date range:             {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Regions:                {sorted(df['region'].unique())}")
print(f"Stores:                 {df['store_id'].nunique()}")
print(f"Product categories:     {df['category'].nunique()}")
print(f"Products:               {df['product_name'].nunique()}")
print(f"Total revenue:          ${df['revenue'].sum():,.2f}")
print(f"Total profit:           ${df['profit'].sum():,.2f}")
print(f"Avg profit margin:      {df['profit_margin_pct'].mean():.1f}%")
print(f"Stockout incidents:     {df['stockout_flag'].sum():,} ({df['stockout_flag'].mean()*100:.1f}%)")
print(f"Promoted transactions:  {df['has_promotion'].sum():,} ({df['has_promotion'].mean()*100:.1f}%)")
