"""
=============================================================================
01 - Synthetic FMCG Retail Dataset Generator
=============================================================================
Generates ~50k sales records with inventory and promotion data across
multiple regions, stores, and product categories.

You can SKIP this script if you download a real Kaggle dataset instead.
Recommended Kaggle datasets:
  • "Retail Store Inventory Forecasting Dataset" by anirudhchauhan
  • "FMCG Sales Demand Forecasting and Optimization" by krishanukalita
  • "Sales and Inventory Dataset" by yukisim
=============================================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

# ── Configuration ──────────────────────────────────────────────────────────
NUM_RECORDS = 50000
DATE_START  = datetime(2022, 1, 1)
DATE_END    = datetime(2024, 6, 30)

REGIONS = ['North', 'South', 'East', 'West', 'Central']
STORES  = {
    'North':   [f'N-{i}' for i in range(1, 6)],
    'South':   [f'S-{i}' for i in range(1, 6)],
    'East':    [f'E-{i}' for i in range(1, 5)],
    'West':    [f'W-{i}' for i in range(1, 5)],
    'Central': [f'C-{i}' for i in range(1, 4)],
}

CATEGORIES = {
    'Beverages':       ['Cola 500ml', 'Orange Juice 1L', 'Water 1.5L', 'Energy Drink 250ml', 'Iced Tea 500ml'],
    'Snacks':          ['Potato Chips 150g', 'Chocolate Bar 50g', 'Cookies Pack 200g', 'Nuts Mix 100g', 'Crackers 250g'],
    'Dairy':           ['Whole Milk 1L', 'Yogurt 500g', 'Cheese Slice 200g', 'Butter 250g', 'Cream 200ml'],
    'Personal Care':   ['Shampoo 400ml', 'Soap Bar 100g', 'Toothpaste 100g', 'Deodorant 150ml', 'Hand Cream 75ml'],
    'Household':       ['Detergent 1kg', 'Dish Soap 500ml', 'Sponge Pack', 'Trash Bags 20pk', 'Air Freshener'],
}

BASE_PRICES = {}
for cat, products in CATEGORIES.items():
    for prod in products:
        if cat == 'Beverages':
            BASE_PRICES[prod] = round(np.random.uniform(1.5, 5.0), 2)
        elif cat == 'Snacks':
            BASE_PRICES[prod] = round(np.random.uniform(1.0, 4.5), 2)
        elif cat == 'Dairy':
            BASE_PRICES[prod] = round(np.random.uniform(1.5, 6.0), 2)
        elif cat == 'Personal Care':
            BASE_PRICES[prod] = round(np.random.uniform(3.0, 12.0), 2)
        else:
            BASE_PRICES[prod] = round(np.random.uniform(2.0, 10.0), 2)

PROMOTION_TYPES = ['None', 'Buy1Get1', 'Discount10', 'Discount20', 'Discount30', 'Bundle', 'Loyalty']

# ── Generate records ───────────────────────────────────────────────────────
print("Generating dataset...")

all_products = [(cat, prod) for cat, prods in CATEGORIES.items() for prod in prods]
date_range   = (DATE_END - DATE_START).days

records = []
for i in range(NUM_RECORDS):
    # Date with seasonality bias
    day_offset = np.random.randint(0, date_range)
    date = DATE_START + timedelta(days=day_offset)
    
    # Region & store
    region = np.random.choice(REGIONS, p=[0.25, 0.20, 0.20, 0.20, 0.15])
    store  = np.random.choice(STORES[region])
    
    # Product
    cat, product = all_products[np.random.randint(len(all_products))]
    
    # Seasonality multiplier
    month = date.month
    if cat == 'Beverages':
        seasonal = 1.0 + 0.4 * np.sin((month - 3) * np.pi / 6)  # peak summer
    elif cat == 'Dairy':
        seasonal = 1.0 + 0.2 * np.sin((month - 1) * np.pi / 6)
    elif cat == 'Snacks':
        seasonal = 1.0 + 0.3 * np.sin((month - 6) * np.pi / 6)  # peak winter/holidays
    else:
        seasonal = 1.0 + 0.1 * np.sin((month - 4) * np.pi / 6)
    
    # Weekend boost
    dow = date.weekday()
    weekend_mult = 1.3 if dow >= 5 else 1.0
    
    # Promotion
    promo_prob = 0.25 if month in [11, 12, 6, 7] else 0.12
    if np.random.random() < promo_prob:
        promotion = np.random.choice(PROMOTION_TYPES[1:])  # exclude 'None'
    else:
        promotion = 'None'
    
    # Quantity sold
    base_qty = np.random.poisson(lam=15)
    qty_sold = max(1, int(base_qty * seasonal * weekend_mult))
    
    # Promo boosts quantity
    promo_boost = {'None': 1.0, 'Buy1Get1': 1.8, 'Discount10': 1.15,
                   'Discount20': 1.3, 'Discount30': 1.5, 'Bundle': 1.4, 'Loyalty': 1.1}
    qty_sold = int(qty_sold * promo_boost[promotion])
    
    # Price
    unit_price = BASE_PRICES[product]
    discount_map = {'None': 0, 'Buy1Get1': 0.0, 'Discount10': 0.10,
                    'Discount20': 0.20, 'Discount30': 0.30, 'Bundle': 0.15, 'Loyalty': 0.05}
    actual_price = round(unit_price * (1 - discount_map[promotion]), 2)
    
    revenue = round(qty_sold * actual_price, 2)
    
    # Cost & profit
    cost_ratio = np.random.uniform(0.45, 0.70)
    unit_cost = round(unit_price * cost_ratio, 2)
    total_cost = round(qty_sold * unit_cost, 2)
    profit = round(revenue - total_cost, 2)
    
    # Inventory
    stock_on_hand = max(0, int(np.random.normal(100, 40)))
    reorder_point = int(np.random.uniform(15, 40))
    stock_after_sale = max(0, stock_on_hand - qty_sold)
    stockout_flag = 1 if stock_after_sale <= 0 else 0
    
    # Some messy data for cleaning practice (5% missing, duplicates, inconsistencies)
    if np.random.random() < 0.03:
        region = region.lower()  # inconsistent casing
    if np.random.random() < 0.02:
        product = product + ' '  # trailing spaces
    
    record = {
        'transaction_id': f'TXN-{i+1:06d}',
        'date': date.strftime('%Y-%m-%d'),
        'region': region,
        'store_id': store,
        'category': cat,
        'product_name': product,
        'unit_price': unit_price,
        'discount_pct': discount_map[promotion] * 100,
        'actual_price': actual_price,
        'quantity_sold': qty_sold,
        'revenue': revenue,
        'unit_cost': unit_cost,
        'total_cost': total_cost,
        'profit': profit,
        'promotion_type': promotion,
        'stock_on_hand': stock_on_hand if np.random.random() > 0.04 else np.nan,
        'reorder_point': reorder_point,
        'stockout_flag': stockout_flag,
        'day_of_week': date.strftime('%A'),
    }
    records.append(record)

df = pd.DataFrame(records)

# Add some duplicate rows (~1%)
dup_idx = np.random.choice(len(df), size=int(len(df) * 0.01), replace=False)
duplicates = df.iloc[dup_idx].copy()
df = pd.concat([df, duplicates], ignore_index=True)

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save raw data
os.makedirs('data', exist_ok=True)
df.to_csv('data/raw_sales_data.csv', index=False)
print(f"Generated {len(df)} records (including ~1% duplicates for cleaning practice)")
print(f"Saved to data/raw_sales_data.csv")
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn types:\n{df.dtypes}")
print(f"\nSample:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
