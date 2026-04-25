"""
=============================================================================
03 - KPI Analysis & Business Insights
=============================================================================
Generates KPIs and analytical insights matching CV bullet points:
  • Revenue trends, regional performance, product rankings
  • Promotion profitability analysis
  • Restocking prioritization and discount optimization
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')
COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0',
          '#00BCD4', '#FF5722', '#607D8B']

Path('output').mkdir(exist_ok=True)

# ── Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv('data/processed_sales_data.csv', parse_dates=['date'])
print(f"Loaded {len(df):,} records\n")

# ═══════════════════════════════════════════════════════════════════════════
# KPI 1: Revenue Trends Over Time
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("KPI 1: REVENUE TRENDS")
print("=" * 60)

monthly = df.groupby('year_month').agg(
    total_revenue=('revenue', 'sum'),
    total_profit=('profit', 'sum'),
    total_qty=('quantity_sold', 'sum'),
    avg_margin=('profit_margin_pct', 'mean'),
    num_transactions=('transaction_id', 'count')
).reset_index()
monthly['year_month_dt'] = pd.to_datetime(monthly['year_month'])
monthly = monthly.sort_values('year_month_dt')

# Revenue growth
monthly['revenue_mom'] = monthly['total_revenue'].pct_change() * 100

fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'hspace': 0.35})

axes[0].fill_between(range(len(monthly)), monthly['total_revenue'], alpha=0.3, color=COLORS[0])
axes[0].plot(range(len(monthly)), monthly['total_revenue'], color=COLORS[0], linewidth=2)
axes[0].set_title('Monthly Revenue Trend', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Revenue ($)')
axes[0].set_xticks(range(0, len(monthly), 3))
axes[0].set_xticklabels(monthly['year_month'].iloc[::3], rotation=45, ha='right')
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))

axes[1].bar(range(len(monthly)), monthly['revenue_mom'], 
            color=[COLORS[1] if v >= 0 else COLORS[3] for v in monthly['revenue_mom'].fillna(0)])
axes[1].set_title('Month-over-Month Revenue Growth (%)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Growth %')
axes[1].set_xticks(range(0, len(monthly), 3))
axes[1].set_xticklabels(monthly['year_month'].iloc[::3], rotation=45, ha='right')
axes[1].axhline(y=0, color='black', linewidth=0.5)

plt.savefig('output/01_revenue_trends.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Total revenue: ${df['revenue'].sum():,.2f}")
print(f"Avg monthly revenue: ${monthly['total_revenue'].mean():,.2f}")

# ═══════════════════════════════════════════════════════════════════════════
# KPI 2: Regional Performance
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}")
print("KPI 2: REGIONAL PERFORMANCE")
print("=" * 60)

regional = df.groupby('region').agg(
    revenue=('revenue', 'sum'),
    profit=('profit', 'sum'),
    avg_margin=('profit_margin_pct', 'mean'),
    transactions=('transaction_id', 'count'),
    avg_basket=('revenue', 'mean'),
    stockouts=('stockout_flag', 'sum')
).sort_values('revenue', ascending=False)

print(regional.round(2))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].barh(regional.index, regional['revenue'], color=COLORS[:len(regional)])
axes[0].set_title('Revenue by Region', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Revenue ($)')
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

axes[1].barh(regional.index, regional['avg_margin'], color=COLORS[1])
axes[1].set_title('Avg Profit Margin by Region (%)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Margin %')

axes[2].barh(regional.index, regional['stockouts'], color=COLORS[3])
axes[2].set_title('Stockout Incidents by Region', fontsize=13, fontweight='bold')
axes[2].set_xlabel('Count')

plt.tight_layout()
plt.savefig('output/02_regional_performance.png', dpi=150, bbox_inches='tight')
plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# KPI 3: Product Rankings
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}")
print("KPI 3: PRODUCT RANKINGS")
print("=" * 60)

product_perf = df.groupby(['category', 'product_name']).agg(
    revenue=('revenue', 'sum'),
    profit=('profit', 'sum'),
    qty_sold=('quantity_sold', 'sum'),
    avg_margin=('profit_margin_pct', 'mean'),
    stockout_rate=('stockout_flag', 'mean')
).reset_index()

# Top 10 by revenue
top10_rev = product_perf.nlargest(10, 'revenue')
print("\nTop 10 Products by Revenue:")
print(top10_rev[['product_name', 'category', 'revenue', 'profit', 'avg_margin']].to_string(index=False))

# Bottom 5 by margin
bottom5 = product_perf.nsmallest(5, 'avg_margin')
print("\n\nBottom 5 Products by Profit Margin:")
print(bottom5[['product_name', 'category', 'avg_margin', 'revenue']].to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].barh(top10_rev['product_name'], top10_rev['revenue'], color=COLORS[0])
axes[0].set_title('Top 10 Products by Revenue', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Revenue ($)')
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
axes[0].invert_yaxis()

# Category breakdown
cat_rev = df.groupby('category')['revenue'].sum().sort_values(ascending=False)
axes[1].pie(cat_rev, labels=cat_rev.index, autopct='%1.1f%%', colors=COLORS[:len(cat_rev)],
            startangle=140)
axes[1].set_title('Revenue Share by Category', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('output/03_product_rankings.png', dpi=150, bbox_inches='tight')
plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# KPI 4: Promotion Profitability
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}")
print("KPI 4: PROMOTION PROFITABILITY")
print("=" * 60)

promo_perf = df.groupby('promotion_type').agg(
    avg_revenue=('revenue', 'mean'),
    avg_profit=('profit', 'mean'),
    avg_qty=('quantity_sold', 'mean'),
    avg_margin=('profit_margin_pct', 'mean'),
    count=('transaction_id', 'count')
).sort_values('avg_profit', ascending=False)

print(promo_perf.round(2))

# Promo vs no-promo comparison
promo_vs_none = df.groupby('has_promotion').agg(
    avg_revenue=('revenue', 'mean'),
    avg_profit=('profit', 'mean'),
    avg_qty=('quantity_sold', 'mean'),
    avg_margin=('profit_margin_pct', 'mean')
)
print("\nPromotion Impact (0=No Promo, 1=Promo):")
print(promo_vs_none.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

promo_sorted = promo_perf.sort_values('avg_profit', ascending=True)
baseline_profit = promo_perf['avg_profit'].median()
colors_promo = [COLORS[3] if v < baseline_profit else COLORS[1] 
                for v in promo_sorted['avg_profit']]
axes[0].barh(promo_sorted.index, promo_sorted['avg_profit'], color=colors_promo)
axes[0].set_title('Avg Profit by Promotion Type', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Avg Profit ($)')
axes[0].axvline(x=baseline_profit, color='red', linestyle='--', alpha=0.7, label='Median baseline')
axes[0].legend()

axes[1].bar(promo_sorted.index, promo_sorted['avg_qty'], color=COLORS[4])
axes[1].set_title('Avg Quantity Sold by Promotion Type', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Avg Quantity')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('output/04_promotion_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# KPI 5: Stockout Risk & Restocking Prioritization
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}")
print("KPI 5: STOCKOUT RISK & RESTOCKING")
print("=" * 60)

stockout_by_product = df.groupby('product_name').agg(
    stockout_rate=('stockout_flag', 'mean'),
    stockout_count=('stockout_flag', 'sum'),
    avg_daily_demand=('quantity_sold', 'mean'),
    total_revenue=('revenue', 'sum')
).sort_values('stockout_rate', ascending=False)

# Risk score: combines stockout frequency + revenue impact
stockout_by_product['risk_score'] = (
    stockout_by_product['stockout_rate'] * 0.5 +
    (stockout_by_product['total_revenue'] / stockout_by_product['total_revenue'].max()) * 0.5
).round(3)
stockout_by_product = stockout_by_product.sort_values('risk_score', ascending=False)

print("Top 10 Products Needing Restocking Priority:")
print(stockout_by_product.head(10)[['stockout_rate', 'avg_daily_demand', 'total_revenue', 'risk_score']].round(3).to_string())

# Reorder recommendations
reorder_df = df.groupby(['store_id', 'product_name']).agg(
    needs_reorder=('needs_reorder', 'max'),
    avg_demand=('quantity_sold', 'mean'),
    current_stock=('stock_on_hand', 'last')
).reset_index()
urgent = reorder_df[reorder_df['needs_reorder'] == 1]
print(f"\nStore-product combinations needing reorder: {len(urgent)}")

fig, ax = plt.subplots(figsize=(12, 6))
top_risk = stockout_by_product.head(10).sort_values('risk_score')
ax.barh(top_risk.index, top_risk['risk_score'], color=COLORS[3], alpha=0.8)
ax.set_title('Top 10 Products by Restocking Priority (Risk Score)', fontsize=13, fontweight='bold')
ax.set_xlabel('Risk Score')
plt.tight_layout()
plt.savefig('output/05_stockout_risk.png', dpi=150, bbox_inches='tight')
plt.close()

# ═══════════════════════════════════════════════════════════════════════════
# KPI 6: Discount Optimization
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}")
print("KPI 6: DISCOUNT OPTIMIZATION")
print("=" * 60)

discount_analysis = df[df['discount_pct'] > 0].groupby('discount_pct').agg(
    avg_qty=('quantity_sold', 'mean'),
    avg_revenue=('revenue', 'mean'),
    avg_profit=('profit', 'mean'),
    avg_margin=('profit_margin_pct', 'mean'),
    count=('transaction_id', 'count')
).round(2)

print("Performance by Discount Level:")
print(discount_analysis)

# Optimal discount: best profit per unit
print(f"\nRecommendation: Discount levels with highest avg profit should be prioritized.")
best_disc = discount_analysis['avg_profit'].idxmax()
print(f"  Best performing discount: {best_disc}% → Avg profit ${discount_analysis.loc[best_disc, 'avg_profit']:.2f}")

# ═══════════════════════════════════════════════════════════════════════════
# Summary Dashboard Data Export
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}")
print("EXPORTING DASHBOARD-READY DATA")
print("=" * 60)

# Export aggregated tables for Power BI / dashboard use
monthly.to_csv('output/dashboard_monthly_trends.csv', index=False)
regional.to_csv('output/dashboard_regional.csv')
product_perf.to_csv('output/dashboard_products.csv', index=False)
promo_perf.to_csv('output/dashboard_promotions.csv')
stockout_by_product.to_csv('output/dashboard_stockout_risk.csv')

print("Exported 5 dashboard-ready CSV files to output/")
print("\nAll charts saved to output/ directory.")
print("\n✅ KPI Analysis complete!")
