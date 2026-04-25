"""
=============================================================================
04 - Demand Forecasting Model
=============================================================================
Builds a time-series forecasting model to predict demand and identify
potential stock-out risks.
Covers CV bullet point:
  • Built a time-series forecasting model to predict demand
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')

# ── Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv('data/processed_sales_data.csv', parse_dates=['date'])
print(f"Loaded {len(df):,} records\n")

# ═══════════════════════════════════════════════════════════════════════════
# Approach 1: Aggregate Daily Demand Forecasting
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("APPROACH 1: DAILY AGGREGATE DEMAND FORECASTING")
print("=" * 60)

# Aggregate daily demand
daily = df.groupby('date').agg(
    total_qty=('quantity_sold', 'sum'),
    total_revenue=('revenue', 'sum'),
    num_transactions=('transaction_id', 'count'),
    avg_price=('actual_price', 'mean'),
    promo_pct=('has_promotion', 'mean'),
    stockout_pct=('stockout_flag', 'mean')
).reset_index().sort_values('date')

# ── Feature Engineering for Time Series ────────────────────────────────────
daily['day_of_week'] = daily['date'].dt.dayofweek
daily['month']       = daily['date'].dt.month
daily['quarter']     = daily['date'].dt.quarter
daily['day_of_year'] = daily['date'].dt.dayofyear
daily['is_weekend']  = daily['day_of_week'].ge(5).astype(int)
daily['week_of_year']= daily['date'].dt.isocalendar().week.astype(int)

# Lag features
for lag in [1, 7, 14, 28]:
    daily[f'qty_lag_{lag}'] = daily['total_qty'].shift(lag)

# Rolling averages
for window in [7, 14, 30]:
    daily[f'qty_roll_mean_{window}'] = daily['total_qty'].rolling(window).mean()
    daily[f'qty_roll_std_{window}']  = daily['total_qty'].rolling(window).std()

# Month sin/cos for cyclical encoding
daily['month_sin'] = np.sin(2 * np.pi * daily['month'] / 12)
daily['month_cos'] = np.cos(2 * np.pi * daily['month'] / 12)
daily['dow_sin']   = np.sin(2 * np.pi * daily['day_of_week'] / 7)
daily['dow_cos']   = np.cos(2 * np.pi * daily['day_of_week'] / 7)

# Drop rows with NaN from lags/rolling
daily = daily.dropna().reset_index(drop=True)
print(f"Training samples after feature engineering: {len(daily)}")

# ── Train/Test Split (chronological) ──────────────────────────────────────
feature_cols = [
    'day_of_week', 'month', 'quarter', 'day_of_year', 'is_weekend', 'week_of_year',
    'promo_pct', 'avg_price',
    'qty_lag_1', 'qty_lag_7', 'qty_lag_14', 'qty_lag_28',
    'qty_roll_mean_7', 'qty_roll_mean_14', 'qty_roll_mean_30',
    'qty_roll_std_7', 'qty_roll_std_14', 'qty_roll_std_30',
    'month_sin', 'month_cos', 'dow_sin', 'dow_cos'
]

split_idx = int(len(daily) * 0.8)
train = daily.iloc[:split_idx]
test  = daily.iloc[split_idx:]

X_train, y_train = train[feature_cols], train['total_qty']
X_test,  y_test  = test[feature_cols],  test['total_qty']

print(f"Train: {len(train)} days | Test: {len(test)} days")

# ── Model Training ────────────────────────────────────────────────────────
models = {
    'Linear Regression':    LinearRegression(),
    'Random Forest':        RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
    'Gradient Boosting':    GradientBoostingRegressor(n_estimators=200, max_depth=5, 
                                                       learning_rate=0.1, random_state=42),
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R²': r2, 'MAPE': mape}
    predictions[name] = y_pred
    print(f"\n{name}:")
    print(f"  MAE:  {mae:.1f} units")
    print(f"  RMSE: {rmse:.1f} units")
    print(f"  R²:   {r2:.4f}")
    print(f"  MAPE: {mape:.1f}%")

# Best model
best_model_name = min(results, key=lambda k: results[k]['MAE'])
best_model = models[best_model_name]
print(f"\n🏆 Best model: {best_model_name} (MAE: {results[best_model_name]['MAE']:.1f})")

# ── Visualization: Actual vs Predicted ─────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={'hspace': 0.35})

# Plot 1: Forecast vs actual
axes[0].plot(test['date'].values, y_test.values, label='Actual', color='#2196F3', linewidth=1.5)
axes[0].plot(test['date'].values, predictions[best_model_name], label=f'{best_model_name} Forecast', 
             color='#E91E63', linewidth=1.5, linestyle='--')
axes[0].fill_between(test['date'].values, 
                      predictions[best_model_name] * 0.9, 
                      predictions[best_model_name] * 1.1,
                      alpha=0.15, color='#E91E63', label='±10% band')
axes[0].set_title(f'Demand Forecast: {best_model_name}', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Total Daily Quantity Sold')
axes[0].legend()

# Plot 2: Model comparison
model_names = list(results.keys())
mae_vals = [results[m]['MAE'] for m in model_names]
r2_vals  = [results[m]['R²'] for m in model_names]

x = np.arange(len(model_names))
width = 0.35
bars1 = axes[1].bar(x - width/2, mae_vals, width, label='MAE', color='#2196F3')
ax2 = axes[1].twinx()
bars2 = ax2.bar(x + width/2, r2_vals, width, label='R²', color='#4CAF50')
axes[1].set_xticks(x)
axes[1].set_xticklabels(model_names)
axes[1].set_ylabel('MAE (units)')
ax2.set_ylabel('R² Score')
axes[1].set_title('Model Comparison', fontsize=14, fontweight='bold')
axes[1].legend(loc='upper left')
ax2.legend(loc='upper right')

plt.savefig('output/06_demand_forecast.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Feature Importance ─────────────────────────────────────────────────────
if hasattr(best_model, 'feature_importances_'):
    importance = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    importance.plot(kind='barh', ax=ax, color='#2196F3')
    ax.set_title(f'Feature Importance ({best_model_name})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig('output/07_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nTop 5 features:")
    for feat, imp in importance.tail(5).items():
        print(f"  {feat}: {imp:.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# Approach 2: Product-Level Stockout Risk Prediction
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}")
print("APPROACH 2: PRODUCT-LEVEL STOCKOUT RISK")
print("=" * 60)

# Predict which product-store-week combos will have stockout risk
weekly_product = df.groupby([
    pd.Grouper(key='date', freq='W'),
    'product_name', 'store_id'
]).agg(
    total_qty=('quantity_sold', 'sum'),
    avg_stock=('stock_on_hand', 'mean'),
    stockout_occurred=('stockout_flag', 'max'),
    promo_rate=('has_promotion', 'mean')
).reset_index()

weekly_product['demand_to_stock'] = weekly_product['total_qty'] / (weekly_product['avg_stock'] + 1)
high_risk = weekly_product[weekly_product['demand_to_stock'] > 0.8]
print(f"High-risk weeks (demand/stock > 0.8): {len(high_risk)} out of {len(weekly_product)}")
print(f"Actual stockouts in high-risk periods: {high_risk['stockout_occurred'].mean()*100:.1f}%")

# ── Cross-Validation Results ──────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("TIME-SERIES CROSS-VALIDATION")
print("=" * 60)

tscv = TimeSeriesSplit(n_splits=5)
cv_scores = {'MAE': [], 'RMSE': [], 'R²': []}

for fold, (train_idx, val_idx) in enumerate(tscv.split(daily)):
    X_tr, X_val = daily.iloc[train_idx][feature_cols], daily.iloc[val_idx][feature_cols]
    y_tr, y_val = daily.iloc[train_idx]['total_qty'], daily.iloc[val_idx]['total_qty']
    
    cv_model = GradientBoostingRegressor(n_estimators=200, max_depth=5, 
                                          learning_rate=0.1, random_state=42)
    cv_model.fit(X_tr, y_tr)
    y_pred = cv_model.predict(X_val)
    
    cv_scores['MAE'].append(mean_absolute_error(y_val, y_pred))
    cv_scores['RMSE'].append(np.sqrt(mean_squared_error(y_val, y_pred)))
    cv_scores['R²'].append(r2_score(y_val, y_pred))

for metric, scores in cv_scores.items():
    print(f"{metric}: {np.mean(scores):.3f} ± {np.std(scores):.3f}")

# ── Save model results ────────────────────────────────────────────────────
results_df = pd.DataFrame(results).T
results_df.to_csv('output/model_comparison.csv')

print("\n✅ Demand Forecasting complete!")
print("Charts saved to output/")
