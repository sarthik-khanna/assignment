import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import xgboost as xgb

# Set up matplotlib style (clean style, legible labels)
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 16,
    'figure.figsize': (12, 8)
})

# Make directories if they are missing
os.makedirs("charts", exist_ok=True)
os.makedirs("data_outputs", exist_ok=True)

print("Running metrics generation & modeling pipeline...")

# Load datasets
sentiment_df = pd.read_csv("btc_sentiment.csv")
trader_df = pd.read_csv("trader_data.csv")

print(f"Loaded sentiment log: {sentiment_df.shape}")
print(f"Loaded trader log: {trader_df.shape}")

# Deduplicate
sentiment_df = sentiment_df.drop_duplicates()
trader_df = trader_df.drop_duplicates()

# Format timestamps and convert IST strings to datetime objects
sentiment_df['datetime'] = pd.to_datetime(sentiment_df['date'])
sentiment_df['date_obj'] = sentiment_df['datetime'].dt.date

trader_df['datetime'] = pd.to_datetime(trader_df['Timestamp IST'], format='%d-%m-%Y %H:%M')
trader_df['date_obj'] = trader_df['datetime'].dt.date

# Leverage Proxy Calculation
# Since leverage is not recorded directly in the Hyperliquid CSV, we map it based on Crossed.
# Cross-margin (Crossed == True) typically means higher leverage (assigning 20x).
# Isolated-margin (Crossed == False) typically means lower leverage (assigning 5x).
trader_df['leverage'] = trader_df['Crossed'].map({True: 20.0, False: 5.0})

# Group to daily aggregates per account
daily_agg = trader_df.groupby(['Account', 'date_obj']).agg(
    daily_pnl=('Closed PnL', 'sum'),
    daily_fee=('Fee', 'sum'),
    trade_count=('Trade ID', 'count'),
    trade_volume_usd=('Size USD', 'sum'),
    avg_leverage=('leverage', 'mean'),
    buy_count=('Side', lambda x: (x == 'BUY').sum()),
    sell_count=('Side', lambda x: (x == 'SELL').sum()),
    winning_trades=('Closed PnL', lambda x: (x > 0).sum()),
    losing_trades=('Closed PnL', lambda x: (x < 0).sum()),
    realized_trades=('Closed PnL', lambda x: (x != 0).sum())
).reset_index()

daily_agg['daily_net_pnl'] = daily_agg['daily_pnl'] - daily_agg['daily_fee']
daily_agg['long_short_ratio'] = daily_agg['buy_count'] / (daily_agg['sell_count'] + 1e-6)
daily_agg['daily_win_rate'] = np.where(
    daily_agg['realized_trades'] > 0,
    daily_agg['winning_trades'] / daily_agg['realized_trades'],
    0.0
)

# Sort daily log and calculate cumulative metrics + drawdowns
daily_agg = daily_agg.sort_values(by=['Account', 'date_obj']).reset_index(drop=True)
daily_agg['cumulative_pnl'] = daily_agg.groupby('Account')['daily_pnl'].cumsum()
daily_agg['cumulative_net_pnl'] = daily_agg.groupby('Account')['daily_net_pnl'].cumsum()
daily_agg['pnl_peak'] = daily_agg.groupby('Account')['cumulative_pnl'].cummax()
daily_agg['drawdown_proxy'] = daily_agg['cumulative_pnl'] - daily_agg['pnl_peak']

# Align datasets
merged_df = pd.merge(
    daily_agg,
    sentiment_df[['date_obj', 'classification', 'value']],
    on='date_obj',
    how='inner'
)

# Group sentiment classes into regimes (simplifying Extreme states)
merged_df['sentiment_regime'] = merged_df['classification'].map({
    'Extreme Fear': 'Fear',
    'Fear': 'Fear',
    'Neutral': 'Neutral',
    'Greed': 'Greed',
    'Extreme Greed': 'Greed'
})

# Save merged dataset for checks
merged_df.to_csv("data_outputs/merged_daily_metrics.csv", index=False)

# ---------------------------------------------------------------------
# Performance vs Sentiment
# ---------------------------------------------------------------------
sentiment_perf = merged_df.groupby('sentiment_regime').agg(
    avg_pnl=('daily_pnl', 'mean'),
    median_pnl=('daily_pnl', 'median'),
    win_rate_mean=('daily_win_rate', 'mean'),
    avg_drawdown=('drawdown_proxy', 'mean'),
    avg_volume=('trade_volume_usd', 'mean'),
    avg_trade_count=('trade_count', 'mean')
).reset_index()

sentiment_perf.to_csv("data_outputs/sentiment_performance.csv", index=False)

# Visualizing performance comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
sns.boxplot(data=merged_df, x='sentiment_regime', y='daily_pnl', ax=axes[0, 0], palette='Set2', showfliers=False)
axes[0, 0].set_title('Daily PnL Distribution (No Outliers)')
axes[0, 0].set_ylabel('Daily PnL (USD)')

sns.violinplot(data=merged_df, x='sentiment_regime', y='daily_win_rate', ax=axes[0, 1], palette='Set2', inner='quartile')
axes[0, 1].set_title('Daily Win Rate Distribution')
axes[0, 1].set_ylabel('Win Rate')

sns.barplot(data=merged_df, x='sentiment_regime', y='drawdown_proxy', ax=axes[1, 0], palette='Set2', estimator=np.mean, errorbar=None)
axes[1, 0].set_title('Average Drawdown Proxy (USD)')
axes[1, 0].set_ylabel('Mean Drawdown (USD)')

sns.barplot(data=merged_df, x='sentiment_regime', y='trade_volume_usd', ax=axes[1, 1], palette='Set2', estimator=np.mean, errorbar=None)
axes[1, 1].set_title('Average Daily Trade Volume (USD)')
axes[1, 1].set_ylabel('Mean Volume (USD)')

plt.suptitle('Trader Performance Metrics by Market Sentiment Regime', fontsize=18)
plt.tight_layout()
plt.savefig('charts/performance_comparison.png', dpi=150)
plt.close()

# ---------------------------------------------------------------------
# Behavioral Changes
# ---------------------------------------------------------------------
behavior_perf = merged_df.groupby('sentiment_regime').agg(
    avg_frequency=('trade_count', 'mean'),
    avg_leverage=('avg_leverage', 'mean'),
    avg_long_short_ratio=('long_short_ratio', 'mean')
).reset_index()

behavior_perf.to_csv("data_outputs/behavior_performance.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
sns.boxplot(data=merged_df, x='sentiment_regime', y='trade_count', ax=axes[0, 0], palette='muted', showfliers=False)
axes[0, 0].set_title('Daily Trade Frequency')
axes[0, 0].set_ylabel('Trade Count')

sns.boxplot(data=merged_df, x='sentiment_regime', y='avg_leverage', ax=axes[0, 1], palette='muted')
axes[0, 1].set_title('Leverage Usage Distribution')
axes[0, 1].set_ylabel('Leverage Proxy')

sns.boxplot(data=merged_df, x='sentiment_regime', y='trade_volume_usd', ax=axes[1, 0], palette='muted', showfliers=False)
axes[1, 0].set_title('Daily Trade Volume')
axes[1, 0].set_ylabel('Trade Volume (USD)')

sns.barplot(data=merged_df, x='sentiment_regime', y='long_short_ratio', ax=axes[1, 1], palette='muted', estimator=np.mean, errorbar=None)
axes[1, 1].set_title('Mean Long/Short Ratio')
axes[1, 1].set_ylabel('Long/Short Ratio (BUY/SELL)')

plt.suptitle('Trader Behavioral Shifts by Market Sentiment Regime', fontsize=18)
plt.tight_layout()
plt.savefig('charts/behavioral_changes.png', dpi=150)
plt.close()

# ---------------------------------------------------------------------
# Trader Segmentation
# ---------------------------------------------------------------------
trader_summary = merged_df.groupby('Account').agg(
    total_pnl=('daily_pnl', 'sum'),
    total_fee=('daily_fee', 'sum'),
    net_pnl=('daily_net_pnl', 'sum'),
    avg_daily_trades=('trade_count', 'mean'),
    total_trades=('trade_count', 'sum'),
    avg_trade_size=('trade_volume_usd', 'mean'),
    avg_leverage=('avg_leverage', 'mean'),
    overall_win_rate=('winning_trades', lambda x: x.sum() / (merged_df.loc[x.index, 'realized_trades'].sum() + 1e-6)),
    days_active=('date_obj', 'nunique')
).reset_index()

# Set segment definitions based on median/common parameters
trader_summary['leverage_segment'] = np.where(trader_summary['avg_leverage'] >= 12.5, 'High Leverage', 'Low Leverage')
trader_summary['frequency_segment'] = np.where(trader_summary['avg_daily_trades'] >= 5.0, 'Frequent', 'Infrequent')
trader_summary['consistency_segment'] = np.where(
    (trader_summary['total_pnl'] > 0) & (trader_summary['overall_win_rate'] >= 0.50),
    'Consistent Winner',
    'Inconsistent'
)

trader_summary.to_csv("data_outputs/trader_segmentation_summary.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
sns.barplot(data=trader_summary, x='leverage_segment', y='total_pnl', ax=axes[0], palette='pastel', errorbar=None)
axes[0].set_title('PnL by Leverage Segment')
axes[0].set_ylabel('Total PnL (USD)')

sns.barplot(data=trader_summary, x='frequency_segment', y='total_pnl', ax=axes[1], palette='pastel', errorbar=None)
axes[1].set_title('PnL by Frequency Segment')
axes[1].set_ylabel('Total PnL (USD)')

sns.barplot(data=trader_summary, x='consistency_segment', y='total_pnl', ax=axes[2], palette='pastel', errorbar=None)
axes[2].set_title('PnL by Consistency Segment')
axes[2].set_ylabel('Total PnL (USD)')

plt.suptitle('Trader Performance by Segment Type', fontsize=18)
plt.tight_layout()
plt.savefig('charts/trader_segmentation.png', dpi=150)
plt.close()

# ---------------------------------------------------------------------
# Statistical Validation Tests
# ---------------------------------------------------------------------
fear_data = merged_df[merged_df['sentiment_regime'] == 'Fear']
greed_data = merged_df[merged_df['sentiment_regime'] == 'Greed']

stats_results = []
metrics_to_test = {
    'daily_pnl': 'Daily PnL (USD)',
    'daily_win_rate': 'Daily Win Rate',
    'drawdown_proxy': 'Drawdown Proxy (USD)',
    'trade_count': 'Daily Trade Frequency',
    'avg_leverage': 'Daily Average Leverage',
    'trade_volume_usd': 'Daily Trade Volume (USD)',
    'long_short_ratio': 'Daily Long/Short Ratio'
}

for col, label in metrics_to_test.items():
    f_val = fear_data[col].dropna()
    g_val = greed_data[col].dropna()
    t_stat, t_pval = stats.ttest_ind(f_val, g_val, equal_var=False)
    u_stat, u_pval = stats.mannwhitneyu(f_val, g_val, alternative='two-sided')
    stats_results.append({
        'Metric': label,
        'Fear Mean': f_val.mean(),
        'Greed Mean': g_val.mean(),
        'T-statistic': t_stat,
        'T-test p-val': t_pval,
        'U-statistic': u_stat,
        'MWU p-val': u_pval,
        'Significant (alpha=0.05)': 'Yes' if (t_pval < 0.05 or u_pval < 0.05) else 'No'
    })

stats_df = pd.DataFrame(stats_results)
stats_df.to_csv("data_outputs/statistical_tests.csv", index=False)

# Chi-Square check
fear_trades = trader_df[trader_df['date_obj'].isin(sentiment_df[sentiment_df['classification'].isin(['Fear', 'Extreme Fear'])]['date_obj'])]
greed_trades = trader_df[trader_df['date_obj'].isin(sentiment_df[sentiment_df['classification'].isin(['Greed', 'Extreme Greed'])]['date_obj'])]
contingency_table = pd.DataFrame({
    'Fear': fear_trades['Side'].value_counts(),
    'Greed': greed_trades['Side'].value_counts()
})
chi2, p_val, dof, expected = stats.chi2_contingency(contingency_table)

# ---------------------------------------------------------------------
# Machine Learning Predictive Model (Bonus)
# ---------------------------------------------------------------------
# Shift the daily PnL by -1 day to create next day's label
merged_df = merged_df.sort_values(by=['Account', 'date_obj']).reset_index(drop=True)
merged_df['next_day_pnl'] = merged_df.groupby('Account')['daily_pnl'].shift(-1)
model_df = merged_df.dropna(subset=['next_day_pnl']).copy()

# Profitability buckets: Loss (< -10), Neutral (-10 to 10), Profit (> 10)
model_df['target'] = model_df['next_day_pnl'].apply(lambda x: 0 if x < -10 else (2 if x > 10 else 1))

features_cols = ['daily_pnl', 'daily_fee', 'trade_count', 'trade_volume_usd', 
                 'avg_leverage', 'long_short_ratio', 'daily_win_rate', 'drawdown_proxy', 'value']
sentiment_dummies = pd.get_dummies(model_df['classification'], prefix='sent', drop_first=True)
X = pd.concat([model_df[features_cols], sentiment_dummies], axis=1).astype(float)
y = model_df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)

rf_acc = accuracy_score(y_test, rf_preds)
rf_prec, rf_rec, rf_f1, _ = precision_recall_fscore_support(y_test, rf_preds, average='macro')
xgb_acc = accuracy_score(y_test, xgb_preds)
xgb_prec, xgb_rec, xgb_f1, _ = precision_recall_fscore_support(y_test, xgb_preds, average='macro')

model_comparison = pd.DataFrame({
    'Model': ['Random Forest', 'XGBoost'],
    'Accuracy': [rf_acc, xgb_acc],
    'Macro Precision': [rf_prec, xgb_prec],
    'Macro Recall': [rf_rec, xgb_rec],
    'Macro F1-Score': [rf_f1, xgb_f1]
})
model_comparison.to_csv("data_outputs/model_comparison.csv", index=False)

rf_importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
xgb_importances = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
rf_importances.plot(kind='barh', ax=axes[0], color='skyblue')
axes[0].set_title('Random Forest Feature Importance')
xgb_importances.plot(kind='barh', ax=axes[1], color='salmon')
axes[1].set_title('XGBoost Feature Importance')
plt.suptitle('Machine Learning Model Feature Importances', fontsize=18)
plt.tight_layout()
plt.savefig('charts/predictive_modeling.png', dpi=150)
plt.close()

# ---------------------------------------------------------------------
# K-Means Trader Clustering (Bonus)
# ---------------------------------------------------------------------
cluster_features = ['avg_daily_trades', 'avg_trade_size', 'avg_leverage', 'overall_win_rate', 'total_pnl']
scaler = StandardScaler()
scaled_features = scaler.fit_transform(trader_summary[cluster_features])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
trader_summary['cluster'] = kmeans.fit_predict(scaled_features)

cluster_desc = trader_summary.groupby('cluster').agg(
    count=('Account', 'count'),
    avg_pnl=('total_pnl', 'mean'),
    avg_win_rate=('overall_win_rate', 'mean'),
    avg_daily_trades=('avg_daily_trades', 'mean'),
    avg_leverage=('avg_leverage', 'mean'),
    avg_trade_size=('avg_trade_size', 'mean')
).reset_index()
cluster_desc.to_csv("data_outputs/cluster_descriptions.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
sns.scatterplot(data=trader_summary, x='overall_win_rate', y='total_pnl', hue='cluster', palette='viridis', size='avg_daily_trades', sizes=(50, 250), ax=axes[0])
axes[0].set_title('Trader Clusters: PnL vs Win Rate')
sns.scatterplot(data=trader_summary, x='avg_daily_trades', y='avg_leverage', hue='cluster', palette='viridis', size='avg_trade_size', sizes=(50, 250), ax=axes[1])
axes[1].set_title('Trader Clusters: Daily Trades vs Leverage')
plt.suptitle('K-Means Clustering: Trader Behavioral Archetypes', fontsize=18)
plt.tight_layout()
plt.savefig('charts/trader_clustering.png', dpi=150)
plt.close()

trader_summary.to_csv("data_outputs/trader_behavioral_clusters.csv", index=False)

print("Analysis pipeline executed successfully! All output tables and charts are saved.")
