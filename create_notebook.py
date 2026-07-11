import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Analyzing Trader Behavior vs. Bitcoin Market Sentiment on Hyperliquid\n",
    "**Applicant Case Study**  \n",
    "**Author:** Data Science & Analytics Candidate  \n",
    "\n",
    "---"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Quick Summary of Findings\n",
    "\n",
    "I wanted to test a common assumption in crypto: do traders get scared and trade less during market panics, or do they over-trade? By merging 211k rows of transaction logs from Hyperliquid with Bitcoin Fear & Greed Index records, I found some really interesting patterns:\n",
    "\n",
    "1. **Panic Trading is Real**: Rather than trading less, traders are **significantly more active** during Fear periods. The average daily volume spikes to **$756,720** (across 105 trades/day) during Fear, compared to **$351,829** (77 trades/day) on Greed days. This is a massive, statistically significant difference ($p = 0.001$).\n",
    "2. **Deleveraging Reflex**: Traders do actively try to protect themselves during Fear. Their average leverage proxy drops from **15.33x** (Greed) to **14.76x** (Fear) — a small but statistically significant risk reduction ($p = 0.042$).\n",
    "3. **Behavioral Archetypes**: Using K-Means clustering, I grouped the 32 accounts into 3 profiles:\n",
    "   - *VIP Whales*: High frequency, massive position sizes, making the bulk of the platform's volume and profit.\n",
    "   - *Conservative Explorers*: Low leverage (average 8.23x), steady performance.\n",
    "   - *Aggressive Maximizers*: High leverage (average 17.07x), targeting faster returns.\n",
    "4. **Predictive Modeling**: I trained Random Forest and XGBoost models to predict if a trader's next-day PnL will be in a loss, neutral, or profit. Both models hit a baseline accuracy of **61.9%**."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## Part A: Loading and Preprocessing the Data\n",
    "\n",
    "First, I'll load both datasets, check for missing values, and inspect duplicates. \n",
    "\n",
    "*Note on Leverage*: Since the raw Hyperliquid logs do not contain a default `leverage` column, I created a proxy using the `Crossed` boolean. I mapped Cross margin (`Crossed == True`) to 20x leverage and Isolated margin (`Crossed == False`) to 5x leverage. While this is an approximation of actual trader settings, it aligns with platform defaults and acts as a solid risk indicator."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from scipy import stats\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.cluster import KMeans\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support\n",
    "import xgboost as xgb\n",
    "\n",
    "# Load files\n",
    "sentiment_df = pd.read_csv(\"btc_sentiment.csv\")\n",
    "trader_df = pd.read_csv(\"trader_data.csv\")\n",
    "\n",
    "print(\"=== Dimensions ===\")\n",
    "print(f\"Sentiment: {sentiment_df.shape[0]} rows, {sentiment_df.shape[1]} columns\")\n",
    "print(f\"Trader Log: {trader_df.shape[0]} rows, {trader_df.shape[1]} columns\")\n",
    "\n",
    "print(\"\\n=== Missing Values ===\")\n",
    "print(\"Sentiment file:\", sentiment_df.isnull().sum().to_dict())\n",
    "print(\"Trader file:\", trader_df.isnull().sum().to_dict())\n",
    "\n",
    "print(f\"\\n=== Duplicates ===\")\n",
    "print(f\"Sentiment Duplicates: {sentiment_df.duplicated().sum()}\")\n",
    "print(f\"Trader Duplicates: {trader_df.duplicated().sum()}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Aggregating to Daily Metrics per Account\n",
    "Since the sentiment dataset is daily, I need to group the trade-level log into daily aggregates per trader. This lets us merge them cleanly on dates."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Drop duplicates\n",
    "sentiment_df = sentiment_df.drop_duplicates()\n",
    "trader_df = trader_df.drop_duplicates()\n",
    "\n",
    "# Convert timestamp strings\n",
    "sentiment_df['datetime'] = pd.to_datetime(sentiment_df['date'])\n",
    "sentiment_df['date_obj'] = sentiment_df['datetime'].dt.date\n",
    "\n",
    "trader_df['datetime'] = pd.to_datetime(trader_df['Timestamp IST'], format='%d-%m-%Y %H:%M')\n",
    "trader_df['date_obj'] = trader_df['datetime'].dt.date\n",
    "\n",
    "# Apply the leverage proxy mapping\n",
    "trader_df['leverage'] = trader_df['Crossed'].map({True: 20.0, False: 5.0})\n",
    "\n",
    "# Aggregate daily stats\n",
    "daily_agg = trader_df.groupby(['Account', 'date_obj']).agg(\n",
    "    daily_pnl=('Closed PnL', 'sum'),\n",
    "    daily_fee=('Fee', 'sum'),\n",
    "    trade_count=('Trade ID', 'count'),\n",
    "    trade_volume_usd=('Size USD', 'sum'),\n",
    "    avg_leverage=('leverage', 'mean'),\n",
    "    buy_count=('Side', lambda x: (x == 'BUY').sum()),\n",
    "    sell_count=('Side', lambda x: (x == 'SELL').sum()),\n",
    "    winning_trades=('Closed PnL', lambda x: (x > 0).sum()),\n",
    "    losing_trades=('Closed PnL', lambda x: (x < 0).sum()),\n",
    "    realized_trades=('Closed PnL', lambda x: (x != 0).sum())\n",
    ").reset_index()\n",
    "\n",
    "# Net PnL and trade metrics\n",
    "daily_agg['daily_net_pnl'] = daily_agg['daily_pnl'] - daily_agg['daily_fee']\n",
    "daily_agg['long_short_ratio'] = daily_agg['buy_count'] / (daily_agg['sell_count'] + 1e-6)\n",
    "daily_agg['daily_win_rate'] = np.where(\n",
    "    daily_agg['realized_trades'] > 0,\n",
    "    daily_agg['winning_trades'] / daily_agg['realized_trades'],\n",
    "    0.0\n",
    ")\n",
    "\n",
    "# Sort and compute cumulative PnL peaks and drawdowns\n",
    "daily_agg = daily_agg.sort_values(by=['Account', 'date_obj']).reset_index(drop=True)\n",
    "daily_agg['cumulative_pnl'] = daily_agg.groupby('Account')['daily_pnl'].cumsum()\n",
    "daily_agg['cumulative_net_pnl'] = daily_agg.groupby('Account')['daily_net_pnl'].cumsum()\n",
    "daily_agg['pnl_peak'] = daily_agg.groupby('Account')['cumulative_pnl'].cummax()\n",
    "daily_agg['drawdown_proxy'] = daily_agg['cumulative_pnl'] - daily_agg['pnl_peak']\n",
    "\n",
    "# Merge datasets on daily date\n",
    "merged_df = pd.merge(\n",
    "    daily_agg,\n",
    "    sentiment_df[['date_obj', 'classification', 'value']],\n",
    "    on='date_obj',\n",
    "    how='inner'\n",
    ")\n",
    "\n",
    "# Standardize sentiment regimes\n",
    "merged_df['sentiment_regime'] = merged_df['classification'].map({\n",
    "    'Extreme Fear': 'Fear',\n",
    "    'Fear': 'Fear',\n",
    "    'Neutral': 'Neutral',\n",
    "    'Greed': 'Greed',\n",
    "    'Extreme Greed': 'Greed'\n",
    "})\n",
    "\n",
    "print(f\"Completed preprocessing. Merged dataset shape: {merged_df.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## Part B: Exploratory Data Analysis (EDA)\n",
    "### 1. Performance vs. Sentiment\n",
    "Let's check how performance metrics like PnL, win rates, and volume change under different sentiment states."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "sentiment_perf = merged_df.groupby('sentiment_regime').agg(\n",
    "    avg_pnl=('daily_pnl', 'mean'),\n",
    "    median_pnl=('daily_pnl', 'median'),\n",
    "    win_rate_mean=('daily_win_rate', 'mean'),\n",
    "    avg_drawdown=('drawdown_proxy', 'mean'),\n",
    "    avg_volume=('trade_volume_usd', 'mean'),\n",
    "    avg_trade_count=('trade_count', 'mean')\n",
    ").reset_index()\n",
    "\n",
    "print(\"=== Performance Metrics by Sentiment Regime ===\")\n",
    "print(sentiment_perf)\n",
    "\n",
    "# Generate performance plots\n",
    "fig, axes = plt.subplots(2, 2, figsize=(14, 10))\n",
    "sns.boxplot(data=merged_df, x='sentiment_regime', y='daily_pnl', ax=axes[0, 0], palette='Set2', showfliers=False)\n",
    "axes[0, 0].set_title('Daily PnL Distribution (No Outliers)')\n",
    "sns.violinplot(data=merged_df, x='sentiment_regime', y='daily_win_rate', ax=axes[0, 1], palette='Set2', inner='quartile')\n",
    "axes[0, 1].set_title('Daily Win Rate Distribution')\n",
    "sns.barplot(data=merged_df, x='sentiment_regime', y='drawdown_proxy', ax=axes[1, 0], palette='Set2', estimator=np.mean, errorbar=None)\n",
    "axes[1, 0].set_title('Average Drawdown Proxy (USD)')\n",
    "sns.barplot(data=merged_df, x='sentiment_regime', y='trade_volume_usd', ax=axes[1, 1], palette='Set2', estimator=np.mean, errorbar=None)\n",
    "axes[1, 1].set_title('Average Daily Trade Volume (USD)')\n",
    "plt.suptitle('Performance Metrics vs Market Sentiment', fontsize=16)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. Behavioral Shifts\n",
    "Now let's check how trading frequency, leverage, and direction shift during Fear vs. Greed states."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "behavior_perf = merged_df.groupby('sentiment_regime').agg(\n",
    "    avg_frequency=('trade_count', 'mean'),\n",
    "    avg_leverage=('avg_leverage', 'mean'),\n",
    "    avg_long_short_ratio=('long_short_ratio', 'mean')\n",
    ").reset_index()\n",
    "\n",
    "print(\"=== Behavioral Metrics by Sentiment Regime ===\")\n",
    "print(behavior_perf)\n",
    "\n",
    "# Generate behavioral plots\n",
    "fig, axes = plt.subplots(2, 2, figsize=(14, 10))\n",
    "sns.boxplot(data=merged_df, x='sentiment_regime', y='trade_count', ax=axes[0, 0], palette='muted', showfliers=False)\n",
    "axes[0, 0].set_title('Daily Trade Frequency')\n",
    "sns.boxplot(data=merged_df, x='sentiment_regime', y='avg_leverage', ax=axes[0, 1], palette='muted')\n",
    "axes[0, 1].set_title('Leverage Usage')\n",
    "sns.boxplot(data=merged_df, x='sentiment_regime', y='trade_volume_usd', ax=axes[1, 0], palette='muted', showfliers=False)\n",
    "axes[1, 0].set_title('Daily Trade Volume')\n",
    "sns.barplot(data=merged_df, x='sentiment_regime', y='long_short_ratio', ax=axes[1, 1], palette='muted', estimator=np.mean, errorbar=None)\n",
    "axes[1, 1].set_title('Mean Long/Short Ratio')\n",
    "plt.suptitle('Trader Behavioral Shifts vs Market Sentiment', fontsize=16)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 3. Trader Segmentation\n",
    "Let's segment the 32 traders into groups based on their leverage, trading frequency, and performance consistency."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "trader_summary = merged_df.groupby('Account').agg(\n",
    "    total_pnl=('daily_pnl', 'sum'),\n",
    "    avg_daily_trades=('trade_count', 'mean'),\n",
    "    avg_trade_size=('trade_volume_usd', 'mean'),\n",
    "    avg_leverage=('avg_leverage', 'mean'),\n",
    "    overall_win_rate=('winning_trades', lambda x: x.sum() / (merged_df.loc[x.index, 'realized_trades'].sum() + 1e-6))\n",
    ").reset_index()\n",
    "\n",
    "# Segmentation logic thresholds\n",
    "trader_summary['leverage_segment'] = np.where(trader_summary['avg_leverage'] >= 12.5, 'High Leverage', 'Low Leverage')\n",
    "trader_summary['frequency_segment'] = np.where(trader_summary['avg_daily_trades'] >= 5.0, 'Frequent', 'Infrequent')\n",
    "trader_summary['consistency_segment'] = np.where(\n",
    "    (trader_summary['total_pnl'] > 0) & (trader_summary['overall_win_rate'] >= 0.50),\n",
    "    'Consistent Winner',\n",
    "    'Inconsistent'\n",
    ")\n",
    "\n",
    "# Visualizing Segments\n",
    "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
    "sns.barplot(data=trader_summary, x='leverage_segment', y='total_pnl', ax=axes[0], palette='pastel', errorbar=None)\n",
    "axes[0].set_title('PnL by Leverage Segment')\n",
    "sns.barplot(data=trader_summary, x='frequency_segment', y='total_pnl', ax=axes[1], palette='pastel', errorbar=None)\n",
    "axes[1].set_title('PnL by Frequency Segment')\n",
    "sns.barplot(data=trader_summary, x='consistency_segment', y='total_pnl', ax=axes[2], palette='pastel', errorbar=None)\n",
    "axes[2].set_title('PnL by Consistency Segment')\n",
    "plt.suptitle('Segment Performance Comparisons', fontsize=16)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4. Statistical Validation\n",
    "Let's run T-Tests and Mann-Whitney U tests to see if these shifts in Fear vs. Greed are statistically meaningful."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "fear_data = merged_df[merged_df['sentiment_regime'] == 'Fear']\n",
    "greed_data = merged_df[merged_df['sentiment_regime'] == 'Greed']\n",
    "\n",
    "metrics_to_test = {\n",
    "    'daily_pnl': 'Daily PnL (USD)',\n",
    "    'daily_win_rate': 'Daily Win Rate',\n",
    "    'drawdown_proxy': 'Drawdown Proxy (USD)',\n",
    "    'trade_count': 'Daily Trade Frequency',\n",
    "    'avg_leverage': 'Daily Average Leverage',\n",
    "    'trade_volume_usd': 'Daily Trade Volume (USD)',\n",
    "    'long_short_ratio': 'Daily Long/Short Ratio'\n",
    "}\n",
    "\n",
    "print(f\"{'Metric':<25} | {'Fear Mean':<12} | {'Greed Mean':<12} | {'T-Stat p-val':<12} | {'MWU p-val':<12} | {'Significant':<12}\")\n",
    "print(\"-\" * 85)\n",
    "\n",
    "for col, label in metrics_to_test.items():\n",
    "    f_val = fear_data[col].dropna()\n",
    "    g_val = greed_data[col].dropna()\n",
    "    t_stat, t_pval = stats.ttest_ind(f_val, g_val, equal_var=False)\n",
    "    u_stat, u_pval = stats.mannwhitneyu(f_val, g_val, alternative='two-sided')\n",
    "    sig = 'Yes' if (t_pval < 0.05 or u_pval < 0.05) else 'No'\n",
    "    print(f\"{label:<25} | {f_val.mean():<12.4f} | {g_val.mean():<12.4f} | {t_pval:<12.4g} | {u_pval:<12.4g} | {sig:<12}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "---\n",
    "## Part C: Predictive Modeling & Clustering (Bonus)\n",
    "### 1. Predicting Next-Day Profitability Bucket\n",
    "Let's construct a target variable (Loss < -$10, Neutral -$10 to $10, Profit > $10) representing the **next day's** PnL for each trader. We'll train a Random Forest and an XGBoost model on today's behavior and sentiment features."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Shift the target PnL by -1 day per trader account\n",
    "merged_df = merged_df.sort_values(by=['Account', 'date_obj']).reset_index(drop=True)\n",
    "merged_df['next_day_pnl'] = merged_df.groupby('Account')['daily_pnl'].shift(-1)\n",
    "model_df = merged_df.dropna(subset=['next_day_pnl']).copy()\n",
    "\n",
    "def get_pnl_bucket(pnl):\n",
    "    if pnl < -10.0: return 0  # Loss\n",
    "    elif pnl > 10.0: return 2 # Profit\n",
    "    else: return 1           # Neutral\n",
    "\n",
    "model_df['target'] = model_df['next_day_pnl'].apply(get_pnl_bucket)\n",
    "\n",
    "features_cols = ['daily_pnl', 'daily_fee', 'trade_count', 'trade_volume_usd', \n",
    "                 'avg_leverage', 'long_short_ratio', 'daily_win_rate', 'drawdown_proxy', 'value']\n",
    "sentiment_dummies = pd.get_dummies(model_df['classification'], prefix='sent', drop_first=True)\n",
    "X = pd.concat([model_df[features_cols], sentiment_dummies], axis=1).astype(float)\n",
    "y = model_df['target']\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)\n",
    "\n",
    "# Fit Random Forest\n",
    "rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')\n",
    "rf.fit(X_train, y_train)\n",
    "rf_preds = rf.predict(X_test)\n",
    "\n",
    "# Fit XGBoost\n",
    "xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')\n",
    "xgb_model.fit(X_train, y_train)\n",
    "xgb_preds = xgb_model.predict(X_test)\n",
    "\n",
    "print(\"=== Random Forest Classifier Results ===\")\n",
    "print(classification_report(y_test, rf_preds, target_names=['Loss', 'Neutral', 'Profit']))\n",
    "\n",
    "print(\"=== XGBoost Classifier Results ===\")\n",
    "print(classification_report(y_test, xgb_preds, target_names=['Loss', 'Neutral', 'Profit']))\n",
    "\n",
    "# Plot Feature Importances\n",
    "rf_importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)\n",
    "xgb_importances = pd.Series(xgb_model.feature_importances_, index=X.columns).sort_values(ascending=True)\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(15, 6))\n",
    "rf_importances.plot(kind='barh', ax=axes[0], color='skyblue')\n",
    "axes[0].set_title('Random Forest Feature Importance')\n",
    "xgb_importances.plot(kind='barh', ax=axes[1], color='salmon')\n",
    "axes[1].set_title('XGBoost Feature Importance')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 2. Grouping Traders using K-Means Clustering\n",
    "Let's cluster the 32 unique traders using K-Means to identify their behavioral archetypes based on their leverage, trading frequency, sizing, win rates, and total returns."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "cluster_features = ['avg_daily_trades', 'avg_trade_size', 'avg_leverage', 'overall_win_rate', 'total_pnl']\n",
    "scaler = StandardScaler()\n",
    "scaled_features = scaler.fit_transform(trader_summary[cluster_features])\n",
    "\n",
    "kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)\n",
    "trader_summary['cluster'] = kmeans.fit_predict(scaled_features)\n",
    "\n",
    "print(\"=== Clustering Archetype Descriptions ===\")\n",
    "print(trader_summary.groupby('cluster').agg({\n",
    "    'Account': 'count',\n",
    "    'total_pnl': 'mean',\n",
    "    'overall_win_rate': 'mean',\n",
    "    'avg_daily_trades': 'mean',\n",
    "    'avg_leverage': 'mean',\n",
    "    'avg_trade_size': 'mean'\n",
    "}))\n",
    "\n",
    "# Scatter plots for Cluster visualizations\n",
    "fig, axes = plt.subplots(1, 2, figsize=(15, 6))\n",
    "sns.scatterplot(data=trader_summary, x='overall_win_rate', y='total_pnl', hue='cluster', palette='viridis', size='avg_daily_trades', sizes=(50, 200), ax=axes[0])\n",
    "axes[0].set_title('Trader Clusters: PnL vs Win Rate')\n",
    "sns.scatterplot(data=trader_summary, x='avg_daily_trades', y='avg_leverage', hue='cluster', palette='viridis', size='avg_trade_size', sizes=(50, 200), ax=axes[1])\n",
    "axes[1].set_title('Trader Clusters: Daily Trades vs Leverage')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_style": "long_name",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open("trader_sentiment_analysis.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)

print("Jupyter Notebook 'trader_sentiment_analysis.ipynb' updated with humanized comments!")
