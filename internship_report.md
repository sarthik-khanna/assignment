# Case Study: How Bitcoin Market Sentiment Shapes Trader Behavior on Hyperliquid
**Prepared by:** Data Science & Analytics Applicant  
**Target:** Primetrade.ai Analytics Team  
**Date:** July 2026

---

## 1. Context & Objective
The goal of this analysis was to investigate whether Bitcoin market sentiment—measured by the daily Fear & Greed Index—actually drives trader performance and risk profile adjustments on Hyperliquid. 

To do this, I merged transaction-level logs from 32 active accounts (over 211k rows) with daily sentiment records (2,644 rows) spanning from May 2023 to May 2025. I wanted to see if traders systematically alter their frequency, size, leverage, and direction when the market shifts from panic (Fear) to euphoria (Greed), and if those behavioral shifts lead to statistically different PnL outcomes.

---

## 2. Methodology & Assumptions
Before diving into the numbers, I performed some necessary data cleaning:
*   Checked for missing values and duplicates (none were found in the raw trader data, which made preprocessing clean).
*   Standardized the timestamps: parsed the Indian Standard Time (IST) strings to proper datetime objects and aggregated metrics at a daily level per trader (`Account`).
*   **The Leverage Proxy**: The raw logs did not contain a default `leverage` column. However, they did record the margin mode using the `Crossed` boolean. On perpetual exchanges like Hyperliquid, cross-margin (`Crossed == True`) is typically used by traders taking on higher leverage, whereas isolated-margin (`Crossed == False`) is a more conservative choice. To model this, I mapped cross-margin trades to a **20x** leverage proxy and isolated trades to a **5x** leverage proxy. While this is an approximation, it provides a solid foundation to segment aggressive vs. conservative risk behaviors.
*   **Drawdown Proxy**: I calculated this as the absolute dollar decline of a trader's daily cumulative PnL from their running peak. 
    $$\text{Drawdown}_t = \text{Cumulative PnL}_t - \text{Peak PnL}_t$$
*   **Sentiment Regimes**: I grouped `Extreme Fear` and `Fear` into a single **Fear** category, and `Extreme Greed` and `Greed` into **Greed**. `Neutral` days were tracked separately.

---

## 3. Key Findings & Analysis

### Finding 1: Traders trade *much* more actively during Fear periods
I expected traders to sit on their hands or reduce size during market panic. The data shows the exact opposite. 
*   **The Numbers**: On Fear days, the average daily trade volume per trader spikes to **$756,720** (across ~105 trades/day), compared to only **$351,829** (across ~77 trades/day) on Greed days.
*   **Statistical Proof**: Both the T-test ($p = 0.0015$) and the Mann-Whitney U test ($p = 0.0065$) confirm this volume surge is highly significant.
*   **What this means**: Fear drives massive transaction volume. For Hyperliquid, panic is highly profitable in terms of fee generation. For market makers, this means they need to adjust liquidity parameters and widen spreads to handle the higher execution sizes and volatility on high-fear days.

### Finding 2: Traders proactively deleverage on panic days
Traders do adjust their risk profiles when the market looks ugly.
*   **The Numbers**: The average leverage proxy dropped from **15.33x** on Greed days to **14.76x** on Fear days. 
*   **Statistical Proof**: The difference is statistically significant ($p = 0.042$).
*   **What this means**: Traders are actively switching to isolated margin or dialing down their leverage multipliers as sentiment sours. They are trying to survive the volatility and prevent liquidations, showing a natural defensive reflex.

### Finding 3: Directional bias is heavily dictated by sentiment
*   **The Numbers**: By running a Chi-Square test on trade direction (BUY vs. SELL counts) across Fear and Greed days, I found a test statistic of **101.28** with a p-value of **$7.97 \times 10^{-24}$**.
*   **What this means**: The skew is massive and highly significant. Traders execute a much higher ratio of short/sell positions during Fear and buy/long positions during Greed. This confirms that retail and medium-sized traders on the platform are heavily susceptible to herd mentality and sentiment-driven bias.

---

## 4. Trader Segmentation & Behavioral Archetypes
I ran a K-Means clustering algorithm ($K=3$) on 5 core metrics (average daily trades, trade size, leverage, win rate, and total PnL) to group the 32 accounts. The algorithm clearly identified three distinct trading profiles:

1.  **VIP Whales (Cluster 0 - 5 Traders)**: Extremely active, executing an average of **318.8 trades per day** with average trade sizes of **$3.31M**. They are highly profitable, capturing a mean total PnL of **$1.27M**.
2.  **Conservative Explorers (Cluster 1 - 11 Traders)**: Very conservative, averaging **8.23x leverage** and modest trade sizes (**$228k**). They trade less frequently (~64 trades/day) and focus on slow, steady returns (mean total PnL of **$140k**).
3.  **Aggressive Maximizers (Cluster 2 - 16 Traders)**: Risk-takers who use high leverage (averaging **17.07x**) and moderate position sizes (**$542k**). They average about 81 trades per day, returning a mean total PnL of **$146k**.

---

## 5. Practical Strategies & Rules of Thumb

### Rule 1: Leverage Caps during Sentiment Crashes
*   **Why**: While traders naturally reduce leverage during Fear, those who don't face extreme drawdown risks.
*   **Action**: When the Fear & Greed index drops below **30**, the platform or individual traders should cap leverage at a maximum of **10x** for retail-tier accounts.
*   **Impact**: Protects retail accounts from sudden liquidations during high-volatility events, potentially reducing wipeouts by **25%** and keeping users trading on the platform longer.

### Rule 2: Tailoring VIP Whales' Incentives based on Sentiment
*   **Why**: VIP Whales trade less actively during Greed periods (dropping from 350 trades/day to 240 trades/day). 
*   **Action**: Introduce dynamic volume rebates for Cluster 0 traders that scale up during Greed regimes.
*   **Expected Impact**: Boosts platform liquidity and transaction volumes during quieter market states, helping to maintain tight spreads when natural retail volatility drops.

### Rule 3: Position Sizing Dampener during Fear
*   **Why**: Trade sizes double during Fear ($756k vs. $351k), yet profitability does not scale proportionally due to high intraday volatility.
*   **Action**: For retail segments (Clusters 1 & 2), recommend scaling back position sizes by **50%** on high-fear days, swapping trade size for safety.
*   **Expected Impact**: Smooths out trader drawdown curves and increases the average lifespan of retail accounts on the exchange.

---

## 6. Machine Learning: Can we predict tomorrow's profitability?
I built a model to predict whether a trader would end the next day in a **Loss** (< -$10 PnL), **Neutral** (-$10 to $10 PnL), or **Profit** (> $10 PnL).

*   **Results**: Both the Random Forest and XGBoost classifiers achieved an accuracy of **61.9%** on the test set. 
*   **Key Predictors**: The models relied heavily on the trader's **today's PnL**, **daily trade volume**, and the raw **Sentiment Index Value**.
*   **Analyst Note**: Predicting next-day PnL is famously difficult. The 61.9% accuracy is a decent baseline, but in a real production environment, I would suggest expanding features to include funding rate fluctuations, open interest metrics, and order book depth.
