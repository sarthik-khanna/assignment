# Trader Performance vs. Market Sentiment (Hyperliquid)

This project explores how Bitcoin market sentiment (Fear & Greed Index) relates to trader behaviors and profitability on the Hyperliquid perpetual futures exchange. It's built as a complete case study for the Round-0 Data Science/Analytics Internship assignment at Primetrade.ai.

I merged transaction-level logs from 32 distinct accounts (over 211,224 rows) with daily sentiment data to investigate key shifts in trader risk profile and performance.

---

## File Structure

*   `trader_sentiment_analysis.ipynb`: The main submission file. It's a fully documented Jupyter Notebook containing my preprocessing, exploratory analysis, statistical tests, trader segmentation, K-Means clustering, and classification models.
*   `internship_report.md`: A structured summary report explaining my findings, statistical evidence, and practical trading strategies.
*   `run_analysis.py`: A master Python script that executes the entire analytical pipeline and outputs charts and datasets.
*   `download_data.py`: A simple utility script to download the datasets from the Google Drive links.
*   `create_notebook.py`: A programmatic utility I used to build/update the Jupyter Notebook cells.
*   `charts/`: Publication-quality plots comparing behaviors, performance, segments, and clusters.
*   `data_outputs/`: Output CSV files containing aggregated daily metrics, statistical test parameters, and clustering descriptions.

---

## Getting Started

### 1. Requirements
Install the necessary python packages:
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost requests
```

### 2. Pulling the Data
If the raw datasets are missing, run the download script:
```bash
python download_data.py
```
This downloads `btc_sentiment.csv` and the larger `trader_data.csv` into your workspace.

### 3. Re-Running the Analysis
You can execute the entire processing pipeline and recreate all charts by running:
```bash
python run_analysis.py
```
To rebuild the notebook file programmatically:
```bash
python create_notebook.py
```

---

## Core Analytical Insights

*   **Activity spikes during Fear**: Traders trade significantly more volume (**$756,720** in Fear vs. **$351,829** in Greed, $p=0.001$) and trade more frequently during Fear regimes, reflecting high panic-trading activity.
*   **Defensive Risk Scaling**: Traders reduce leverage slightly but statistically on high-fear days (dropping from **15.33x** average leverage proxy in Greed to **14.76x** in Fear, $p=0.042$).
*   **Behavioral Skews**: A Chi-Square test confirms that trading side (BUY/SELL ratio) is strongly dependent on market sentiment ($p = 7.97 \times 10^{-24}$), with traders executing far more sell orders during Fear periods.
