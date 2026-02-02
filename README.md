# Connors RSI (CRSI) Mean Reversion Strategy

A well-documented mean reversion trading strategy based on Larry Connors' research, adapted for cryptocurrency markets (BTC/ETH).

## Overview

The Connors RSI (CRSI) is a composite indicator that combines three components:
1. **RSI(3)**: 3-period Relative Strength Index
2. **StreakRSI(2)**: RSI of consecutive up/down day streak
3. **PercentRank(100)**: Where today's return ranks vs last 100 periods

**CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3**

## Performance Summary

| Metric | BTC | ETH | Combined |
|--------|-----|-----|----------|
| Total Trades | 1,758 | 1,785 | 3,543 |
| Win Rate | 70.2% | 68.4% | 69.3% |
| Total Return | 193.5% | 195.5% | 767.4% |
| Sharpe Ratio | 0.94 | 0.77 | 1.01 |
| Max Drawdown | 16.2% | 24.9% | 33.2% |
| Profit Factor | 1.23 | 1.18 | 1.20 |

### Statistical Validation
- **Monte Carlo P(Sharpe > 0): 99.9%** - Strong evidence of real edge
- **95% Confidence Interval: [0.46, 1.90]** - Lower bound > 0 confirms edge
- **Walk-Forward Consistency: 100%** - Profitable in all test periods

## Strategy Rules

### Entry Conditions
- **LONG**: CRSI < 30 AND Price > SMA(200)
- **SHORT**: CRSI > 70 AND Price < SMA(200)

### Exit Conditions
- **Signal Exit**: CRSI crosses 50 (mean reversion complete)
- **Time Exit**: Maximum 15 bars (~2.5 days at 4H)

### Critical: Trend Filter
The trend filter (SMA 200) is **critical** for this strategy:
- **With filter**: Sharpe 0.94, Return +193%
- **Without filter**: Sharpe -0.12, Return -38%

## Installation

```bash
# Clone the repository
git clone https://github.com/MRCVEngineer/CRSI.git
cd CRSI

# Install dependencies
pip install -r requirements.txt

# Place your data files in data/
# - BTCUSDT_4h.csv
# - ETHUSDT_4h.parquet
```

## Usage

### Run Backtest
```bash
# Full backtest on all assets
python src/backtest.py

# Single asset
python src/backtest.py --asset btc

# Custom parameters
python src/backtest.py --oversold 25 --overbought 75 --max-hold 20

# Without trend filter (not recommended)
python src/backtest.py --no-filter
```

### TradingView
Import `pinescript/crsi_strategy_v5.pine` into TradingView for live trading.

## Project Structure

```
CRSI/
├── data/                   # OHLC data files
│   ├── BTCUSDT_4h.csv
│   └── ETHUSDT_4h.parquet
├── src/
│   ├── strategy.py         # CRSI strategy implementation
│   ├── metrics.py          # Performance metrics calculation
│   ├── data.py             # Data loading utilities
│   └── backtest.py         # Main backtest runner
├── pinescript/
│   └── crsi_strategy_v5.pine  # TradingView strategy
├── results/                # Backtest results
├── requirements.txt
└── README.md
```

## References

- Connors, L. & Alvarez, C. (2008). "Short-Term Trading Strategies That Work"
- [Quantified Strategies - Connors RSI](https://www.quantifiedstrategies.com/connors-rsi/)
- [StockCharts - RSI(2)](https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2)

## Disclaimer

This software is for educational purposes only. Past performance does not guarantee future results. Trading cryptocurrencies involves substantial risk of loss.

## License

MIT License
