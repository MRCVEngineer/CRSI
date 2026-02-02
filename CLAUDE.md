# CRSI Strategy - Claude Code Configuration

## Project Overview

This is the Connors RSI (CRSI) mean reversion trading strategy for BTC/ETH.

## Strategy Configuration

**Algorithm:** Connors RSI Mean Reversion

**Parameters:**
- **CRSI Oversold:** 30 (enter long when CRSI < 30)
- **CRSI Overbought:** 70 (enter short when CRSI > 70)
- **Exit Threshold:** 50 (exit when CRSI crosses 50)
- **Max Hold Bars:** 15 (~2.5 days at 4H)
- **Trend Filter:** ON (CRITICAL - price > SMA200 for longs)
- **Position Size:** 50% per trade

**CRSI Formula:**
```
CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3
```

## Critical Rules

### 1. TREND FILTER IS MANDATORY
The trend filter is the difference between profit and loss:
- WITH filter: Sharpe 0.94, Return +193%
- WITHOUT filter: Sharpe -0.12, Return -38%

Never run this strategy without the trend filter.

### 2. Validated Performance
- Monte Carlo P(Sharpe > 0): 99.9%
- 95% CI: [0.46, 1.90]
- Walk-Forward Consistency: 100%

## Key Files

- `src/strategy.py` - CRSI strategy implementation
- `src/metrics.py` - Performance metrics (Sharpe, Monte Carlo, etc.)
- `src/backtest.py` - Main backtest runner
- `pinescript/crsi_strategy_v5.pine` - TradingView version

## Running the Strategy

```bash
# Full backtest
python src/backtest.py

# Single asset
python src/backtest.py --asset btc

# Custom parameters
python src/backtest.py --oversold 25 --max-hold 20
```

## Environment

- Windows
- Python 3.x
- Dependencies: pandas, numpy, pyarrow
