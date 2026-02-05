# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Connors RSI (CRSI) mean reversion trading strategy for BTC/ETH on 4-hour timeframes. The strategy buys oversold conditions and shorts overbought conditions, using a trend filter to avoid counter-trend trades.

## Commands

```bash
# Full backtest (BTC + ETH combined)
python src/backtest.py

# Single asset
python src/backtest.py --asset btc
python src/backtest.py --asset eth

# Custom parameters
python src/backtest.py --oversold 25 --overbought 75 --max-hold 20

# Without trend filter (NOT RECOMMENDED - results in losses)
python src/backtest.py --no-filter
```

### Research Scripts

```bash
# Phase 1-4 validation (run in order for full analysis)
python src/phase1_crsi_raw_edge.py          # Test raw CRSI thresholds
python src/phase2_trend_filter_edge.py      # Compare trend filters
python src/phase3_combined_edge.py          # Validate combined strategy
python src/phase4_optimization.py           # Parameter optimization

# Analysis tools
python src/trade_analysis.py                # Deep trade statistics
python src/edge_analysis.py                 # Forward returns analysis
python src/stoploss_optimization.py         # Stop loss testing

# Multi-timeframe research (concluded: 4H-only is optimal)
python src/mtf_analysis.py
```

## Architecture

### Core Data Flow

```
data.py:load_data() → strategy.py:calculate_indicators() → strategy.py:run_strategy() → metrics.py:calculate_metrics()
     ↓                        ↓                                   ↓                            ↓
 OHLC DataFrame          Add CRSI, SMA200                   List[Trade]              Sharpe, DD, WR, etc.
```

### Key Abstractions

| Module | Purpose |
|--------|---------|
| `src/data.py` | Load CSV/Parquet data, normalize to DataFrame with OHLC columns |
| `src/strategy.py` | CRSI calculation, entry/exit logic, returns `List[Trade]` |
| `src/metrics.py` | Sharpe ratio, Monte Carlo bootstrap, walk-forward validation |
| `src/backtest.py` | CLI entry point, orchestrates full backtest with reporting |

### Trade Dataclass

All trade logic uses this structure from `strategy.py`:
```python
@dataclass
class Trade:
    direction: Literal['long', 'short']
    entry_time, entry_price
    exit_time, exit_price, exit_reason
    pnl_pct, bars_held, crsi_at_entry
```

### CRSI Formula

```
CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3
```
- RSI(3): 3-period RSI on close
- StreakRSI(2): RSI of consecutive up/down streak length
- PercentRank(100): Percentile rank of today's return over 100 bars

## Strategy Parameters (OPTIMIZED 2026-02-04)

| Parameter | Default | Purpose |
|-----------|---------|---------|
| crsi_oversold | **35** | Long entry when CRSI < 35 |
| crsi_overbought | **85** | Short entry when CRSI > 85 (more selective) |
| crsi_exit_long | **65** | Exit long when CRSI > 65 (asymmetric) |
| crsi_exit_short | **50** | Exit short when CRSI < 50 |
| max_hold | **3 bars** | Time-based exit (~12 hours at 4H) |
| trend_filter | BB Slope SMA(30) > 0.20% | CRITICAL - filters 80% of bad trades |
| position_size | 1.0 | Full position compounding per trade |

**Key Optimization Insights:**
1. Asymmetric exits (65/50) significantly improve Sharpe
2. Short max_hold (3 bars) reduces risk exposure
3. More selective short entry (CRSI > 85) improves quality
4. BB slope filter is ESSENTIAL - without it, Sharpe drops to 0.56

## Critical Rules

### 1. BB SLOPE FILTER IS MANDATORY

The BB slope filter makes or breaks this strategy:
- **WITH BB Slope filter**: Sharpe 1.56, Return +1,547%, MaxDD 20.4%
- **WITHOUT filter**: Sharpe 0.56, Return +231%, MaxDD 64.6%

Current filter: BB Slope (SMA-30) > 0.20% for longs, < -0.20% for shorts.

### 2. Validated Performance (100% Position Size)

- Total Return: +1,547% over 8.4 years
- Sharpe Ratio: 1.56
- Max Drawdown: 20.4%
- Monte Carlo P(Sharpe > 0): 100%
- 95% CI: [0.93, 2.32] (lower bound > 0.5 confirms strong edge)
- Walk-Forward Consistency: 88% (7/8 periods profitable)

### 3. Multi-Timeframe Research Conclusion

MTF enhancements (15m patterns, 1h filters) DEGRADE performance:
- 4H-only Sharpe: 1.48
- With 15m Pin Bars: 1.04 (-30%)

The baseline 4H-only strategy is optimal. See `docs/reports/` for details.

## Data Format

- **BTC**: `data/BTCUSDT_4h.csv` (Unix timestamp + OHLCV)
- **ETH**: `data/ETHUSDT_4h.parquet` (datetime index + OHLCV)
- **Research**: 15m and 1h data available in `data/`

## Output

Trade logs are written to `results/trades.csv` with columns:
- direction, entry_time, entry_price, exit_time, exit_price
- pnl_pct, bars_held, exit_reason, crsi_at_entry


### Rule 1: Every Fill Must Be Physically Possible

Before writing ANY exit/fill logic, ask: **"Can this fill actually happen given the bar's OHLC?"**

```python
# After calculating exit:
assert exit_price <= bar_high, f"Long exit {exit_price} > bar high {bar_high}"
assert exit_price >= bar_low, f"Exit {exit_price} < bar low {bar_low}"
```

### Rule 2: Stop Prices Must Be Achievable

- **Long position**: Stop must be BELOW current price
- **Short position**: Stop must be ABOVE current price

### Rule 3: Skepticism for "Too Good" Results

**RED FLAGS requiring immediate investigation:**
- Win rate > 80%
- Sharpe ratio > 2.0
- Returns > 3x buy-and-hold
- High percentage of trades at exact profit targets

When results look too good: **ASSUME BUG and prove otherwise.**

