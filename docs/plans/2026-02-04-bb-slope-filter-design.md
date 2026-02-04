# Bollinger Band Slope Trend Filter Experiment

**Date:** 2026-02-04
**Status:** Design Approved
**Asset:** BTC (crypto, 24/7 market)

## Objective

Test whether Bollinger Band middle band slope can improve the CRSI mean reversion strategy as:
1. An additional filter (combined with existing SMA200)
2. A replacement filter (instead of SMA200)

## Hypothesis

For mean reversion:
- **Long**: Positive slope (trend turning up) + price near lower band = better entry timing
- **Short**: Negative slope (trend turning down) + price near upper band = better entry timing

## Indicator Definition

```python
BB_Middle = MA(close, period)          # MA type: SMA, EMA, or WMA
BB_Slope = (BB_Middle - BB_Middle.shift(1)) / BB_Middle.shift(1) * 100  # % change
BB_Upper = BB_Middle + 2 * StdDev(close, period)
BB_Lower = BB_Middle - 2 * StdDev(close, period)
Price_Position = (close - BB_Lower) / (BB_Upper - BB_Lower)  # 0=lower band, 1=upper band
```

## Parameter Grid

| Parameter | Values | Count |
|-----------|--------|-------|
| MA Type | SMA, EMA, WMA | 3 |
| MA Period | 10, 14, 20, 30, 50 | 5 |
| Slope Threshold | 0%, 0.05%, 0.1%, 0.2% | 4 |
| Price Position Filter | None, Enabled (<0.3 long, >0.7 short) | 2 |

**Total: 120 configurations**

## Test Scenarios

### Scenario A: BB Slope as ADDITIONAL Filter
- Keep SMA200 trend filter
- Add BB slope condition
- Long: CRSI < 30 AND price > SMA200 AND BB_slope > threshold
- Short: CRSI > 70 AND price < SMA200 AND BB_slope < -threshold

### Scenario B: BB Slope as ONLY Filter
- Remove SMA200 filter
- Long: CRSI < 30 AND BB_slope > threshold
- Short: CRSI > 70 AND BB_slope < -threshold

### Scenario C: BB Slope + Price Position
- Combined filter using both slope and price position in bands
- Long: BB_slope > threshold AND price_position < 0.3
- Short: BB_slope < -threshold AND price_position > 0.7

## Baseline Comparisons

1. **Current SMA200 filter**: Sharpe ~0.94, Return +193%
2. **No filter**: Sharpe ~-0.12, Return -38%

## Metrics (Aligned with existing metrics.py)

- Sharpe Ratio (annualized sqrt(365) for crypto)
- Total Return %
- Win Rate %
- Max Drawdown %
- Total Trades
- Profit Factor
- Avg Bars Held

## Statistical Validation (Top 5 configs)

- Monte Carlo: 1,000 simulations, P(Sharpe > 0), 95% CI
- Walk-Forward: 5 folds, out-of-sample consistency

## Overfitting Guards

- Flag configs with <50 trades as unreliable
- Compare in-sample vs out-of-sample degradation
- Check parameter stability (is best config isolated or in stable region?)

## Deliverables

1. Full grid results CSV (120 rows)
2. Scenario comparison summary table
3. Top 5 configurations detailed analysis
4. Statistical validation report
5. Final recommendation with confidence level
