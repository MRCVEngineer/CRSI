# Comprehensive CRSI Edge Analysis Plan

## Objective
Systematically identify and validate edges in CRSI indicator and trend filters, then combine them into an optimal trading algorithm.

## Phase 1: Raw CRSI Edge Testing

### 1.1 Oversold Thresholds
Test CRSI < {5, 10, 15, 20, 25, 30} for forward returns at {1, 2, 4, 8, 12} bars (4H timeframe = 4, 8, 16, 32, 48 hours)

### 1.2 Overbought Thresholds
Test CRSI > {95, 90, 85, 80, 75, 70} for forward returns at {1, 2, 4, 8, 12} bars

### 1.3 Statistical Methods
- T-test vs zero (is return significantly different from 0?)
- T-test vs baseline (is return significantly different from non-signal periods?)
- Cohen's d effect size
- 95% confidence intervals
- Bootstrap resampling for robustness
- Multiple testing correction (Bonferroni/FDR)

### 1.4 Deliverables
- Heatmap: CRSI threshold vs horizon showing mean returns
- Heatmap: CRSI threshold vs horizon showing p-values
- Table of statistically significant edges

## Phase 2: Trend Filter Edge Testing

### 2.1 Filters to Test
1. **SMA-based**: Price > SMA(200), SMA(100), SMA(50)
2. **EMA-based**: Price > EMA(200), EMA(100), EMA(50)
3. **Linear Regression**: Slope of LR(50), LR(100), LR(200) > 0
4. **ADX**: ADX(14) > 25 indicates trending market
5. **Moving Average Crossover**: SMA(50) > SMA(200) (Golden Cross)
6. **Supertrend**: Standard Supertrend indicator
7. **Hull MA Slope**: HMA direction
8. **Price Channel**: Price above midpoint of Donchian Channel

### 2.2 Test Methodology
For each filter, test:
- Forward returns when filter = BULLISH (expecting positive returns)
- Forward returns when filter = BEARISH (expecting negative returns)
- Same horizons: 1, 2, 4, 8, 12 bars

### 2.3 Deliverables
- Comparison table of all trend filters
- Best performing filter(s) identified
- Statistical significance of each filter's edge

## Phase 3: Combined Strategy Testing

### 3.1 Combination Logic
Based on Phase 1 & 2 findings, test combinations:
- If CRSI shows MOMENTUM edge: LONG when CRSI high + uptrend
- If CRSI shows MEAN REVERSION edge: LONG when CRSI low + uptrend
- Test both approaches with best trend filter

### 3.2 Strategy Variations
1. **Momentum Strategy**: Trade WITH CRSI direction in trend direction
2. **Mean Reversion Strategy**: Trade AGAINST CRSI direction in trend direction
3. **Hybrid**: Different rules for different CRSI extremes

### 3.3 Validation
- Walk-forward analysis (5 periods)
- Monte Carlo bootstrap (10,000 simulations)
- Parameter sensitivity analysis
- Live trading feasibility check (gap fill validation)

## Phase 4: Final Deliverables

1. Comprehensive report with all findings
2. Optimal strategy implementation
3. PineScript for TradingView
4. Trade list for verification

## Success Criteria
- At least one combination shows Sharpe > 0.5 with p < 0.01
- Walk-forward consistency > 60%
- Monte Carlo P(Sharpe > 0) > 95%
- All trades must be fillable in live trading
