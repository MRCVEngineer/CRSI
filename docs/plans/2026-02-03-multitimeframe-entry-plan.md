# Multi-Timeframe CRSI Entry Enhancement Plan

## Objective
Improve the 4H CRSI strategy by using 15min/1H patterns for better entry timing.

## Current Baseline (4H Only)
- Entry: CRSI < 35 (long) / CRSI > 85 (short) + EMA(200) filter
- Exit: CRSI > 65 (long) / CRSI < 50 (short) OR 3 bars max hold
- Performance: $10K → $382K, Sharpe 1.50, MaxDD 31.8%, WR 66.9%

## Implementation Phases

### Phase 1: Data Infrastructure
- [x] Verify 15min and 1H data availability and quality
- [ ] Create multi-timeframe data loader that aligns timestamps
- [ ] Ensure no look-ahead bias (lower TF data must be complete before 4H bar closes)

### Phase 2: Pattern Detection Library
Implement pattern detectors for lower timeframes:
- [ ] Bullish/Bearish Engulfing candles
- [ ] Pin bars (long upper/lower wicks indicating rejection)
- [ ] Failed breakout detection (break + rejection)
- [ ] RSI divergence (price lower low, RSI higher low for longs)
- [ ] Volume spike reversal

### Phase 3: Multi-Timeframe Strategy Engine
- [ ] Core MTF strategy class that:
  1. Monitors 4H for zone entry (CRSI threshold + EMA filter)
  2. When zone triggered, scans lower TF for confirmation
  3. Enters at pattern confirmation (respecting OHLC bounds)
  4. Exits per original 4H rules

### Phase 4: Systematic Testing
Test each pattern independently:
- [ ] Baseline: 4H only (already have: Sharpe 1.50)
- [ ] 4H + 15min Engulfing
- [ ] 4H + 15min Pin Bar
- [ ] 4H + 15min Failed Breakout
- [ ] 4H + 15min RSI Divergence
- [ ] 4H + 1H patterns (same tests)
- [ ] Combined best patterns

### Phase 5: Loosened Zone Testing
- [ ] Expand 4H zone to CRSI < 40 / > 80
- [ ] Test if lower TF patterns can maintain edge with wider zone
- [ ] Compare trade count and risk-adjusted returns

### Phase 6: Walk-Forward Validation
- [ ] 5-fold walk-forward on best configuration
- [ ] Monte Carlo bootstrap for robustness
- [ ] Out-of-sample Sharpe must exceed 0.8

## Success Criteria
- Sharpe Ratio: > 1.50 (current baseline)
- Max Drawdown: < 31.8% (current baseline)
- Win Rate: > 66.9% OR better avg trade
- Walk-forward validation passes

## Live Trading Constraints
- Entry price = confirmation candle close
- Must be achievable within candle's OHLC range
- No fills outside bar's high/low bounds

## Files to Create
1. `src/mtf_data_loader.py` - Multi-timeframe data alignment
2. `src/pattern_detection.py` - Lower TF pattern detectors
3. `src/mtf_strategy.py` - Multi-timeframe strategy engine
4. `src/mtf_backtest.py` - Backtesting with MTF support
5. `src/mtf_analysis.py` - Performance comparison and reporting
