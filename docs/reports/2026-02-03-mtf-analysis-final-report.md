# Multi-Timeframe CRSI Strategy Analysis - Final Report

**Generated:** 2026-02-03
**Asset:** BTCUSDT
**Data Period:** 2017-08-17 to 2026-01-20 (8.4 years)

---

## Executive Summary

We systematically tested whether lower timeframe (15min/1H) patterns could improve the 4H CRSI mean reversion strategy. After extensive testing of:
- 10+ pattern configurations
- Filtering vs. better-entry approaches
- Loosened 4H criteria with LTF filtering
- Walk-forward validation

**Conclusion: The baseline 4H-only strategy is optimal. Multi-timeframe enhancements do NOT improve performance.**

---

## Baseline Performance (4H Only)

| Metric | Value |
|--------|-------|
| Total Return (Compound) | +3,722.7% (38.2x) |
| CAGR | +54.1% |
| Sharpe Ratio | 1.48 |
| Max Drawdown | 16.4% |
| Win Rate | 66.9% |
| Total Trades | 2,622 |
| Walk-Forward OOS Sharpe | 1.27 |

### Strategy Rules
```
Entry:
  LONG:  Price > EMA(200) AND CRSI < 35
  SHORT: Price < EMA(200) AND CRSI > 85

Exit:
  LONG:  CRSI > 65 OR 3 bars held (12h)
  SHORT: CRSI < 50 OR 3 bars held (12h)
```

---

## Multi-Timeframe Testing Results

### Test 1: LTF Pattern Filtering (Strict 4H Criteria)

When 4H signals a zone, require LTF pattern confirmation before entering.

| Configuration | Trades | Return | Sharpe | vs Baseline |
|--------------|--------|--------|--------|-------------|
| Baseline 4H Only | 2,622 | +592% | 1.48 | - |
| 15m Pin Bar | 1,837 | +218% | 1.04 | -30% |
| 15m Engulfing | 1,795 | -8% | -0.00 | -100% |
| 1h Engulfing | 671 | +60% | 0.75 | -49% |
| 1h Pin Bar | 975 | +54% | 0.54 | -64% |

**Finding:** LTF filtering reduces trade count but doesn't improve quality. We miss profitable 4H signals that don't have LTF patterns.

### Test 2: Loosened 4H Criteria + LTF Filtering

Expand 4H zone (CRSI < 40/> 80) and use LTF patterns to filter noise.

| Configuration | Trades | Return | Sharpe |
|--------------|--------|--------|--------|
| Strict 4H Only (35/85) | 2,622 | +592% | 1.48 |
| Loosened 4H Only (40/80) | 3,193 | +490% | 1.25 |
| Loosened + 15m Pin Bar | 2,176 | +244% | 1.02 |
| Very Loose + 15m Pin Bar | 2,478 | +303% | 1.08 |

**Finding:** Loosening criteria degrades performance. Even with LTF filtering, looser criteria underperform strict baseline.

### Test 3: LTF for Better Entry Price (Not Filtering)

Enter on all 4H signals, but use LTF patterns for better entry price within the bar.

| Entry Type | Count | Avg Return | Win Rate |
|------------|-------|------------|----------|
| 4H Close (baseline) | 15 | +2.07% | 60% |
| 15m Pattern | 233 | -1.88% | 21% |
| 1H Pattern | 154 | -1.52% | 22% |

**Finding:** LTF "better entry" is actually WORSE. For mean reversion, the 4H close IS the optimal entry. Patterns within the bar mean entering before the full dip completes.

---

## Walk-Forward Validation

### Baseline 4H Only
| Fold | Period | Trades | Return | Sharpe |
|------|--------|--------|--------|--------|
| 1 | 2017-2019 | 492 | +133% | 2.60 |
| 2 | 2019-2020 | 536 | +21% | 0.74 |
| 3 | 2021-2022 | 480 | +34% | 1.08 |
| 4 | 2022-2024 | 538 | +15% | 0.77 |
| 5 | 2024-2026 | 534 | +23% | 1.19 |

**Avg OOS Sharpe: 1.27 | 100% Profitable Folds | ROBUST**

### Best MTF Config (15m Pin Bar)
| Fold | Period | Return | Sharpe |
|------|--------|--------|--------|
| 1 | 2017-2019 | +64% | 2.30 |
| 2 | 2019-2020 | +24% | 0.89 |
| 3 | 2021-2022 | +21% | 0.72 |
| 4 | 2022-2024 | +5% | 0.33 |
| 5 | 2024-2026 | +1% | 0.12 |

**Avg OOS Sharpe: 0.87 | 100% Profitable but DECLINING**

---

## Why Multi-Timeframe Doesn't Help

### 1. Mean Reversion Mechanics
- CRSI < 35 signals oversold conditions
- The 4H close IS the low point we want to buy
- LTF patterns WITHIN the bar mean entering BEFORE the full dip
- This gives WORSE entries, not better

### 2. Filtering Trade-Off
- LTF confirmation filters out ~30% of 4H signals
- Many filtered signals were PROFITABLE
- Net effect: fewer trades, similar quality = worse total return

### 3. Pattern Reliability on Lower TF
- 15m patterns have high noise
- Engulfing/pin bars on 15m don't predict 4H reversals
- The 4H CRSI already captures the mean reversion edge

### 4. Data Snooping Risk
- More parameters = more overfitting risk
- Baseline has 4 parameters, MTF adds pattern selection
- Simpler model generalizes better

---

## Final Recommendation

**Use the baseline 4H-only strategy:**

```python
# Entry
long_entry = crsi < 35 and price > ema_200
short_entry = crsi > 85 and price < ema_200

# Exit
long_exit = crsi > 65 or bars_held >= 3
short_exit = crsi < 50 or bars_held >= 3
```

**DO NOT ADD:**
- Lower timeframe pattern filtering
- Lower timeframe "better entry" timing
- Loosened criteria with LTF filtering

The 4H CRSI with EMA(200) trend filter is already well-optimized. Adding complexity degrades performance.

---

## Files Created

| File | Purpose |
|------|---------|
| `mtf_data_loader.py` | Multi-timeframe data alignment |
| `pattern_detection.py` | Engulfing, pin bar, failed breakout detectors |
| `mtf_strategy.py` | Multi-timeframe strategy engine |
| `mtf_analysis.py` | Experiment runner and reporting |
| `mtf_loosened_test.py` | Loosened criteria experiments |
| `mtf_better_entry.py` | Better entry timing experiments |

---

## Appendix: All Experiments Summary

| Rank | Configuration | Sharpe | Return | MaxDD |
|------|--------------|--------|--------|-------|
| 1 | **Baseline 4H Only** | **1.48** | +592% | 16.4% |
| 2 | Loosened 4H Only | 1.25 | +490% | 19.4% |
| 3 | Very Loose 4H Only | 1.22 | +546% | 26.1% |
| 4 | Very Loose + 15m PinBar | 1.08 | +303% | 21.9% |
| 5 | 15m PinBar (Strict) | 1.04 | +218% | 18.9% |
| 6 | Loosened + 15m PinBar | 1.02 | +244% | 21.3% |
| 7 | 1h Engulfing | 0.75 | +60% | 17.2% |
| 8 | 15m FailedBreakout | 0.74 | +131% | 20.0% |
| 9 | 1h PinBar | 0.54 | +54% | 16.1% |
| 10 | 15m AllPatterns | -0.01 | -11% | 47.7% |

**The baseline wins across all metrics that matter for live trading.**
