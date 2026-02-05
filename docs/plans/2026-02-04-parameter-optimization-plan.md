# CRSI BB Slope Strategy Parameter Optimization Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Conduct professional-grade parameter optimization for the CRSI BB Slope strategy to maximize risk-adjusted returns while avoiding overfitting.

**Architecture:** Walk-forward optimization with Monte Carlo validation, feature importance testing, and out-of-sample verification.

**Tech Stack:** Python, pandas, numpy, itertools for parameter grid search

---

## Current Baseline

- **Strategy:** CRSI + BB Slope (Scenario B - no SMA200)
- **Parameters:** SMA-30, slope > 0.20%, CRSI 30/70, max hold 15, no price position filter
- **Performance:** Sharpe 1.22, Return 1205% (100% position), Max DD 37.7%

## Parameters to Optimize

| Parameter | Current | Search Range | Step |
|-----------|---------|--------------|------|
| crsi_oversold | 30 | 25-40 | 5 |
| crsi_overbought | 70 | 75-90 | 5 |
| crsi_exit_long | 50 | 50-70 | 5 |
| crsi_exit_short | 50 | 40-50 | 5 |
| max_hold | 15 | 2-10 | 2 |
| ma_type | SMA | SMA, EMA | - |
| ma_period | 30 | 20-50 | 10 |
| slope_threshold | 0.20 | 0.0-0.30 | 0.05 |
| use_price_position | False | True/False | - |
| price_position_long | 0.3 | 0.2-0.5 | 0.1 |
| price_position_short | 0.7 | 0.5-0.8 | 0.1 |

## Optimization Methodology

### Phase 1: Coarse Grid Search
- Test key parameter combinations on full dataset
- Identify promising regions
- ~500-1000 configurations

### Phase 2: Walk-Forward Optimization
- Split data into 5 periods (train/test)
- Optimize on training, validate on test
- Ensures parameters work out-of-sample

### Phase 3: Feature Importance Testing
- Compare with/without BB price position filter
- Statistical test for significance
- Determine if feature adds value

### Phase 4: Final Validation
- Monte Carlo bootstrap (10,000 simulations)
- Parameter sensitivity analysis
- Out-of-sample holdout test

### Phase 5: Fill Realism Verification
- Verify all trades can execute at stated prices
- Check OHLC constraints
- Validate gap handling

---

## Task List

### Task 1: Create Extended Strategy Runner with Asymmetric Exits

**Files:**
- Create: `src/crsi_optimizer.py`

**Description:**
Create a flexible strategy runner that supports:
- Asymmetric CRSI exit thresholds (different for long vs short)
- All BB filter options
- Fill validation checks

### Task 2: Implement Walk-Forward Optimizer

**Files:**
- Modify: `src/crsi_optimizer.py`

**Description:**
Implement walk-forward optimization:
- 5-fold time-series split
- Train on 4 periods, test on 1
- Rotate and average results
- Return stable parameter set

### Task 3: Run Coarse Grid Search

**Files:**
- Create: `results/optimization_coarse_grid.csv`

**Description:**
- Run ~500 parameter combinations
- Record Sharpe, return, max DD, trade count
- Identify top 20 configurations

### Task 4: Run Walk-Forward Validation on Top Configs

**Files:**
- Create: `results/optimization_walkforward.csv`

**Description:**
- Take top 20 from coarse grid
- Run 5-fold walk-forward
- Record OOS performance
- Rank by consistency

### Task 5: Feature Importance - BB Price Position

**Files:**
- Create: `results/feature_importance_bb_position.csv`

**Description:**
- Compare best config WITH vs WITHOUT price position filter
- Statistical significance test
- Determine if feature is necessary

### Task 6: Monte Carlo Validation

**Files:**
- Create: `results/optimization_montecarlo.csv`

**Description:**
- Run 10,000 bootstrap simulations on top 5 configs
- Calculate confidence intervals
- Verify P(Sharpe > 0) > 99%

### Task 7: Final Validation and Report

**Files:**
- Create: `results/final_optimized_strategy_report.txt`
- Modify: `src/strategy.py` (update default parameters)

**Description:**
- Document final parameter recommendations
- Compare to baseline
- Update strategy defaults

---

## Success Criteria

1. **No Overfitting:** Walk-forward OOS Sharpe within 20% of in-sample
2. **Statistical Significance:** Monte Carlo P(Sharpe > 0) > 99%
3. **Improved Performance:** Sharpe > 1.3 OR Max DD < 30%
4. **Robustness:** Consistent across all 5 walk-forward periods
5. **Fill Realism:** All trades verified against OHLC bounds
