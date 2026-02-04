# Bollinger Band Slope Filter Experiment - Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Test whether Bollinger Band middle band slope can improve the CRSI mean reversion strategy as an additional or replacement trend filter.

**Architecture:** Single Python script (`src/bb_slope_experiment.py`) that reuses existing `data.py`, `strategy.py`, and `metrics.py` modules. Grid search over 120 parameter combinations across 3 test scenarios, with statistical validation on top performers.

**Tech Stack:** Python, pandas, numpy, existing CRSI infrastructure (metrics.py for Sharpe/MC/WF)

---

## Task 1: Create BB Slope Indicator Functions

**Files:**
- Create: `src/bb_slope_experiment.py`

**Step 1: Create file with imports and MA helper functions**

```python
"""
Bollinger Band Slope Trend Filter Experiment
================================================================================
Tests BB middle band slope as a trend filter for CRSI mean reversion strategy.

Experiment Design:
- Scenario A: BB slope as ADDITIONAL filter (with SMA200)
- Scenario B: BB slope as ONLY filter (replacing SMA200)
- Scenario C: BB slope + price position filter

Parameter Grid: 120 configurations
- MA Type: SMA, EMA, WMA
- MA Period: 10, 14, 20, 30, 50
- Slope Threshold: 0%, 0.05%, 0.1%, 0.2%
- Price Position: None, Enabled
================================================================================
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Tuple, Literal
from itertools import product
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade
from metrics import calculate_metrics, run_monte_carlo, run_walk_forward

project_root = Path(__file__).parent.parent


# =============================================================================
# MA CALCULATION HELPERS
# =============================================================================

def calc_sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=period).mean()


def calc_ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def calc_wma(series: pd.Series, period: int) -> pd.Series:
    """Weighted Moving Average."""
    weights = np.arange(1, period + 1)
    return series.rolling(window=period).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def get_ma_func(ma_type: str):
    """Get MA calculation function by type."""
    ma_funcs = {
        'SMA': calc_sma,
        'EMA': calc_ema,
        'WMA': calc_wma
    }
    return ma_funcs[ma_type]
```

**Step 2: Add BB indicator calculation function**

```python
def calculate_bb_indicators(df: pd.DataFrame, ma_type: str, period: int) -> pd.DataFrame:
    """
    Calculate Bollinger Band indicators for given MA type and period.

    Returns DataFrame with columns:
    - bb_middle: Middle band (MA of close)
    - bb_upper: Upper band (middle + 2*std)
    - bb_lower: Lower band (middle - 2*std)
    - bb_slope: Slope of middle band (% change)
    - bb_price_position: Price position within bands (0=lower, 1=upper)
    """
    df = df.copy()

    # Calculate middle band
    ma_func = get_ma_func(ma_type)
    df['bb_middle'] = ma_func(df['close'], period)

    # Calculate standard deviation for bands
    df['bb_std'] = df['close'].rolling(window=period).std()

    # Upper and lower bands (2 standard deviations)
    df['bb_upper'] = df['bb_middle'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_middle'] - 2 * df['bb_std']

    # Slope of middle band (percentage change from previous bar)
    df['bb_slope'] = (df['bb_middle'] - df['bb_middle'].shift(1)) / df['bb_middle'].shift(1) * 100

    # Price position within bands (0 = at lower band, 1 = at upper band)
    band_width = df['bb_upper'] - df['bb_lower']
    df['bb_price_position'] = (df['close'] - df['bb_lower']) / band_width.replace(0, np.nan)

    # Clip price position to [0, 1] range (can exceed during extreme moves)
    df['bb_price_position'] = df['bb_price_position'].clip(0, 1)

    return df
```

**Step 3: Verify indicator calculation is correct**

Run manual verification:
```bash
python -c "
import pandas as pd
from src.data import load_data
from src.bb_slope_experiment import calculate_bb_indicators

df = load_data('btc')
df = calculate_bb_indicators(df, 'SMA', 20)
print('BB Middle (last 5):')
print(df['bb_middle'].tail())
print('BB Slope (last 5):')
print(df['bb_slope'].tail())
print('BB Price Position (last 5):')
print(df['bb_price_position'].tail())
print('Sanity check - slope should be small %:')
print(f'Slope range: {df[\"bb_slope\"].min():.4f}% to {df[\"bb_slope\"].max():.4f}%')
"
```

Expected: BB middle should be ~close price, slope should be small percentages (typically -1% to +1%), price position should be 0-1.

---

## Task 2: Create Strategy Runner with BB Filter

**Files:**
- Modify: `src/bb_slope_experiment.py`

**Step 1: Add configuration dataclass**

```python
@dataclass
class BBFilterConfig:
    """Configuration for BB slope filter experiment."""
    ma_type: Literal['SMA', 'EMA', 'WMA'] = 'SMA'
    ma_period: int = 20
    slope_threshold: float = 0.0  # Percentage threshold (0 = any positive/negative)
    use_price_position: bool = False
    price_position_long: float = 0.3  # Long when price < this (near lower band)
    price_position_short: float = 0.7  # Short when price > this (near upper band)

    # Strategy base params
    crsi_oversold: float = 30.0
    crsi_overbought: float = 70.0
    max_hold: int = 15

    def __str__(self):
        pos_str = f"_pos{self.price_position_long:.1f}" if self.use_price_position else ""
        return f"{self.ma_type}({self.ma_period})_thresh{self.slope_threshold:.2f}{pos_str}"
```

**Step 2: Add strategy runner for Scenario A (additional filter)**

```python
def run_strategy_scenario_a(df: pd.DataFrame, config: BBFilterConfig) -> List[Trade]:
    """
    Scenario A: BB slope as ADDITIONAL filter (combined with SMA200).

    Entry:
    - Long: CRSI < 30 AND price > SMA200 AND bb_slope > threshold
    - Short: CRSI > 70 AND price < SMA200 AND bb_slope < -threshold

    If use_price_position:
    - Long also requires: bb_price_position < 0.3
    - Short also requires: bb_price_position > 0.7
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        # Skip if indicators not ready
        if pd.isna(row['crsi']) or pd.isna(row['sma_200']) or pd.isna(row['bb_slope']):
            continue

        price = row['close']
        crsi = row['crsi']
        sma_200 = row['sma_200']
        bb_slope = row['bb_slope']
        bb_pos = row['bb_price_position']

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                if crsi > 50 or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > 50 else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:  # short
                if crsi < 50 or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi < 50 else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            continue

        # New entry conditions
        if current_trade is None:
            # LONG: CRSI oversold + uptrend (SMA200) + positive BB slope
            long_base = (crsi < config.crsi_oversold and
                        price > sma_200 and
                        bb_slope > config.slope_threshold)

            # SHORT: CRSI overbought + downtrend (SMA200) + negative BB slope
            short_base = (crsi > config.crsi_overbought and
                         price < sma_200 and
                         bb_slope < -config.slope_threshold)

            # Add price position filter if enabled
            if config.use_price_position:
                long_cond = long_base and bb_pos < config.price_position_long
                short_cond = short_base and bb_pos > config.price_position_short
            else:
                long_cond = long_base
                short_cond = short_base

            if long_cond:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )
            elif short_cond:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

    # Close open trade at end
    if current_trade is not None:
        last_row = df.iloc[-1]
        current_trade.exit_time = last_row.name
        current_trade.exit_price = last_row['close']
        current_trade.exit_reason = 'end'
        if current_trade.direction == 'long':
            current_trade.pnl_pct = (last_row['close'] - current_trade.entry_price) / current_trade.entry_price * 100
        else:
            current_trade.pnl_pct = (current_trade.entry_price - last_row['close']) / current_trade.entry_price * 100
        trades.append(current_trade)

    return trades
```

**Step 3: Add strategy runner for Scenario B (BB only filter)**

```python
def run_strategy_scenario_b(df: pd.DataFrame, config: BBFilterConfig) -> List[Trade]:
    """
    Scenario B: BB slope as ONLY filter (replacing SMA200).

    Entry:
    - Long: CRSI < 30 AND bb_slope > threshold
    - Short: CRSI > 70 AND bb_slope < -threshold

    If use_price_position:
    - Long also requires: bb_price_position < 0.3
    - Short also requires: bb_price_position > 0.7
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        if pd.isna(row['crsi']) or pd.isna(row['bb_slope']):
            continue

        price = row['close']
        crsi = row['crsi']
        bb_slope = row['bb_slope']
        bb_pos = row['bb_price_position']

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                if crsi > 50 or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > 50 else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:
                if crsi < 50 or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi < 50 else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            continue

        # New entry - BB slope filter ONLY (no SMA200)
        if current_trade is None:
            long_base = (crsi < config.crsi_oversold and bb_slope > config.slope_threshold)
            short_base = (crsi > config.crsi_overbought and bb_slope < -config.slope_threshold)

            if config.use_price_position:
                long_cond = long_base and bb_pos < config.price_position_long
                short_cond = short_base and bb_pos > config.price_position_short
            else:
                long_cond = long_base
                short_cond = short_base

            if long_cond:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )
            elif short_cond:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

    # Close open trade at end
    if current_trade is not None:
        last_row = df.iloc[-1]
        current_trade.exit_time = last_row.name
        current_trade.exit_price = last_row['close']
        current_trade.exit_reason = 'end'
        if current_trade.direction == 'long':
            current_trade.pnl_pct = (last_row['close'] - current_trade.entry_price) / current_trade.entry_price * 100
        else:
            current_trade.pnl_pct = (current_trade.entry_price - last_row['close']) / current_trade.entry_price * 100
        trades.append(current_trade)

    return trades
```

---

## Task 3: Implement Grid Search

**Files:**
- Modify: `src/bb_slope_experiment.py`

**Step 1: Add grid search function**

```python
def run_grid_search(df: pd.DataFrame, scenario: str = 'A') -> pd.DataFrame:
    """
    Run exhaustive grid search over all BB slope configurations.

    Parameters:
    - scenario: 'A' (additional), 'B' (only), 'C' (with price position)

    Returns DataFrame with results for each configuration.
    """
    # Parameter grid
    ma_types = ['SMA', 'EMA', 'WMA']
    ma_periods = [10, 14, 20, 30, 50]
    slope_thresholds = [0.0, 0.05, 0.1, 0.2]
    use_price_positions = [False] if scenario != 'C' else [True]

    # For scenario C, we test with price position enabled
    if scenario == 'C':
        use_price_positions = [True]
    else:
        use_price_positions = [False]

    total_configs = len(ma_types) * len(ma_periods) * len(slope_thresholds) * len(use_price_positions)
    print(f"Testing {total_configs} configurations for Scenario {scenario}...")

    results = []
    config_num = 0

    for ma_type, period, threshold, use_pos in product(ma_types, ma_periods, slope_thresholds, use_price_positions):
        config_num += 1
        if config_num % 20 == 0:
            print(f"  Progress: {config_num}/{total_configs}")

        # Calculate BB indicators for this config
        df_bb = calculate_bb_indicators(df.copy(), ma_type, period)

        # Create config
        config = BBFilterConfig(
            ma_type=ma_type,
            ma_period=period,
            slope_threshold=threshold,
            use_price_position=use_pos
        )

        # Run appropriate scenario
        if scenario == 'A':
            trades = run_strategy_scenario_a(df_bb, config)
        else:  # B or C
            trades = run_strategy_scenario_b(df_bb, config)

        # Calculate metrics using existing metrics.py
        metrics = calculate_metrics(trades)

        results.append({
            'scenario': scenario,
            'ma_type': ma_type,
            'ma_period': period,
            'slope_threshold': threshold,
            'use_price_position': use_pos,
            'config_str': str(config),
            'total_trades': metrics['total_trades'],
            'win_rate': metrics['win_rate'],
            'total_return': metrics['total_return'],
            'sharpe': metrics['sharpe'],
            'max_dd': metrics['max_dd'],
            'profit_factor': metrics['profit_factor'],
            'avg_pnl': metrics['avg_pnl'],
            'avg_bars': metrics['avg_bars'],
            'long_trades': metrics['long_trades'],
            'short_trades': metrics['short_trades']
        })

    return pd.DataFrame(results)
```

---

## Task 4: Add Baseline Comparison and Reporting

**Files:**
- Modify: `src/bb_slope_experiment.py`

**Step 1: Add baseline calculation function**

```python
def run_baseline_strategies(df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Run baseline strategies for comparison.

    Returns dict with:
    - 'sma200_filter': Current strategy with SMA200 filter
    - 'no_filter': Strategy without any trend filter
    """
    from strategy import run_strategy

    # Baseline 1: Current SMA200 filter
    trades_sma200 = run_strategy(df, use_trend_filter=True)
    metrics_sma200 = calculate_metrics(trades_sma200)

    # Baseline 2: No filter
    trades_nofilter = run_strategy(df, use_trend_filter=False)
    metrics_nofilter = calculate_metrics(trades_nofilter)

    return {
        'sma200_filter': {
            'trades': trades_sma200,
            'metrics': metrics_sma200
        },
        'no_filter': {
            'trades': trades_nofilter,
            'metrics': metrics_nofilter
        }
    }
```

**Step 2: Add comprehensive reporting function**

```python
def print_comparison_report(baseline: Dict, scenario_results: Dict[str, pd.DataFrame],
                            top_configs: Dict[str, pd.DataFrame]):
    """Print comprehensive comparison report."""

    print("\n" + "=" * 100)
    print("BOLLINGER BAND SLOPE FILTER EXPERIMENT - RESULTS")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Baseline metrics
    print("\n" + "=" * 100)
    print("BASELINE COMPARISON")
    print("=" * 100)

    print(f"\n{'Strategy':<30} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8} {'PF':>8}")
    print("-" * 90)

    sma_m = baseline['sma200_filter']['metrics']
    print(f"{'Current (SMA200 filter)':<30} {sma_m['total_trades']:>8} {sma_m['total_return']:>+9.1f}% "
          f"{sma_m['sharpe']:>8.2f} {sma_m['win_rate']:>7.1f}% {sma_m['max_dd']:>7.1f}% {sma_m['profit_factor']:>8.2f}")

    no_m = baseline['no_filter']['metrics']
    print(f"{'No Filter (reference)':<30} {no_m['total_trades']:>8} {no_m['total_return']:>+9.1f}% "
          f"{no_m['sharpe']:>8.2f} {no_m['win_rate']:>7.1f}% {no_m['max_dd']:>7.1f}% {no_m['profit_factor']:>8.2f}")

    # Results by scenario
    for scenario_name, results_df in scenario_results.items():
        print(f"\n" + "=" * 100)
        print(f"SCENARIO {scenario_name} RESULTS")
        print("=" * 100)

        # Filter for min trades
        valid = results_df[results_df['total_trades'] >= 50].copy()

        if valid.empty:
            print("No configurations with >= 50 trades")
            continue

        # Summary stats
        print(f"\nTotal configurations: {len(results_df)}")
        print(f"Valid configurations (>=50 trades): {len(valid)}")
        print(f"Best Sharpe: {valid['sharpe'].max():.2f}")
        print(f"Best Return: {valid['total_return'].max():.1f}%")

        # Top 10 by Sharpe
        print(f"\n--- TOP 10 BY SHARPE (Scenario {scenario_name}) ---")
        top10 = valid.nlargest(10, 'sharpe')

        print(f"\n{'Config':<25} {'Trades':>7} {'Return%':>9} {'Sharpe':>7} {'WinRate':>8} {'MaxDD%':>7} {'PF':>6}")
        print("-" * 80)

        for _, row in top10.iterrows():
            config_short = f"{row['ma_type']}({row['ma_period']})/{row['slope_threshold']:.2f}"
            print(f"{config_short:<25} {row['total_trades']:>7} {row['total_return']:>+8.1f}% "
                  f"{row['sharpe']:>7.2f} {row['win_rate']:>7.1f}% {row['max_dd']:>6.1f}% {row['profit_factor']:>6.2f}")

    # Best overall comparison
    print("\n" + "=" * 100)
    print("BEST CONFIGURATION PER SCENARIO vs BASELINE")
    print("=" * 100)

    print(f"\n{'Strategy':<35} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'MaxDD%':>8} {'vs SMA200':>12}")
    print("-" * 95)

    # Baseline
    print(f"{'BASELINE: SMA200 Filter':<35} {sma_m['total_trades']:>8} {sma_m['total_return']:>+9.1f}% "
          f"{sma_m['sharpe']:>8.2f} {sma_m['max_dd']:>7.1f}% {'---':>12}")

    for scenario_name, top_df in top_configs.items():
        if top_df.empty:
            continue
        best = top_df.iloc[0]
        sharpe_diff = best['sharpe'] - sma_m['sharpe']
        config_str = f"Scenario {scenario_name}: {best['ma_type']}({best['ma_period']})/{best['slope_threshold']:.2f}"

        print(f"{config_str:<35} {best['total_trades']:>8} {best['total_return']:>+9.1f}% "
              f"{best['sharpe']:>8.2f} {best['max_dd']:>7.1f}% {sharpe_diff:>+11.2f}")
```

---

## Task 5: Add Statistical Validation for Top Configs

**Files:**
- Modify: `src/bb_slope_experiment.py`

**Step 1: Add validation function for top configurations**

```python
def validate_top_configs(df: pd.DataFrame, top_configs: List[Tuple[str, BBFilterConfig]],
                         n_mc_sims: int = 1000) -> pd.DataFrame:
    """
    Run Monte Carlo and Walk-Forward validation on top configurations.
    """
    print("\n" + "=" * 100)
    print("STATISTICAL VALIDATION OF TOP CONFIGURATIONS")
    print("=" * 100)

    validation_results = []

    for scenario, config in top_configs:
        print(f"\nValidating: Scenario {scenario} - {config}")

        # Recalculate BB indicators
        df_bb = calculate_bb_indicators(df.copy(), config.ma_type, config.ma_period)

        # Run strategy
        if scenario == 'A':
            trades = run_strategy_scenario_a(df_bb, config)
        else:
            trades = run_strategy_scenario_b(df_bb, config)

        # Basic metrics
        metrics = calculate_metrics(trades)

        # Monte Carlo
        mc = run_monte_carlo(trades, n_sims=n_mc_sims)

        # Walk-Forward (need to pass strategy function)
        def strategy_func(test_df, **kwargs):
            test_df_bb = calculate_bb_indicators(test_df.copy(), config.ma_type, config.ma_period)
            if scenario == 'A':
                return run_strategy_scenario_a(test_df_bb, config)
            else:
                return run_strategy_scenario_b(test_df_bb, config)

        wf = run_walk_forward(df_bb, strategy_func, n_splits=5)

        validation_results.append({
            'scenario': scenario,
            'config': str(config),
            'ma_type': config.ma_type,
            'ma_period': config.ma_period,
            'slope_threshold': config.slope_threshold,
            'total_trades': metrics['total_trades'],
            'sharpe': metrics['sharpe'],
            'total_return': metrics['total_return'],
            'max_dd': metrics['max_dd'],
            'mc_p_positive': mc['p_positive'],
            'mc_sharpe_ci_low': mc['sharpe_ci_low'],
            'mc_sharpe_ci_high': mc['sharpe_ci_high'],
            'wf_avg_sharpe': wf['avg_sharpe'],
            'wf_consistency': wf['consistency']
        })

        print(f"  Sharpe: {metrics['sharpe']:.2f}")
        print(f"  MC P(Sharpe>0): {mc['p_positive']:.1f}%")
        print(f"  MC 95% CI: [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]")
        print(f"  WF Consistency: {wf['consistency']:.0f}%")

    return pd.DataFrame(validation_results)
```

---

## Task 6: Create Main Entry Point

**Files:**
- Modify: `src/bb_slope_experiment.py`

**Step 1: Add main function**

```python
def main():
    """Main entry point for BB slope filter experiment."""
    print("=" * 100)
    print("BOLLINGER BAND SLOPE TREND FILTER EXPERIMENT")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nHypothesis: BB middle band slope can improve CRSI mean reversion timing")
    print("Testing 120 configurations across 3 scenarios\n")

    # Load and prepare data
    print("Loading BTC 4H data...")
    df = load_data('btc')
    df = calculate_indicators(df)  # Adds CRSI and SMA200
    print(f"Data: {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}")

    # Run baselines
    print("\n--- Running Baseline Strategies ---")
    baseline = run_baseline_strategies(df)

    # Run grid search for each scenario
    scenario_results = {}

    print("\n--- Scenario A: BB Slope as ADDITIONAL Filter (with SMA200) ---")
    scenario_results['A'] = run_grid_search(df, scenario='A')

    print("\n--- Scenario B: BB Slope as ONLY Filter (replacing SMA200) ---")
    scenario_results['B'] = run_grid_search(df, scenario='B')

    print("\n--- Scenario C: BB Slope + Price Position Filter ---")
    scenario_results['C'] = run_grid_search(df, scenario='C')

    # Get top configs per scenario
    top_configs_df = {}
    for scenario, results_df in scenario_results.items():
        valid = results_df[results_df['total_trades'] >= 50]
        if not valid.empty:
            top_configs_df[scenario] = valid.nlargest(5, 'sharpe')
        else:
            top_configs_df[scenario] = pd.DataFrame()

    # Print comparison report
    print_comparison_report(baseline, scenario_results, top_configs_df)

    # Statistical validation on top 5 overall
    print("\n--- Selecting Top 5 Configurations for Deep Validation ---")
    all_valid = pd.concat([
        df.assign(scenario=s) for s, df in scenario_results.items()
    ])
    all_valid = all_valid[all_valid['total_trades'] >= 50]
    top5_overall = all_valid.nlargest(5, 'sharpe')

    # Build config objects for validation
    configs_to_validate = []
    for _, row in top5_overall.iterrows():
        config = BBFilterConfig(
            ma_type=row['ma_type'],
            ma_period=int(row['ma_period']),
            slope_threshold=row['slope_threshold'],
            use_price_position=row['use_price_position']
        )
        configs_to_validate.append((row['scenario'], config))

    validation_df = validate_top_configs(df, configs_to_validate)

    # Print validation results
    print("\n" + "=" * 100)
    print("VALIDATION RESULTS SUMMARY")
    print("=" * 100)

    print(f"\n{'Config':<30} {'Sharpe':>7} {'MC P>0':>8} {'MC CI':>18} {'WF Cons':>8}")
    print("-" * 80)

    for _, row in validation_df.iterrows():
        config_short = f"S{row['scenario']}:{row['ma_type']}({row['ma_period']})/{row['slope_threshold']:.2f}"
        ci_str = f"[{row['mc_sharpe_ci_low']:.2f},{row['mc_sharpe_ci_high']:.2f}]"
        print(f"{config_short:<30} {row['sharpe']:>7.2f} {row['mc_p_positive']:>7.1f}% {ci_str:>18} {row['wf_consistency']:>7.0f}%")

    # Final recommendation
    print("\n" + "=" * 100)
    print("FINAL RECOMMENDATION")
    print("=" * 100)

    baseline_sharpe = baseline['sma200_filter']['metrics']['sharpe']

    # Find best validated config
    best_validated = validation_df.loc[validation_df['sharpe'].idxmax()]

    if best_validated['sharpe'] > baseline_sharpe + 0.1:
        print(f"\n[IMPROVEMENT FOUND]")
        print(f"Best BB Config: Scenario {best_validated['scenario']} - {best_validated['ma_type']}({best_validated['ma_period']}) "
              f"threshold={best_validated['slope_threshold']:.2f}")
        print(f"  Sharpe: {best_validated['sharpe']:.2f} (vs baseline {baseline_sharpe:.2f})")
        print(f"  Improvement: +{best_validated['sharpe'] - baseline_sharpe:.2f}")
        print(f"  MC P(Sharpe>0): {best_validated['mc_p_positive']:.1f}%")
        print(f"  WF Consistency: {best_validated['wf_consistency']:.0f}%")

        if best_validated['mc_sharpe_ci_low'] > 0 and best_validated['wf_consistency'] >= 60:
            print("\n>>> RECOMMENDATION: ADOPT BB SLOPE FILTER")
        else:
            print("\n>>> RECOMMENDATION: PROMISING but needs more validation")
    else:
        print(f"\n[NO SIGNIFICANT IMPROVEMENT]")
        print(f"Best BB Config Sharpe: {best_validated['sharpe']:.2f}")
        print(f"Baseline (SMA200) Sharpe: {baseline_sharpe:.2f}")
        print("\n>>> RECOMMENDATION: KEEP CURRENT SMA200 FILTER")

    # Save full results
    output_dir = project_root / 'results'
    output_dir.mkdir(exist_ok=True)

    all_results = pd.concat(scenario_results.values())
    all_results.to_csv(output_dir / 'bb_slope_grid_results.csv', index=False)
    validation_df.to_csv(output_dir / 'bb_slope_validation_results.csv', index=False)

    print(f"\nResults saved to:")
    print(f"  - {output_dir / 'bb_slope_grid_results.csv'}")
    print(f"  - {output_dir / 'bb_slope_validation_results.csv'}")

    print("\n" + "=" * 100)
    print("END OF BB SLOPE FILTER EXPERIMENT")
    print("=" * 100)


if __name__ == '__main__':
    main()
```

---

## Task 7: Run Experiment and Verify Results

**Step 1: Run the full experiment**

```bash
cd D:\projects\CRSI
python src/bb_slope_experiment.py
```

**Step 2: Verify output**

Expected outputs:
1. Console output with all results
2. `results/bb_slope_grid_results.csv` - 120+ rows of grid search results
3. `results/bb_slope_validation_results.csv` - 5 rows of validated top configs

**Step 3: Review results for sanity**

Check for red flags:
- Win rate > 80% (suspicious)
- Sharpe > 2.0 (too good, likely bug)
- Total trades < 50 for good configs (overfitting risk)
- All fills at exact prices (verify using close prices)

---

## Task 8: Generate Final Report

**Step 1: Commit all changes**

```bash
git add src/bb_slope_experiment.py
git add results/bb_slope_*.csv
git add docs/plans/2026-02-04-bb-slope-*.md
git commit -m "feat: add BB slope trend filter experiment

- Implement BB middle band slope indicator
- Test 120 configurations across 3 scenarios
- Scenario A: BB slope as additional filter (with SMA200)
- Scenario B: BB slope as only filter (replacing SMA200)
- Scenario C: BB slope with price position filter
- Statistical validation with Monte Carlo and Walk-Forward
- Compare against baseline SMA200 filter

Co-Authored-By: Claude Opus 4.5 <noreply@anthropic.com>"
```

---

## Summary

| Task | Description | Files |
|------|-------------|-------|
| 1 | BB slope indicator functions | `src/bb_slope_experiment.py` |
| 2 | Strategy runners (Scenario A, B) | `src/bb_slope_experiment.py` |
| 3 | Grid search implementation | `src/bb_slope_experiment.py` |
| 4 | Baseline comparison & reporting | `src/bb_slope_experiment.py` |
| 5 | Statistical validation | `src/bb_slope_experiment.py` |
| 6 | Main entry point | `src/bb_slope_experiment.py` |
| 7 | Run & verify | Console + CSV outputs |
| 8 | Final commit | Git |

**Total estimated configurations:** 120 grid search + 5 deep validation = ~20-30 min runtime
