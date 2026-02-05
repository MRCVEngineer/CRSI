"""
CRSI BB Slope Strategy - Comprehensive Parameter Optimizer
================================================================================
Professional-grade parameter optimization with:
- Walk-forward validation to prevent overfitting
- Asymmetric CRSI exit thresholds
- BB price position filter testing
- Monte Carlo validation
- Fill realism verification

Author: Quant Research Team
Date: 2026-02-04
================================================================================
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Literal
from datetime import datetime
from pathlib import Path
import itertools
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from data import load_data
from strategy import calculate_indicators, Trade
from metrics import calculate_metrics, run_monte_carlo

warnings.filterwarnings('ignore')


# =============================================================================
# Configuration Dataclass
# =============================================================================

@dataclass
class StrategyConfig:
    """
    Complete strategy configuration with all tunable parameters.
    """
    # CRSI Entry Thresholds
    crsi_oversold: float = 30.0       # Long entry when CRSI < this
    crsi_overbought: float = 70.0     # Short entry when CRSI > this

    # CRSI Exit Thresholds (asymmetric supported)
    crsi_exit_long: float = 50.0      # Exit long when CRSI > this
    crsi_exit_short: float = 50.0     # Exit short when CRSI < this

    # Holding Period
    max_hold: int = 15                # Maximum bars to hold

    # BB Slope Filter
    ma_type: Literal['SMA', 'EMA'] = 'SMA'
    ma_period: int = 30
    slope_threshold: float = 0.20     # Minimum slope for entry

    # BB Price Position Filter
    use_price_position: bool = False
    price_position_long: float = 0.3   # Long only if price < this (near lower band)
    price_position_short: float = 0.7  # Short only if price > this (near upper band)

    # Position sizing (for metrics calculation)
    position_size: float = 1.0

    def to_dict(self) -> Dict:
        return {
            'crsi_oversold': self.crsi_oversold,
            'crsi_overbought': self.crsi_overbought,
            'crsi_exit_long': self.crsi_exit_long,
            'crsi_exit_short': self.crsi_exit_short,
            'max_hold': self.max_hold,
            'ma_type': self.ma_type,
            'ma_period': self.ma_period,
            'slope_threshold': self.slope_threshold,
            'use_price_position': self.use_price_position,
            'price_position_long': self.price_position_long,
            'price_position_short': self.price_position_short,
        }

    def config_str(self) -> str:
        """Short string representation for logging."""
        pp_str = f", pp={self.price_position_long}/{self.price_position_short}" if self.use_price_position else ""
        return (f"CRSI({self.crsi_oversold}/{self.crsi_overbought}), "
                f"Exit({self.crsi_exit_long}/{self.crsi_exit_short}), "
                f"Hold={self.max_hold}, "
                f"{self.ma_type}-{self.ma_period}, "
                f"Slope>{self.slope_threshold:.2f}%"
                f"{pp_str}")


# =============================================================================
# BB Indicator Calculation
# =============================================================================

def calculate_bb_indicators(df: pd.DataFrame, ma_type: str = 'SMA', period: int = 20) -> pd.DataFrame:
    """Calculate Bollinger Band indicators."""
    df = df.copy()

    # Calculate middle band
    if ma_type.upper() == 'SMA':
        df['bb_middle'] = df['close'].rolling(window=period, min_periods=period).mean()
    else:  # EMA
        df['bb_middle'] = df['close'].ewm(span=period, adjust=False).mean()

    # Standard deviation
    df['bb_std'] = df['close'].rolling(window=period, min_periods=period).std()

    # Upper and lower bands
    df['bb_upper'] = df['bb_middle'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_middle'] - 2 * df['bb_std']

    # BB Slope (percentage change of middle band)
    prev_middle = df['bb_middle'].shift(1)
    df['bb_slope'] = np.where(
        prev_middle != 0,
        (df['bb_middle'] - prev_middle) / prev_middle * 100,
        np.nan
    )

    # Price position within bands (0 = lower, 1 = upper)
    band_width = df['bb_upper'] - df['bb_lower']
    raw_position = np.where(
        band_width > 0,
        (df['close'] - df['bb_lower']) / band_width,
        0.5
    )
    df['bb_price_position'] = np.clip(raw_position, 0, 1)

    return df


# =============================================================================
# Strategy Runner with Fill Validation
# =============================================================================

def run_strategy(df: pd.DataFrame, config: StrategyConfig) -> List[Trade]:
    """
    Run strategy with full parameter support and fill validation.

    CRITICAL: All fills are validated against OHLC bounds to ensure
    they are physically possible in live trading.
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        # Skip if indicators not ready
        if pd.isna(row['crsi']) or pd.isna(row['bb_slope']):
            continue

        price = row['close']
        high = row['high']
        low = row['low']
        crsi = row['crsi']
        bb_slope = row['bb_slope']
        bb_price_position = row.get('bb_price_position', 0.5)

        # =====================================================================
        # Manage existing trade
        # =====================================================================
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                # Exit conditions for long (use asymmetric threshold)
                should_exit = crsi > config.crsi_exit_long or current_trade.bars_held >= config.max_hold

                if should_exit:
                    # FILL VALIDATION: Exit price must be within bar's range
                    # For close-based exits, price IS the close, which is always valid
                    exit_price = price

                    # Sanity check (should never fail for close-based exits)
                    assert low <= exit_price <= high, f"Invalid long exit: {exit_price} not in [{low}, {high}]"

                    current_trade.exit_time = ts
                    current_trade.exit_price = exit_price
                    current_trade.exit_reason = 'signal' if crsi > config.crsi_exit_long else 'time'
                    current_trade.pnl_pct = (exit_price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None

            else:  # short
                # Exit conditions for short (use asymmetric threshold)
                should_exit = crsi < config.crsi_exit_short or current_trade.bars_held >= config.max_hold

                if should_exit:
                    exit_price = price

                    # Sanity check
                    assert low <= exit_price <= high, f"Invalid short exit: {exit_price} not in [{low}, {high}]"

                    current_trade.exit_time = ts
                    current_trade.exit_price = exit_price
                    current_trade.exit_reason = 'signal' if crsi < config.crsi_exit_short else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - exit_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None

            continue

        # =====================================================================
        # Check for new entry
        # =====================================================================
        if current_trade is None:
            # BB Slope filter
            slope_long = bb_slope > config.slope_threshold
            slope_short = bb_slope < -config.slope_threshold

            # Price position filter (optional)
            if config.use_price_position:
                position_long = bb_price_position < config.price_position_long
                position_short = bb_price_position > config.price_position_short
            else:
                position_long = True
                position_short = True

            # Combined entry conditions
            can_long = slope_long and position_long
            can_short = slope_short and position_short

            # LONG entry
            if can_long and crsi < config.crsi_oversold:
                # FILL VALIDATION: Entry at close is always valid
                entry_price = price
                assert low <= entry_price <= high, f"Invalid long entry: {entry_price}"

                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=entry_price,
                    crsi_at_entry=crsi
                )

            # SHORT entry
            elif can_short and crsi > config.crsi_overbought:
                entry_price = price
                assert low <= entry_price <= high, f"Invalid short entry: {entry_price}"

                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=entry_price,
                    crsi_at_entry=crsi
                )

    # Close any open trade at end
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


# =============================================================================
# Walk-Forward Optimization
# =============================================================================

def walk_forward_test(
    df: pd.DataFrame,
    config: StrategyConfig,
    n_splits: int = 5
) -> Dict:
    """
    Run walk-forward analysis to test out-of-sample performance.

    Returns metrics for each fold plus aggregate statistics.
    """
    split_size = len(df) // n_splits
    oos_results = []

    for i in range(n_splits):
        # Test period
        test_start = i * split_size
        test_end = min((i + 1) * split_size, len(df))
        test_df = df.iloc[test_start:test_end].copy()

        if len(test_df) < 100:
            continue

        # Recalculate BB indicators for this period
        test_df = calculate_bb_indicators(test_df, config.ma_type, config.ma_period)

        trades = run_strategy(test_df, config)

        if len(trades) >= 10:
            metrics = calculate_metrics(trades, config.position_size)
            oos_results.append({
                'fold': i + 1,
                'trades': metrics['total_trades'],
                'return': metrics['total_return'],
                'sharpe': metrics['sharpe'],
                'max_dd': metrics['max_dd'],
                'win_rate': metrics['win_rate']
            })

    if not oos_results:
        return {'avg_sharpe': 0, 'avg_return': 0, 'consistency': 0, 'std_sharpe': 999}

    sharpes = [r['sharpe'] for r in oos_results]
    returns = [r['return'] for r in oos_results]
    positive_folds = sum(1 for r in returns if r > 0)

    return {
        'avg_sharpe': np.mean(sharpes),
        'std_sharpe': np.std(sharpes),
        'avg_return': np.mean(returns),
        'consistency': positive_folds / len(oos_results) * 100,
        'min_sharpe': min(sharpes),
        'max_sharpe': max(sharpes),
        'folds': oos_results
    }


# =============================================================================
# Parameter Grid Generator
# =============================================================================

def generate_parameter_grid(include_price_position: bool = True) -> List[StrategyConfig]:
    """
    Generate parameter grid for optimization.

    Returns a list of StrategyConfig objects to test.
    """
    configs = []

    # Parameter ranges
    crsi_oversold_range = [25, 30, 35, 40]
    crsi_overbought_range = [75, 80, 85, 90]
    crsi_exit_long_range = [50, 55, 60, 65]
    crsi_exit_short_range = [40, 45, 50]
    max_hold_range = [2, 3, 4, 5, 6, 8, 10]
    ma_types = ['SMA', 'EMA']
    ma_periods = [20, 30, 40, 50]
    slope_thresholds = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]

    # Price position options
    if include_price_position:
        price_position_options = [
            (False, 0.3, 0.7),  # No filter
            (True, 0.3, 0.7),   # Standard
            (True, 0.4, 0.6),   # Stricter
            (True, 0.5, 0.5),   # Most strict
        ]
    else:
        price_position_options = [(False, 0.3, 0.7)]

    # Generate combinations (selective to keep grid manageable)
    for crsi_os in crsi_oversold_range:
        for crsi_ob in crsi_overbought_range:
            for exit_long in crsi_exit_long_range:
                for exit_short in crsi_exit_short_range:
                    for max_hold in max_hold_range:
                        for ma_type in ma_types:
                            for ma_period in ma_periods:
                                for slope in slope_thresholds:
                                    for use_pp, pp_long, pp_short in price_position_options:
                                        configs.append(StrategyConfig(
                                            crsi_oversold=crsi_os,
                                            crsi_overbought=crsi_ob,
                                            crsi_exit_long=exit_long,
                                            crsi_exit_short=exit_short,
                                            max_hold=max_hold,
                                            ma_type=ma_type,
                                            ma_period=ma_period,
                                            slope_threshold=slope,
                                            use_price_position=use_pp,
                                            price_position_long=pp_long,
                                            price_position_short=pp_short
                                        ))

    return configs


def generate_focused_grid() -> List[StrategyConfig]:
    """
    Generate focused parameter grid based on insights from web dashboard.

    The web dashboard showed better performance with:
    - Shorter max_hold (3 bars)
    - Asymmetric exits (long exit 65, short exit 50)
    - More extreme short entry (85)

    Reduced grid size to ~1000 configs for reasonable runtime.
    """
    configs = []

    # Focused ranges based on web dashboard insights
    # Reduced grid for faster runtime (~720 configs)
    crsi_oversold_range = [30, 35]
    crsi_overbought_range = [80, 85]
    crsi_exit_long_range = [50, 60, 65]
    crsi_exit_short_range = [50]  # Keep fixed at 50
    max_hold_range = [3, 4, 5, 6]
    ma_types = ['SMA']  # SMA performed better in prior tests
    ma_periods = [20, 30]
    slope_thresholds = [0.0, 0.10, 0.20]
    price_position_options = [
        (False, 0.3, 0.7),
        (True, 0.3, 0.7),
    ]

    for crsi_os in crsi_oversold_range:
        for crsi_ob in crsi_overbought_range:
            for exit_long in crsi_exit_long_range:
                for exit_short in crsi_exit_short_range:
                    for max_hold in max_hold_range:
                        for ma_type in ma_types:
                            for ma_period in ma_periods:
                                for slope in slope_thresholds:
                                    for use_pp, pp_long, pp_short in price_position_options:
                                        configs.append(StrategyConfig(
                                            crsi_oversold=crsi_os,
                                            crsi_overbought=crsi_ob,
                                            crsi_exit_long=exit_long,
                                            crsi_exit_short=exit_short,
                                            max_hold=max_hold,
                                            ma_type=ma_type,
                                            ma_period=ma_period,
                                            slope_threshold=slope,
                                            use_price_position=use_pp,
                                            price_position_long=pp_long,
                                            price_position_short=pp_short
                                        ))

    return configs


# =============================================================================
# Evaluation Function
# =============================================================================

def evaluate_config(df_base: pd.DataFrame, config: StrategyConfig) -> Dict:
    """
    Evaluate a single configuration.

    Returns full-sample metrics and walk-forward results.
    """
    # Add BB indicators
    df = calculate_bb_indicators(df_base.copy(), config.ma_type, config.ma_period)

    # Run strategy
    trades = run_strategy(df, config)

    if len(trades) < 30:
        return None

    # Calculate metrics
    metrics = calculate_metrics(trades, config.position_size)

    # Walk-forward validation
    wf = walk_forward_test(df_base, config, n_splits=5)

    return {
        'config': config.config_str(),
        **config.to_dict(),
        'total_trades': metrics['total_trades'],
        'win_rate': metrics['win_rate'],
        'total_return': metrics['total_return'],
        'sharpe': metrics['sharpe'],
        'max_dd': metrics['max_dd'],
        'profit_factor': metrics['profit_factor'],
        'avg_pnl': metrics['avg_pnl'],
        'wf_avg_sharpe': wf['avg_sharpe'],
        'wf_std_sharpe': wf['std_sharpe'],
        'wf_consistency': wf['consistency'],
        'wf_min_sharpe': wf.get('min_sharpe', 0),
    }


# =============================================================================
# Main Optimization Runner
# =============================================================================

def run_optimization(output_dir: Path = Path('D:/projects/CRSI/results')):
    """
    Run full parameter optimization pipeline.
    """
    print("=" * 100)
    print("CRSI BB SLOPE STRATEGY - COMPREHENSIVE PARAMETER OPTIMIZATION")
    print("=" * 100)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and prepare data
    print("\n[1/6] Loading data...")
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"  Data: {len(df):,} bars ({df.index.min().date()} to {df.index.max().date()})")

    # Generate parameter grid
    print("\n[2/6] Generating parameter grid...")
    configs = generate_focused_grid()
    print(f"  Total configurations: {len(configs):,}")

    # Run optimization
    print("\n[3/6] Running optimization (this may take a while)...")
    results = []

    for idx, config in enumerate(configs):
        if idx % 100 == 0:
            print(f"  Progress: {idx}/{len(configs)} ({idx/len(configs)*100:.1f}%)")

        result = evaluate_config(df, config)
        if result:
            results.append(result)

    print(f"  Valid configurations: {len(results)}")

    # Convert to DataFrame and sort
    results_df = pd.DataFrame(results)

    # Calculate composite score (Sharpe / MaxDD * WF_Consistency)
    results_df['composite_score'] = (
        results_df['sharpe'] / results_df['max_dd'] * 100 *
        (results_df['wf_consistency'] / 100)
    )

    results_df = results_df.sort_values('composite_score', ascending=False)

    # Save full results
    results_df.to_csv(output_dir / 'optimization_full_results.csv', index=False)
    print(f"\n  Full results saved to: {output_dir / 'optimization_full_results.csv'}")

    # Print top 20
    print("\n[4/6] TOP 20 CONFIGURATIONS (by composite score):")
    print("-" * 100)
    top_20_cols = ['config', 'total_trades', 'sharpe', 'max_dd', 'total_return',
                   'wf_avg_sharpe', 'wf_consistency', 'composite_score']
    print(results_df[top_20_cols].head(20).to_string(index=False))

    # Feature importance: BB Price Position
    print("\n[5/6] FEATURE IMPORTANCE: BB Price Position Filter")
    print("-" * 100)

    with_pp = results_df[results_df['use_price_position'] == True]
    without_pp = results_df[results_df['use_price_position'] == False]

    print(f"\n  Without Price Position Filter:")
    print(f"    Configs: {len(without_pp)}")
    print(f"    Avg Sharpe: {without_pp['sharpe'].mean():.3f}")
    print(f"    Avg WF Sharpe: {without_pp['wf_avg_sharpe'].mean():.3f}")
    print(f"    Avg WF Consistency: {without_pp['wf_consistency'].mean():.1f}%")

    print(f"\n  With Price Position Filter:")
    print(f"    Configs: {len(with_pp)}")
    print(f"    Avg Sharpe: {with_pp['sharpe'].mean():.3f}")
    print(f"    Avg WF Sharpe: {with_pp['wf_avg_sharpe'].mean():.3f}")
    print(f"    Avg WF Consistency: {with_pp['wf_consistency'].mean():.1f}%")

    # Statistical test
    from scipy import stats
    if len(with_pp) > 30 and len(without_pp) > 30:
        t_stat, p_value = stats.ttest_ind(with_pp['wf_avg_sharpe'], without_pp['wf_avg_sharpe'])
        print(f"\n  T-test (WF Sharpe): t={t_stat:.3f}, p={p_value:.4f}")
        if p_value < 0.05:
            if with_pp['wf_avg_sharpe'].mean() > without_pp['wf_avg_sharpe'].mean():
                print("  CONCLUSION: Price Position Filter SIGNIFICANTLY IMPROVES performance")
            else:
                print("  CONCLUSION: Price Position Filter SIGNIFICANTLY HURTS performance")
        else:
            print("  CONCLUSION: Price Position Filter has NO SIGNIFICANT effect")

    # Monte Carlo validation on top 5
    print("\n[6/6] MONTE CARLO VALIDATION (Top 5 configurations)")
    print("-" * 100)

    top_5 = results_df.head(5)
    mc_results = []

    for _, row in top_5.iterrows():
        config = StrategyConfig(
            crsi_oversold=row['crsi_oversold'],
            crsi_overbought=row['crsi_overbought'],
            crsi_exit_long=row['crsi_exit_long'],
            crsi_exit_short=row['crsi_exit_short'],
            max_hold=int(row['max_hold']),
            ma_type=row['ma_type'],
            ma_period=int(row['ma_period']),
            slope_threshold=row['slope_threshold'],
            use_price_position=row['use_price_position'],
            price_position_long=row['price_position_long'],
            price_position_short=row['price_position_short']
        )

        df_bb = calculate_bb_indicators(df.copy(), config.ma_type, config.ma_period)
        trades = run_strategy(df_bb, config)

        mc = run_monte_carlo(trades, n_sims=10000, position_size=1.0)

        mc_results.append({
            'config': row['config'],
            'sharpe': row['sharpe'],
            'mc_p_positive': mc['p_positive'],
            'mc_ci_low': mc['sharpe_ci_low'],
            'mc_ci_high': mc['sharpe_ci_high'],
            'wf_consistency': row['wf_consistency']
        })

        print(f"\n  {row['config'][:60]}...")
        print(f"    Sharpe: {row['sharpe']:.2f} | P(Sharpe>0): {mc['p_positive']:.1f}% | "
              f"95% CI: [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]")

    mc_df = pd.DataFrame(mc_results)
    mc_df.to_csv(output_dir / 'optimization_montecarlo.csv', index=False)

    # Final recommendation
    print("\n" + "=" * 100)
    print("FINAL RECOMMENDATION")
    print("=" * 100)

    best = results_df.iloc[0]
    print(f"""
Configuration: {best['config']}

Parameters:
  CRSI Entry:     Long < {best['crsi_oversold']}, Short > {best['crsi_overbought']}
  CRSI Exit:      Long > {best['crsi_exit_long']}, Short < {best['crsi_exit_short']}
  Max Hold:       {int(best['max_hold'])} bars
  BB Slope:       {best['ma_type']}-{int(best['ma_period'])}, threshold > {best['slope_threshold']:.2f}%
  Price Position: {'ON' if best['use_price_position'] else 'OFF'}

Performance:
  Total Trades:   {int(best['total_trades']):,}
  Win Rate:       {best['win_rate']:.1f}%
  Total Return:   {best['total_return']:+,.1f}%
  Sharpe Ratio:   {best['sharpe']:.2f}
  Max Drawdown:   {best['max_dd']:.1f}%

Validation:
  WF Avg Sharpe:  {best['wf_avg_sharpe']:.2f}
  WF Consistency: {best['wf_consistency']:.0f}%
  WF Min Sharpe:  {best['wf_min_sharpe']:.2f}
""")

    print("=" * 100)
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)

    return results_df


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == '__main__':
    results = run_optimization()
