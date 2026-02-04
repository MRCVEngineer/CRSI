"""
Bollinger Band Slope Trend Filter Experiment
================================================================================
Implements BB-based trend filtering for the CRSI mean reversion strategy.

The BB slope measures the rate of change of the middle band (moving average),
providing a dynamic trend indicator that adapts to volatility conditions.

Key indicators:
- BB Middle: Moving average of close (SMA/EMA/WMA)
- BB Upper/Lower: Middle +/- 2 standard deviations
- BB Slope: Percentage change of middle band (trend direction/strength)
- BB Price Position: Where price sits within the bands (0=lower, 1=upper)
================================================================================
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Literal, Callable, Dict, Tuple
import itertools
import warnings

from data import load_data
from strategy import calculate_indicators, Trade, run_strategy
from metrics import calculate_metrics, run_monte_carlo, run_walk_forward


# =============================================================================
# Moving Average Helper Functions
# =============================================================================

def calc_sma(series: pd.Series, period: int) -> pd.Series:
    """
    Calculate Simple Moving Average.

    Parameters:
    -----------
    series : pd.Series
        Input price series
    period : int
        Lookback period

    Returns:
    --------
    pd.Series : SMA values
    """
    return series.rolling(window=period, min_periods=period).mean()


def calc_ema(series: pd.Series, period: int) -> pd.Series:
    """
    Calculate Exponential Moving Average.

    Parameters:
    -----------
    series : pd.Series
        Input price series
    period : int
        Lookback period (span for EMA)

    Returns:
    --------
    pd.Series : EMA values
    """
    return series.ewm(span=period, adjust=False).mean()


def calc_wma(series: pd.Series, period: int) -> pd.Series:
    """
    Calculate Weighted Moving Average.

    Uses linear weights where more recent values have higher weights.
    Weight for position i (0-indexed from oldest) = i + 1

    Parameters:
    -----------
    series : pd.Series
        Input price series
    period : int
        Lookback period

    Returns:
    --------
    pd.Series : WMA values
    """
    weights = np.arange(1, period + 1, dtype=float)

    def weighted_mean(x):
        return np.sum(weights * x) / np.sum(weights)

    return series.rolling(window=period, min_periods=period).apply(weighted_mean, raw=True)


def get_ma_func(ma_type: str) -> Callable[[pd.Series, int], pd.Series]:
    """
    Get the appropriate moving average function by name.

    Parameters:
    -----------
    ma_type : str
        Type of moving average: 'sma', 'ema', or 'wma'

    Returns:
    --------
    Callable : MA function

    Raises:
    -------
    ValueError : If ma_type is not recognized
    """
    ma_funcs = {
        'sma': calc_sma,
        'ema': calc_ema,
        'wma': calc_wma
    }

    ma_type_lower = ma_type.lower()
    if ma_type_lower not in ma_funcs:
        raise ValueError(f"Unknown MA type: {ma_type}. Supported: {list(ma_funcs.keys())}")

    return ma_funcs[ma_type_lower]


# =============================================================================
# Bollinger Band Indicator Calculation
# =============================================================================

def calculate_bb_indicators(df: pd.DataFrame, ma_type: str = 'sma', period: int = 20) -> pd.DataFrame:
    """
    Calculate Bollinger Band indicators including slope and price position.

    Parameters:
    -----------
    df : pd.DataFrame
        OHLC data with 'close' column
    ma_type : str
        Type of moving average for middle band: 'sma', 'ema', or 'wma'
    period : int
        Lookback period for BB calculation (default 20)

    Returns:
    --------
    pd.DataFrame : Original df plus BB indicator columns:
        - bb_middle: Moving average of close
        - bb_std: Rolling standard deviation of close
        - bb_upper: Middle + 2 * std
        - bb_lower: Middle - 2 * std
        - bb_slope: Percentage change of middle band (trend indicator)
        - bb_price_position: Where price sits in bands, clipped to [0, 1]
    """
    df = df.copy()

    # Get the appropriate MA function
    ma_func = get_ma_func(ma_type)

    # Calculate middle band (moving average)
    df['bb_middle'] = ma_func(df['close'], period)

    # Calculate rolling standard deviation
    df['bb_std'] = df['close'].rolling(window=period, min_periods=period).std()

    # Calculate upper and lower bands (2 standard deviations)
    df['bb_upper'] = df['bb_middle'] + 2 * df['bb_std']
    df['bb_lower'] = df['bb_middle'] - 2 * df['bb_std']

    # Calculate BB slope as percentage change of middle band
    # slope = (current_middle - previous_middle) / previous_middle * 100
    prev_middle = df['bb_middle'].shift(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df['bb_slope'] = np.where(
            prev_middle != 0,
            (df['bb_middle'] - prev_middle) / prev_middle * 100,
            np.nan
        )

    # Calculate price position within bands
    # position = (close - lower) / (upper - lower)
    # Clipped to [0, 1] to handle prices outside bands
    band_width = df['bb_upper'] - df['bb_lower']
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        raw_position = np.where(
            band_width > 0,
            (df['close'] - df['bb_lower']) / band_width,
            0.5  # Default to middle if bands have zero width
        )
    df['bb_price_position'] = np.clip(raw_position, 0, 1)

    return df


# =============================================================================
# BB Slope Filter Configuration
# =============================================================================

@dataclass
class BBFilterConfig:
    """
    Configuration for BB slope trend filter experiments.

    Parameters:
    -----------
    ma_type : Literal['SMA', 'EMA', 'WMA']
        Moving average type for BB middle band (default 'SMA')
    ma_period : int
        Period for moving average calculation (default 20)
    slope_threshold : float
        Minimum absolute slope for trend confirmation, in percentage (default 0.0)
        Long: bb_slope > slope_threshold
        Short: bb_slope < -slope_threshold
    use_price_position : bool
        Whether to use price position within bands as additional filter (default False)
    price_position_long : float
        For longs, require bb_price_position < this value (default 0.3)
        Lower position = price near lower band = better long entry
    price_position_short : float
        For shorts, require bb_price_position > this value (default 0.7)
        Higher position = price near upper band = better short entry
    crsi_oversold : float
        CRSI threshold for long entry (default 30.0)
    crsi_overbought : float
        CRSI threshold for short entry (default 70.0)
    max_hold : int
        Maximum bars to hold a trade (default 15)
    """
    ma_type: Literal['SMA', 'EMA', 'WMA'] = 'SMA'
    ma_period: int = 20
    slope_threshold: float = 0.0
    use_price_position: bool = False
    price_position_long: float = 0.3
    price_position_short: float = 0.7
    crsi_oversold: float = 30.0
    crsi_overbought: float = 70.0
    max_hold: int = 15

    def __str__(self) -> str:
        """Return a human-readable string representation of the config."""
        lines = [
            f"BBFilterConfig(",
            f"  ma_type={self.ma_type}, ma_period={self.ma_period},",
            f"  slope_threshold={self.slope_threshold:.4f}%,",
            f"  use_price_position={self.use_price_position},",
        ]
        if self.use_price_position:
            lines.append(f"  price_position_long<{self.price_position_long}, price_position_short>{self.price_position_short},")
        lines.extend([
            f"  crsi_oversold={self.crsi_oversold}, crsi_overbought={self.crsi_overbought},",
            f"  max_hold={self.max_hold}",
            f")"
        ])
        return "\n".join(lines)


# =============================================================================
# Scenario A: BB Slope as ADDITIONAL Filter (with SMA200)
# =============================================================================

def run_strategy_scenario_a(df: pd.DataFrame, config: BBFilterConfig) -> List[Trade]:
    """
    Run CRSI strategy with BB slope as ADDITIONAL filter (keeps SMA200).

    Entry conditions:
    - LONG: CRSI < oversold AND price > SMA200 AND bb_slope > threshold
            (Optional: AND bb_price_position < price_position_long)
    - SHORT: CRSI > overbought AND price < SMA200 AND bb_slope < -threshold
            (Optional: AND bb_price_position > price_position_short)

    Exit conditions:
    - CRSI crosses 50 (mean reversion complete)
    - Max hold bars reached

    Parameters:
    -----------
    df : pd.DataFrame
        OHLC data with CRSI indicators (from calculate_indicators)
        AND BB indicators (from calculate_bb_indicators)
    config : BBFilterConfig
        Strategy configuration

    Returns:
    --------
    List[Trade] : List of completed trades
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        # Skip bars where required indicators are NaN
        if pd.isna(row['crsi']) or pd.isna(row['sma_200']):
            continue
        if pd.isna(row['bb_slope']) or pd.isna(row['bb_price_position']):
            continue

        price = row['close']
        crsi = row['crsi']
        sma_200 = row['sma_200']
        bb_slope = row['bb_slope']
        bb_price_position = row['bb_price_position']

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                # Exit when CRSI crosses above 50 (mean reversion complete)
                if crsi > 50 or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > 50 else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:  # short
                # Exit when CRSI crosses below 50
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
            # SMA200 trend filter (always on for Scenario A)
            trend_long = price > sma_200
            trend_short = price < sma_200

            # BB slope filter
            slope_long = bb_slope > config.slope_threshold
            slope_short = bb_slope < -config.slope_threshold

            # Price position filter (optional)
            if config.use_price_position:
                position_long = bb_price_position < config.price_position_long
                position_short = bb_price_position > config.price_position_short
            else:
                position_long = True
                position_short = True

            # Combined conditions
            can_long = trend_long and slope_long and position_long
            can_short = trend_short and slope_short and position_short

            # LONG: CRSI deeply oversold
            if can_long and crsi < config.crsi_oversold:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )
            # SHORT: CRSI deeply overbought
            elif can_short and crsi > config.crsi_overbought:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

    # Close open trade at end of data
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
# Scenario B: BB Slope as ONLY Filter (no SMA200)
# =============================================================================

def run_strategy_scenario_b(df: pd.DataFrame, config: BBFilterConfig) -> List[Trade]:
    """
    Run CRSI strategy with BB slope as ONLY trend filter (replaces SMA200).

    Entry conditions:
    - LONG: CRSI < oversold AND bb_slope > threshold
            (Optional: AND bb_price_position < price_position_long)
    - SHORT: CRSI > overbought AND bb_slope < -threshold
            (Optional: AND bb_price_position > price_position_short)

    Exit conditions:
    - CRSI crosses 50 (mean reversion complete)
    - Max hold bars reached

    Parameters:
    -----------
    df : pd.DataFrame
        OHLC data with CRSI indicators (from calculate_indicators)
        AND BB indicators (from calculate_bb_indicators)
    config : BBFilterConfig
        Strategy configuration

    Returns:
    --------
    List[Trade] : List of completed trades
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        # Skip bars where required indicators are NaN
        if pd.isna(row['crsi']):
            continue
        if pd.isna(row['bb_slope']) or pd.isna(row['bb_price_position']):
            continue

        price = row['close']
        crsi = row['crsi']
        bb_slope = row['bb_slope']
        bb_price_position = row['bb_price_position']

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                # Exit when CRSI crosses above 50 (mean reversion complete)
                if crsi > 50 or current_trade.bars_held >= config.max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > 50 else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:  # short
                # Exit when CRSI crosses below 50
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
            # BB slope filter ONLY (no SMA200)
            slope_long = bb_slope > config.slope_threshold
            slope_short = bb_slope < -config.slope_threshold

            # Price position filter (optional)
            if config.use_price_position:
                position_long = bb_price_position < config.price_position_long
                position_short = bb_price_position > config.price_position_short
            else:
                position_long = True
                position_short = True

            # Combined conditions (no SMA200 trend filter)
            can_long = slope_long and position_long
            can_short = slope_short and position_short

            # LONG: CRSI deeply oversold
            if can_long and crsi < config.crsi_oversold:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )
            # SHORT: CRSI deeply overbought
            elif can_short and crsi > config.crsi_overbought:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

    # Close open trade at end of data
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
# Grid Search for BB Slope Filter Optimization
# =============================================================================

def run_grid_search(df: pd.DataFrame, scenario: str = 'A') -> pd.DataFrame:
    """
    Run exhaustive grid search over all BB slope configurations.

    Tests all combinations of MA type, period, slope threshold, and optionally
    price position filtering to find optimal BB slope filter parameters.

    Parameters:
    -----------
    df : pd.DataFrame
        OHLC data with CRSI indicators already calculated (from calculate_indicators).
        Must have columns: close, crsi, and for scenario A also sma_200.
    scenario : str
        'A' - BB slope as additional filter (with SMA200)
        'B' - BB slope as only filter (replaces SMA200)
        'C' - BB slope with price position filter (uses scenario B logic)

    Returns:
    --------
    pd.DataFrame : Results with columns:
        - scenario, ma_type, ma_period, slope_threshold, use_price_position
        - total_trades, win_rate, total_return, sharpe, max_dd, profit_factor
        - avg_pnl, avg_bars, long_trades, short_trades

    Notes:
    ------
    Parameter grid:
        - ma_types: ['SMA', 'EMA', 'WMA']
        - ma_periods: [10, 14, 20, 30, 50]
        - slope_thresholds: [0.0, 0.05, 0.1, 0.2]
        - use_price_positions: [False] for A/B, [True] for C

    Total configs per scenario: 3 x 5 x 4 x 1 = 60
    """
    # Validate scenario
    scenario = scenario.upper()
    if scenario not in ['A', 'B', 'C']:
        raise ValueError(f"Invalid scenario: {scenario}. Must be 'A', 'B', or 'C'")

    # Parameter grid
    ma_types = ['SMA', 'EMA', 'WMA']
    ma_periods = [10, 14, 20, 30, 50]
    slope_thresholds = [0.0, 0.05, 0.1, 0.2]

    # Price position: False for A/B, True for C
    if scenario == 'C':
        use_price_positions = [True]
    else:
        use_price_positions = [False]

    # Select strategy function
    if scenario == 'A':
        strategy_func = run_strategy_scenario_a
    else:
        # Both B and C use scenario B logic (C just has price_position=True)
        strategy_func = run_strategy_scenario_b

    # Generate all parameter combinations
    all_combinations = list(itertools.product(
        ma_types, ma_periods, slope_thresholds, use_price_positions
    ))
    total_configs = len(all_combinations)

    print(f"\nRunning grid search for Scenario {scenario}")
    print(f"Total configurations: {total_configs}")
    print("=" * 60)

    results = []

    for idx, (ma_type, ma_period, slope_threshold, use_price_position) in enumerate(all_combinations):
        # Progress update every 20 configs
        if (idx + 1) % 20 == 0 or idx == 0:
            print(f"Progress: {idx + 1}/{total_configs} configs "
                  f"({(idx + 1) / total_configs * 100:.0f}%)")

        # Calculate BB indicators for this MA type and period
        df_bb = calculate_bb_indicators(df, ma_type=ma_type, period=ma_period)

        # Create config
        config = BBFilterConfig(
            ma_type=ma_type,
            ma_period=ma_period,
            slope_threshold=slope_threshold,
            use_price_position=use_price_position
        )

        # Run strategy
        trades = strategy_func(df_bb, config)

        # Calculate metrics
        metrics = calculate_metrics(trades)

        # Store result
        result = {
            'scenario': scenario,
            'ma_type': ma_type,
            'ma_period': ma_period,
            'slope_threshold': slope_threshold,
            'use_price_position': use_price_position,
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
        }
        results.append(result)

    print(f"\nGrid search complete. {len(results)} configurations evaluated.")

    return pd.DataFrame(results)


# =============================================================================
# Baseline Strategy Comparison
# =============================================================================

def run_baseline_strategies(df: pd.DataFrame) -> Dict[str, Dict]:
    """
    Run baseline strategies for comparison.

    Executes the current CRSI strategy with and without the SMA200 trend filter
    to establish performance baselines for comparing BB slope filter experiments.

    Parameters:
    -----------
    df : pd.DataFrame
        OHLC data with CRSI indicators (from calculate_indicators).
        Must have columns: close, crsi, sma_200.

    Returns:
    --------
    Dict[str, Dict] : Dictionary containing:
        - 'sma200_filter': Current strategy with SMA200 filter (use_trend_filter=True)
        - 'no_filter': Strategy without any trend filter (use_trend_filter=False)

        Each entry contains:
        - 'trades': List[Trade] - All executed trades
        - 'metrics': dict - Performance metrics from calculate_metrics
    """
    results = {}

    # Current strategy with SMA200 trend filter (the validated baseline)
    trades_sma200 = run_strategy(df, use_trend_filter=True)
    metrics_sma200 = calculate_metrics(trades_sma200)
    results['sma200_filter'] = {
        'trades': trades_sma200,
        'metrics': metrics_sma200
    }

    # Strategy without any trend filter (reference for raw CRSI performance)
    trades_no_filter = run_strategy(df, use_trend_filter=False)
    metrics_no_filter = calculate_metrics(trades_no_filter)
    results['no_filter'] = {
        'trades': trades_no_filter,
        'metrics': metrics_no_filter
    }

    return results


# =============================================================================
# Comparison Report Generation
# =============================================================================

def print_comparison_report(baseline: Dict, scenario_results: Dict[str, pd.DataFrame],
                            top_configs: Dict[str, pd.DataFrame]):
    """
    Print comprehensive comparison report for BB slope filter experiment.

    Generates a formatted report comparing baseline strategies (SMA200 filter vs
    no filter) against BB slope filter scenarios, highlighting the best
    configurations discovered through grid search.

    Parameters:
    -----------
    baseline : Dict
        Results from run_baseline_strategies containing:
        - 'sma200_filter': {'trades': List[Trade], 'metrics': dict}
        - 'no_filter': {'trades': List[Trade], 'metrics': dict}

    scenario_results : Dict[str, pd.DataFrame]
        Dictionary mapping scenario name ('A', 'B', 'C') to full grid search
        DataFrame containing all tested configurations and their metrics.

    top_configs : Dict[str, pd.DataFrame]
        Dictionary mapping scenario name to top 5 configurations by Sharpe ratio,
        filtered to include only configurations with >= 50 trades.

    Report Sections:
    ----------------
    1. Header with timestamp
    2. BASELINE COMPARISON - Table showing SMA200 filter vs No Filter metrics
    3. SCENARIO X RESULTS (for each scenario) - Summary stats + Top 10 by Sharpe
    4. BEST CONFIGURATION PER SCENARIO vs BASELINE - Compare best of each to SMA200
    """
    sep = "=" * 100

    # =========================================================================
    # HEADER
    # =========================================================================
    print(f"\n{sep}")
    print("BB SLOPE TREND FILTER EXPERIMENT - COMPARISON REPORT")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(sep)

    # =========================================================================
    # BASELINE COMPARISON
    # =========================================================================
    print("\n" + sep)
    print("BASELINE COMPARISON")
    print(sep)
    print()

    # Table header
    header = f"{'Strategy':<35} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>9} {'MaxDD%':>8} {'PF':>8}"
    print(header)
    print("-" * 100)

    # SMA200 filter (current baseline)
    m_sma = baseline['sma200_filter']['metrics']
    print(f"{'Current (SMA200 filter)':<35} {m_sma['total_trades']:>8} {m_sma['total_return']:>+10.1f}% "
          f"{m_sma['sharpe']:>8.2f} {m_sma['win_rate']:>8.1f}% {m_sma['max_dd']:>8.1f}% "
          f"{m_sma['profit_factor']:>8.2f}")

    # No filter (reference)
    m_no = baseline['no_filter']['metrics']
    print(f"{'No Filter (reference)':<35} {m_no['total_trades']:>8} {m_no['total_return']:>+10.1f}% "
          f"{m_no['sharpe']:>8.2f} {m_no['win_rate']:>8.1f}% {m_no['max_dd']:>8.1f}% "
          f"{m_no['profit_factor']:>8.2f}")

    print()
    print(f"NOTE: SMA200 filter is CRITICAL - improves Sharpe from {m_no['sharpe']:.2f} to {m_sma['sharpe']:.2f}")

    # =========================================================================
    # SCENARIO RESULTS
    # =========================================================================
    for scenario in sorted(scenario_results.keys()):
        df_results = scenario_results[scenario]
        df_top = top_configs.get(scenario, pd.DataFrame())

        print("\n" + sep)
        scenario_names = {
            'A': 'SCENARIO A: BB Slope as ADDITIONAL Filter (with SMA200)',
            'B': 'SCENARIO B: BB Slope as ONLY Filter (replaces SMA200)',
            'C': 'SCENARIO C: BB Slope with Price Position Filter'
        }
        print(scenario_names.get(scenario, f'SCENARIO {scenario}'))
        print(sep)

        # Summary statistics
        print("\nSummary Statistics:")
        print(f"  Total configurations tested: {len(df_results)}")
        print(f"  Configs with >= 50 trades:   {len(df_results[df_results['total_trades'] >= 50])}")

        if len(df_results) > 0:
            print(f"  Sharpe range:                [{df_results['sharpe'].min():.2f}, {df_results['sharpe'].max():.2f}]")
            print(f"  Return range:                [{df_results['total_return'].min():.1f}%, {df_results['total_return'].max():.1f}%]")
            print(f"  Trade count range:           [{df_results['total_trades'].min()}, {df_results['total_trades'].max()}]")

        # Top 10 by Sharpe (from filtered configs)
        print("\nTop 10 Configurations by Sharpe (min 50 trades):")
        print()

        # Table header for scenario results
        top_header = (f"{'Rank':<5} {'MA':>4} {'Period':>7} {'Slope%':>8} {'Trades':>7} "
                      f"{'Return%':>10} {'Sharpe':>8} {'WinRate':>9} {'MaxDD%':>8} {'PF':>6}")
        print(top_header)
        print("-" * 100)

        # Filter and sort
        df_filtered = df_results[df_results['total_trades'] >= 50].copy()
        if len(df_filtered) > 0:
            df_sorted = df_filtered.sort_values('sharpe', ascending=False).head(10)

            for rank, (idx, row) in enumerate(df_sorted.iterrows(), 1):
                print(f"{rank:<5} {row['ma_type']:>4} {row['ma_period']:>7} {row['slope_threshold']:>8.2f} "
                      f"{int(row['total_trades']):>7} {row['total_return']:>+10.1f}% {row['sharpe']:>8.2f} "
                      f"{row['win_rate']:>8.1f}% {row['max_dd']:>8.1f}% {row['profit_factor']:>6.2f}")
        else:
            print("  No configurations with >= 50 trades")

    # =========================================================================
    # BEST CONFIGURATION PER SCENARIO vs BASELINE
    # =========================================================================
    print("\n" + sep)
    print("BEST CONFIGURATION PER SCENARIO vs BASELINE")
    print(sep)
    print()

    # Table header
    final_header = f"{'Strategy':<45} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>9} {'MaxDD%':>8} {'PF':>8}"
    print(final_header)
    print("-" * 100)

    # Baseline SMA200 filter
    print(f"{'Baseline: SMA200 Filter':<45} {m_sma['total_trades']:>8} {m_sma['total_return']:>+10.1f}% "
          f"{m_sma['sharpe']:>8.2f} {m_sma['win_rate']:>8.1f}% {m_sma['max_dd']:>8.1f}% "
          f"{m_sma['profit_factor']:>8.2f}")
    print("-" * 100)

    # Best from each scenario
    for scenario in sorted(scenario_results.keys()):
        df_results = scenario_results[scenario]
        df_filtered = df_results[df_results['total_trades'] >= 50].copy()

        if len(df_filtered) > 0:
            best = df_filtered.loc[df_filtered['sharpe'].idxmax()]
            config_str = f"Scenario {scenario}: {best['ma_type']}-{int(best['ma_period'])}, slope>{best['slope_threshold']:.2f}%"

            # Calculate delta vs baseline
            sharpe_delta = best['sharpe'] - m_sma['sharpe']
            delta_str = f"({sharpe_delta:+.2f})"

            print(f"{config_str:<45} {int(best['total_trades']):>8} {best['total_return']:>+10.1f}% "
                  f"{best['sharpe']:>8.2f} {best['win_rate']:>8.1f}% {best['max_dd']:>8.1f}% "
                  f"{best['profit_factor']:>8.2f}  Sharpe {delta_str}")
        else:
            print(f"{'Scenario ' + scenario + ': No valid configs':<45} {'N/A':>8} {'N/A':>10} {'N/A':>8} {'N/A':>9} {'N/A':>8} {'N/A':>8}")

    print()
    print(sep)
    print("END OF REPORT")
    print(sep)


# =============================================================================
# Statistical Validation for Top Configurations
# =============================================================================

def validate_top_configs(df: pd.DataFrame, top_configs: List[Tuple[str, BBFilterConfig]],
                         n_mc_sims: int = 1000) -> pd.DataFrame:
    """
    Run Monte Carlo and Walk-Forward validation on top configurations.

    Performs rigorous statistical validation on the best configurations discovered
    through grid search to assess robustness and out-of-sample performance.

    Parameters:
    -----------
    df : pd.DataFrame
        OHLC data with CRSI indicators already calculated (from calculate_indicators).
        Must have columns: close, crsi, and for scenario A also sma_200.
    top_configs : List[Tuple[str, BBFilterConfig]]
        List of (scenario, BBFilterConfig) tuples to validate.
        scenario should be 'A', 'B', or 'C'.
    n_mc_sims : int
        Number of Monte Carlo simulations (default 1000 for speed).
        Use 10000 for final validation, 1000 for quick checks.

    Returns:
    --------
    pd.DataFrame : Validation results with columns:
        - scenario: 'A', 'B', or 'C'
        - config: String representation of the config
        - ma_type: Moving average type ('SMA', 'EMA', 'WMA')
        - ma_period: MA period
        - slope_threshold: Minimum slope for trend confirmation
        - total_trades: Number of trades executed
        - sharpe: Annualized Sharpe ratio
        - total_return: Compounded return (%)
        - max_dd: Maximum drawdown (%)
        - mc_p_positive: Monte Carlo P(Sharpe > 0) (%)
        - mc_sharpe_ci_low: Monte Carlo 2.5th percentile Sharpe
        - mc_sharpe_ci_high: Monte Carlo 97.5th percentile Sharpe
        - wf_avg_sharpe: Walk-forward average Sharpe across periods
        - wf_consistency: Walk-forward consistency (% periods profitable)

    Notes:
    ------
    - Monte Carlo uses bootstrap resampling to estimate Sharpe distribution
    - Walk-forward uses 5 time periods to test out-of-sample stability
    - Configs with < 20 trades will have limited MC/WF validity
    """
    print("\n" + "=" * 80)
    print("STATISTICAL VALIDATION OF TOP CONFIGURATIONS")
    print("=" * 80)
    print(f"\nValidating {len(top_configs)} configurations...")
    print(f"Monte Carlo simulations: {n_mc_sims}")
    print(f"Walk-forward splits: 5")
    print()

    results = []

    for idx, (scenario, config) in enumerate(top_configs):
        print(f"[{idx + 1}/{len(top_configs)}] Validating Scenario {scenario}: "
              f"{config.ma_type}-{config.ma_period}, slope>{config.slope_threshold:.2f}%...")

        # Calculate BB indicators for this config
        df_bb = calculate_bb_indicators(df, ma_type=config.ma_type, period=config.ma_period)

        # Select appropriate strategy function based on scenario
        if scenario.upper() == 'A':
            strategy_func_base = run_strategy_scenario_a
        else:
            # Scenarios B and C both use scenario B logic
            strategy_func_base = run_strategy_scenario_b

        # Run strategy to get trades and basic metrics
        trades = strategy_func_base(df_bb, config)
        metrics = calculate_metrics(trades)

        # Run Monte Carlo validation
        mc_results = run_monte_carlo(trades, n_sims=n_mc_sims)

        # Create closure for walk-forward that captures config and scenario
        # The closure needs to:
        # 1. Calculate BB indicators on the test subset
        # 2. Run the appropriate strategy
        # 3. Return trades
        def make_wf_strategy(scenario_type: str, bb_config: BBFilterConfig):
            """
            Factory function to create a walk-forward compatible strategy function.

            Returns a closure that captures the scenario and config, and can be
            called with (test_df, **kwargs) to return trades.
            """
            def wf_strategy(test_df: pd.DataFrame, **kwargs) -> List[Trade]:
                # Calculate BB indicators on the test subset
                test_df_bb = calculate_bb_indicators(
                    test_df,
                    ma_type=bb_config.ma_type,
                    period=bb_config.ma_period
                )

                # Select strategy based on scenario
                if scenario_type.upper() == 'A':
                    return run_strategy_scenario_a(test_df_bb, bb_config)
                else:
                    return run_strategy_scenario_b(test_df_bb, bb_config)

            return wf_strategy

        # Create the walk-forward strategy function
        wf_strategy_func = make_wf_strategy(scenario, config)

        # Run walk-forward validation
        wf_results = run_walk_forward(df, wf_strategy_func, n_splits=5)

        # Store results
        result = {
            'scenario': scenario.upper(),
            'config': f"{config.ma_type}-{config.ma_period}, slope>{config.slope_threshold:.2f}%",
            'ma_type': config.ma_type,
            'ma_period': config.ma_period,
            'slope_threshold': config.slope_threshold,
            'total_trades': metrics['total_trades'],
            'sharpe': metrics['sharpe'],
            'total_return': metrics['total_return'],
            'max_dd': metrics['max_dd'],
            'mc_p_positive': mc_results['p_positive'],
            'mc_sharpe_ci_low': mc_results['sharpe_ci_low'],
            'mc_sharpe_ci_high': mc_results['sharpe_ci_high'],
            'wf_avg_sharpe': wf_results['avg_sharpe'],
            'wf_consistency': wf_results['consistency']
        }
        results.append(result)

        # Print summary for this config
        print(f"         Trades: {metrics['total_trades']}, Sharpe: {metrics['sharpe']:.2f}, "
              f"MC P(+): {mc_results['p_positive']:.1f}%, "
              f"WF Avg Sharpe: {wf_results['avg_sharpe']:.2f}, "
              f"WF Consistency: {wf_results['consistency']:.0f}%")

    print("\nValidation complete.")
    print("=" * 80)

    return pd.DataFrame(results)


# =============================================================================
# Main Function - Orchestrates the BB Slope Filter Experiment
# =============================================================================

def main():
    """
    Main entry point for the BB Slope Filter Experiment.

    Orchestrates the complete experimental workflow:
    1. Load and prepare data
    2. Run baseline strategies for comparison
    3. Execute grid search for scenarios A, B, C
    4. Generate comparison report
    5. Statistically validate top configurations
    6. Provide final recommendation

    Outputs:
    --------
    - Console: Progress updates, comparison report, validation summary
    - Files: Grid search results and validation results CSVs in results/ directory
    """
    sep = "=" * 100

    # =========================================================================
    # 1. LOAD AND PREPARE DATA
    # =========================================================================
    print(sep)
    print("BB SLOPE TREND FILTER EXPERIMENT")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(sep)

    print("\n[1/7] Loading and preparing data...")

    # Load BTC data
    df = load_data('btc')

    # Calculate CRSI indicators (adds crsi, sma_200, etc.)
    df = calculate_indicators(df)

    # Print data info
    print(f"  Asset: BTC")
    print(f"  Total bars: {len(df):,}")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")
    print(f"  Valid CRSI bars: {df['crsi'].notna().sum():,}")

    # =========================================================================
    # 2. RUN BASELINE STRATEGIES
    # =========================================================================
    print("\n[2/7] Running baseline strategies...")

    baseline = run_baseline_strategies(df)

    # Print baseline summary
    m_sma = baseline['sma200_filter']['metrics']
    m_no = baseline['no_filter']['metrics']

    print(f"\n  Baseline Results:")
    print(f"  {'Strategy':<30} {'Trades':>8} {'Sharpe':>8} {'Return%':>10}")
    print(f"  {'-' * 60}")
    print(f"  {'SMA200 Filter (current)':<30} {m_sma['total_trades']:>8} {m_sma['sharpe']:>8.2f} {m_sma['total_return']:>+10.1f}%")
    print(f"  {'No Filter (reference)':<30} {m_no['total_trades']:>8} {m_no['sharpe']:>8.2f} {m_no['total_return']:>+10.1f}%")

    # =========================================================================
    # 3. RUN GRID SEARCH FOR EACH SCENARIO
    # =========================================================================
    print("\n[3/7] Running grid search for all scenarios...")

    scenario_results = {}
    scenario_results['A'] = run_grid_search(df, 'A')
    scenario_results['B'] = run_grid_search(df, 'B')
    scenario_results['C'] = run_grid_search(df, 'C')

    # =========================================================================
    # 4. GET TOP CONFIGS PER SCENARIO
    # =========================================================================
    print("\n[4/7] Extracting top configurations per scenario...")

    top_configs_df = {}
    for scenario, results_df in scenario_results.items():
        # Filter to configs with >= 50 trades
        filtered = results_df[results_df['total_trades'] >= 50].copy()

        if len(filtered) > 0:
            # Get top 5 by Sharpe
            top_5 = filtered.sort_values('sharpe', ascending=False).head(5)
            top_configs_df[scenario] = top_5
            print(f"  Scenario {scenario}: {len(filtered)} valid configs, top Sharpe = {top_5['sharpe'].iloc[0]:.2f}")
        else:
            top_configs_df[scenario] = pd.DataFrame()
            print(f"  Scenario {scenario}: No configs with >= 50 trades")

    # =========================================================================
    # 5. PRINT COMPARISON REPORT
    # =========================================================================
    print("\n[5/7] Generating comparison report...")

    print_comparison_report(baseline, scenario_results, top_configs_df)

    # =========================================================================
    # 6. STATISTICAL VALIDATION ON TOP 5 OVERALL
    # =========================================================================
    print("\n[6/7] Running statistical validation on top 5 overall configs...")

    # Combine all results from all scenarios
    all_results = pd.concat([
        scenario_results['A'],
        scenario_results['B'],
        scenario_results['C']
    ], ignore_index=True)

    # Filter to >= 50 trades and get top 5 by Sharpe across all scenarios
    all_filtered = all_results[all_results['total_trades'] >= 50].copy()

    if len(all_filtered) > 0:
        top_5_overall = all_filtered.sort_values('sharpe', ascending=False).head(5)

        # Build configs_to_validate as List[(scenario, BBFilterConfig)]
        configs_to_validate = []
        for _, row in top_5_overall.iterrows():
            config = BBFilterConfig(
                ma_type=row['ma_type'],
                ma_period=int(row['ma_period']),
                slope_threshold=row['slope_threshold'],
                use_price_position=row['use_price_position']
            )
            configs_to_validate.append((row['scenario'], config))

        # Run validation
        validation_df = validate_top_configs(df, configs_to_validate, n_mc_sims=1000)

        # Print validation summary
        print("\n" + "=" * 100)
        print("VALIDATION SUMMARY")
        print("=" * 100)
        print()
        print(f"{'Config':<40} {'Sharpe':>8} {'MC P(+)':>10} {'MC CI':>20} {'WF Sharpe':>10} {'WF Cons':>8}")
        print("-" * 100)

        for _, row in validation_df.iterrows():
            ci_str = f"[{row['mc_sharpe_ci_low']:.2f}, {row['mc_sharpe_ci_high']:.2f}]"
            print(f"{row['config']:<40} {row['sharpe']:>8.2f} {row['mc_p_positive']:>9.1f}% "
                  f"{ci_str:>20} {row['wf_avg_sharpe']:>10.2f} {row['wf_consistency']:>7.0f}%")
    else:
        print("  No configurations with >= 50 trades to validate.")
        validation_df = pd.DataFrame()

    # =========================================================================
    # 7. FINAL RECOMMENDATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("FINAL RECOMMENDATION")
    print("=" * 100)

    baseline_sharpe = m_sma['sharpe']

    if len(validation_df) > 0:
        # Get best validated config
        best_validated = validation_df.loc[validation_df['sharpe'].idxmax()]
        best_sharpe = best_validated['sharpe']
        sharpe_improvement = best_sharpe - baseline_sharpe

        print(f"\nBaseline SMA200 Filter Sharpe: {baseline_sharpe:.2f}")
        print(f"Best BB Slope Config Sharpe:   {best_sharpe:.2f}")
        print(f"Improvement:                   {sharpe_improvement:+.2f}")
        print()

        if sharpe_improvement > 0.1:
            print("*** IMPROVEMENT FOUND ***")
            print()
            print(f"The configuration '{best_validated['config']}' (Scenario {best_validated['scenario']})")
            print(f"shows meaningful improvement over the baseline.")
            print()

            # Additional recommendation based on MC CI and WF consistency
            mc_ci_low = best_validated['mc_sharpe_ci_low']
            wf_consistency = best_validated['wf_consistency']

            if mc_ci_low > 0 and wf_consistency >= 80:
                print("STRONG RECOMMENDATION: Consider adopting this configuration.")
                print(f"  - Monte Carlo 95% CI lower bound ({mc_ci_low:.2f}) is positive")
                print(f"  - Walk-forward consistency ({wf_consistency:.0f}%) shows robust out-of-sample performance")
            elif mc_ci_low > 0:
                print("MODERATE RECOMMENDATION: Configuration shows promise but may lack consistency.")
                print(f"  - Monte Carlo 95% CI lower bound ({mc_ci_low:.2f}) is positive")
                print(f"  - Walk-forward consistency ({wf_consistency:.0f}%) suggests some out-of-sample variability")
            elif wf_consistency >= 80:
                print("CAUTIOUS RECOMMENDATION: Good walk-forward results but uncertain Sharpe.")
                print(f"  - Monte Carlo 95% CI lower bound ({mc_ci_low:.2f}) includes zero/negative")
                print(f"  - Walk-forward consistency ({wf_consistency:.0f}%) shows stable performance")
            else:
                print("WEAK RECOMMENDATION: Improvement may not be statistically significant.")
                print(f"  - Monte Carlo 95% CI lower bound ({mc_ci_low:.2f}) is uncertain")
                print(f"  - Walk-forward consistency ({wf_consistency:.0f}%) suggests instability")
        else:
            print("*** NO SIGNIFICANT IMPROVEMENT ***")
            print()
            print("The BB slope filter does not meaningfully improve upon the SMA200 baseline.")
            print("RECOMMENDATION: Continue using the current SMA200 trend filter.")
    else:
        print("\nNo valid configurations to compare against baseline.")
        print("RECOMMENDATION: Retain current SMA200 trend filter.")

    # =========================================================================
    # 8. SAVE RESULTS
    # =========================================================================
    print("\n[7/7] Saving results to files...")

    # Create results directory if needed
    results_dir = Path(__file__).parent.parent / 'results'
    results_dir.mkdir(exist_ok=True)

    # Save all grid search results
    grid_results_path = results_dir / 'bb_slope_grid_results.csv'
    all_results.to_csv(grid_results_path, index=False)
    print(f"  Grid search results saved to: {grid_results_path}")

    # Save validation results
    if len(validation_df) > 0:
        validation_path = results_dir / 'bb_slope_validation_results.csv'
        validation_df.to_csv(validation_path, index=False)
        print(f"  Validation results saved to:  {validation_path}")
    else:
        print("  No validation results to save.")

    # =========================================================================
    # COMPLETE
    # =========================================================================
    print("\n" + sep)
    print(f"Experiment complete: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(sep)


if __name__ == '__main__':
    main()
