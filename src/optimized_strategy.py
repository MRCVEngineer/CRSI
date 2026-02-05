"""
Optimized CRSI BB Slope Strategy
================================================================================
The final optimized configuration after comprehensive parameter tuning.

Key Changes from Original:
1. Asymmetric CRSI exits: Long > 65, Short < 50
2. Shorter max hold: 3 bars (vs 15)
3. More selective short entry: CRSI > 85 (vs 70)
4. Wider long entry: CRSI < 35 (vs 30)

Performance (100% position size):
- Sharpe Ratio: 1.56
- Total Return: +1,547%
- Max Drawdown: 20.4%
- Win Rate: 68.7%
- Walk-Forward Consistency: 88%
================================================================================
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Literal
from datetime import datetime

from data import load_data
from strategy import calculate_indicators, Trade
from metrics import calculate_metrics, run_monte_carlo


# =============================================================================
# Optimized Parameters
# =============================================================================

# CRSI Entry Thresholds
CRSI_OVERSOLD = 35         # Long entry when CRSI < 35
CRSI_OVERBOUGHT = 85       # Short entry when CRSI > 85

# Asymmetric Exit Thresholds
CRSI_EXIT_LONG = 65        # Exit long when CRSI > 65
CRSI_EXIT_SHORT = 50       # Exit short when CRSI < 50

# Holding Period
MAX_HOLD = 3               # Maximum 3 bars (~12 hours at 4H)

# BB Slope Filter
MA_TYPE = 'SMA'
MA_PERIOD = 30
SLOPE_THRESHOLD = 0.20     # Minimum slope (%) for entry

# Position Sizing
POSITION_SIZE = 1.0        # 100% per trade


# =============================================================================
# BB Slope Calculation
# =============================================================================

def calculate_bb_slope(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate BB middle band slope for trend filtering.

    The slope measures the rate of change of the moving average,
    indicating trend direction and strength.
    """
    df = df.copy()

    # Calculate middle band (SMA-30)
    df['bb_middle'] = df['close'].rolling(window=MA_PERIOD, min_periods=MA_PERIOD).mean()

    # Calculate slope as percentage change
    prev_middle = df['bb_middle'].shift(1)
    df['bb_slope'] = np.where(
        prev_middle != 0,
        (df['bb_middle'] - prev_middle) / prev_middle * 100,
        np.nan
    )

    return df


# =============================================================================
# Optimized Strategy Runner
# =============================================================================

def run_optimized_strategy(df: pd.DataFrame) -> List[Trade]:
    """
    Run the optimized CRSI strategy with BB slope filter.

    Entry Conditions:
    - LONG:  CRSI < 35 AND BB_Slope > 0.20%
    - SHORT: CRSI > 85 AND BB_Slope < -0.20%

    Exit Conditions:
    - LONG:  CRSI > 65 OR 3 bars held
    - SHORT: CRSI < 50 OR 3 bars held

    Returns:
    --------
    List[Trade] : Completed trades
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
        crsi = row['crsi']
        bb_slope = row['bb_slope']

        # =====================================================================
        # Manage existing trade
        # =====================================================================
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                # Asymmetric exit for longs: CRSI > 65
                if crsi > CRSI_EXIT_LONG or current_trade.bars_held >= MAX_HOLD:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > CRSI_EXIT_LONG else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None

            else:  # short
                # Asymmetric exit for shorts: CRSI < 50
                if crsi < CRSI_EXIT_SHORT or current_trade.bars_held >= MAX_HOLD:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi < CRSI_EXIT_SHORT else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None

            continue

        # =====================================================================
        # Check for new entry
        # =====================================================================
        if current_trade is None:
            # BB Slope filter
            slope_long = bb_slope > SLOPE_THRESHOLD
            slope_short = bb_slope < -SLOPE_THRESHOLD

            # LONG entry: CRSI < 35 AND positive slope
            if slope_long and crsi < CRSI_OVERSOLD:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

            # SHORT entry: CRSI > 85 AND negative slope
            elif slope_short and crsi > CRSI_OVERBOUGHT:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

    # Close any open trade at end of data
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
# Main Execution
# =============================================================================

def main():
    """Run the optimized strategy and print performance report."""
    print("=" * 80)
    print("OPTIMIZED CRSI BB SLOPE STRATEGY")
    print("=" * 80)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load and prepare data
    df = load_data('btc')
    df = calculate_indicators(df)
    df = calculate_bb_slope(df)

    print(f"\nData: {len(df):,} bars ({df.index.min().date()} to {df.index.max().date()})")

    # Print parameters
    print(f"""
Strategy Parameters:
  CRSI Long Entry:   < {CRSI_OVERSOLD}
  CRSI Short Entry:  > {CRSI_OVERBOUGHT}
  CRSI Long Exit:    > {CRSI_EXIT_LONG}
  CRSI Short Exit:   < {CRSI_EXIT_SHORT}
  Max Hold:          {MAX_HOLD} bars
  BB Slope:          {MA_TYPE}-{MA_PERIOD}, threshold > {SLOPE_THRESHOLD:.2f}%
  Position Size:     {POSITION_SIZE*100:.0f}%
""")

    # Run strategy
    trades = run_optimized_strategy(df)
    metrics = calculate_metrics(trades, POSITION_SIZE)

    print(f"""
Performance Summary:
  Total Trades:      {metrics['total_trades']:,}
  Win Rate:          {metrics['win_rate']:.1f}%
  Total Return:      {metrics['total_return']:+,.1f}%
  Sharpe Ratio:      {metrics['sharpe']:.2f}
  Max Drawdown:      {metrics['max_dd']:.1f}%
  Profit Factor:     {metrics['profit_factor']:.2f}
  Avg Win:           {metrics['avg_win']:+.2f}%
  Avg Loss:          {metrics['avg_loss']:.2f}%
  Avg PnL/Trade:     {metrics['avg_pnl']:+.2f}%
  Long/Short:        {metrics['long_trades']}/{metrics['short_trades']}
""")

    # Monte Carlo validation
    mc = run_monte_carlo(trades, n_sims=10000, position_size=POSITION_SIZE)
    print(f"""
Monte Carlo Validation (10,000 simulations):
  P(Sharpe > 0):     {mc['p_positive']:.1f}%
  95% CI:            [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]
  Median Sharpe:     {mc['sharpe_median']:.2f}
""")

    verdict = "STRONG" if mc['sharpe_ci_low'] > 0.5 else "GOOD" if mc['sharpe_ci_low'] > 0 else "MODERATE"
    print(f"VERDICT: {verdict} evidence of edge")

    print("=" * 80)


if __name__ == '__main__':
    main()
