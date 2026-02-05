"""
Export CRSI Strategy Data for Web Visualization
================================================================================
Generates data.csv (OHLC candlestick data) and strategy_data.json (indicators
and trades) for the CRSI mean reversion strategy.

OPTIMIZED Strategy Parameters:
- Long Entry: CRSI < 35 AND BB_Slope > 0.20%
- Short Entry: CRSI > 85 AND BB_Slope < -0.20%
- Long Exit: CRSI > 65 OR 3 bars held
- Short Exit: CRSI < 50 OR 3 bars held

Usage:
    python export_strategy_data.py
================================================================================
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional, Literal
from datetime import datetime


# =============================================================================
# Configuration
# =============================================================================
DATA_PATH = Path(r"D:\projects\CRSI\data\BTCUSDT_4h.csv")
OUTPUT_DIR = Path(r"D:\projects\CRSI\web")

# Strategy Parameters
CRSI_LONG_ENTRY = 35    # Enter long when CRSI < this
CRSI_LONG_EXIT = 65     # Exit long when CRSI > this
CRSI_SHORT_ENTRY = 85   # Enter short when CRSI > this
CRSI_SHORT_EXIT = 50    # Exit short when CRSI < this
MAX_HOLD = 3            # Maximum bars to hold

# BB Slope Filter (OPTIMIZED)
BB_MA_PERIOD = 30       # SMA period for BB middle band
BB_SLOPE_THRESHOLD = 0.20  # Minimum slope % for entry


# =============================================================================
# Data Structures
# =============================================================================
@dataclass
class Trade:
    """Represents a single trade."""
    direction: Literal['long', 'short']
    entry_time: int          # Unix timestamp
    entry_price: float
    exit_time: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_pct: float = 0.0
    bars_held: int = 0
    crsi_at_entry: float = 0.0


# =============================================================================
# CRSI Calculation (Connors RSI Formula)
# =============================================================================
def calculate_rsi(series: pd.Series, period: int) -> pd.Series:
    """
    Calculate RSI using exponential moving average (Wilder's smoothing).

    RSI = 100 - (100 / (1 + RS))
    where RS = Average Gain / Average Loss
    """
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    # Wilder's smoothing (EMA with span=period)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_streak(close: pd.Series) -> pd.Series:
    """
    Calculate up/down streak.

    - Positive value: consecutive up days
    - Negative value: consecutive down days
    - Zero: no change
    """
    streak = np.zeros(len(close))

    for i in range(1, len(close)):
        if close.iloc[i] > close.iloc[i-1]:
            streak[i] = max(0, streak[i-1]) + 1
        elif close.iloc[i] < close.iloc[i-1]:
            streak[i] = min(0, streak[i-1]) - 1
        else:
            streak[i] = 0

    return pd.Series(streak, index=close.index)


def calculate_streak_rsi(streak: pd.Series, period: int = 2) -> pd.Series:
    """
    Calculate RSI of the streak values.

    This measures how overbought/oversold the streak itself is.
    """
    delta = streak.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_percent_rank(returns: pd.Series, lookback: int = 100) -> pd.Series:
    """
    Calculate percentile rank of current return vs last N returns.

    Returns 0-100 representing where current return ranks.
    """
    def pct_rank(x):
        if len(x) > 1:
            current = x[-1]
            previous = x[:-1]
            # Count how many previous values are less than current
            return np.sum(current > previous) / (len(x) - 1) * 100
        return 50.0

    return returns.rolling(lookback).apply(pct_rank, raw=True)


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all CRSI indicators.

    CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3

    Also calculates BB Slope for trend filtering.
    """
    df = df.copy()

    # Daily returns for PercentRank calculation
    df['return'] = df['close'].pct_change()

    # Component 1: RSI(3)
    df['rsi_3'] = calculate_rsi(df['close'], period=3)

    # Component 2: StreakRSI(2)
    df['streak'] = calculate_streak(df['close'])
    df['streak_rsi'] = calculate_streak_rsi(df['streak'], period=2)

    # Component 3: PercentRank(100)
    df['pct_rank'] = calculate_percent_rank(df['return'], lookback=100)

    # Connors RSI = average of three components
    df['crsi'] = (
        df['rsi_3'].fillna(50) +
        df['streak_rsi'].fillna(50) +
        df['pct_rank'].fillna(50)
    ) / 3

    # BB Slope for trend filter (SMA-30)
    df['bb_middle'] = df['close'].rolling(window=BB_MA_PERIOD).mean()
    prev_middle = df['bb_middle'].shift(1)
    df['bb_slope'] = np.where(prev_middle != 0, (df['bb_middle'] - prev_middle) / prev_middle * 100, np.nan)

    return df


# =============================================================================
# Strategy Execution
# =============================================================================
def run_strategy(df: pd.DataFrame) -> List[Trade]:
    """
    Run the CRSI mean reversion strategy with BB Slope filter.

    Entry Rules:
    - Long: CRSI < 35 AND BB_Slope > 0.20%
    - Short: CRSI > 85 AND BB_Slope < -0.20%

    Exit Rules:
    - Long: CRSI > 65 OR 3 bars held
    - Short: CRSI < 50 OR 3 bars held

    Returns:
    --------
    List[Trade] : List of completed trades
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        timestamp = int(row['time'])

        # Skip if indicators not ready
        if pd.isna(row['crsi']) or pd.isna(row['bb_slope']):
            continue

        price = row['close']
        crsi = row['crsi']
        bb_slope = row['bb_slope']

        # =================================================================
        # Manage existing trade
        # =================================================================
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                # Exit conditions for long
                should_exit = crsi > CRSI_LONG_EXIT or current_trade.bars_held >= MAX_HOLD

                if should_exit:
                    current_trade.exit_time = timestamp
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > CRSI_LONG_EXIT else 'time'
                    current_trade.pnl_pct = round(
                        (price - current_trade.entry_price) / current_trade.entry_price * 100, 2
                    )
                    trades.append(current_trade)
                    current_trade = None

            else:  # short
                # Exit conditions for short
                should_exit = crsi < CRSI_SHORT_EXIT or current_trade.bars_held >= MAX_HOLD

                if should_exit:
                    current_trade.exit_time = timestamp
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi < CRSI_SHORT_EXIT else 'time'
                    current_trade.pnl_pct = round(
                        (current_trade.entry_price - price) / current_trade.entry_price * 100, 2
                    )
                    trades.append(current_trade)
                    current_trade = None

            continue

        # =================================================================
        # Check for new entry (BB Slope filter)
        # =================================================================
        slope_long = bb_slope > BB_SLOPE_THRESHOLD
        slope_short = bb_slope < -BB_SLOPE_THRESHOLD

        # Long Entry: CRSI < 35 AND BB_Slope > 0.20%
        if crsi < CRSI_LONG_ENTRY and slope_long:
            current_trade = Trade(
                direction='long',
                entry_time=timestamp,
                entry_price=price,
                crsi_at_entry=round(crsi, 2)
            )
        # Short Entry: CRSI > 85 AND BB_Slope < -0.20%
        elif crsi > CRSI_SHORT_ENTRY and slope_short:
            current_trade = Trade(
                direction='short',
                entry_time=timestamp,
                entry_price=price,
                crsi_at_entry=round(crsi, 2)
            )

    # Close open trade at end of data
    if current_trade is not None:
        last_row = df.iloc[-1]
        current_trade.exit_time = int(last_row['time'])
        current_trade.exit_price = last_row['close']
        current_trade.exit_reason = 'end'

        if current_trade.direction == 'long':
            current_trade.pnl_pct = round(
                (last_row['close'] - current_trade.entry_price) / current_trade.entry_price * 100, 2
            )
        else:
            current_trade.pnl_pct = round(
                (current_trade.entry_price - last_row['close']) / current_trade.entry_price * 100, 2
            )
        trades.append(current_trade)

    return trades


# =============================================================================
# Metrics Calculation
# =============================================================================
def calculate_metrics(trades: List[Trade], position_size: float = 1.0) -> dict:
    """
    Calculate performance metrics with compounding.

    Parameters:
    -----------
    trades : List[Trade]
        List of completed trades
    position_size : float
        Fraction of portfolio per trade (default 0.5 = 50%)

    Returns:
    --------
    dict : Performance metrics
    """
    if not trades:
        return {
            'total_trades': 0,
            'win_rate': 0.0,
            'total_return': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0
        }

    # Sort by exit time
    sorted_trades = sorted(trades, key=lambda t: t.exit_time if t.exit_time else t.entry_time)

    # Compounded equity curve
    equity = 1.0
    peak = 1.0
    max_dd = 0.0

    for t in sorted_trades:
        trade_return = t.pnl_pct / 100 * position_size
        equity *= (1 + trade_return)
        equity = max(equity, 0.001)  # Prevent negative equity
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        max_dd = max(max_dd, dd)

    total_return = (equity - 1) * 100

    # Win/Loss statistics
    wins = [t for t in trades if t.pnl_pct > 0]
    win_rate = len(wins) / len(trades) * 100

    # Daily returns for Sharpe calculation
    pnls = [t.pnl_pct / 100 * position_size for t in sorted_trades]
    mean_return = np.mean(pnls)
    std_return = np.std(pnls) if len(pnls) > 1 else 0.001

    # Annualized Sharpe (assuming ~8 trades per month on average)
    trades_per_year = len(trades) / ((sorted_trades[-1].exit_time - sorted_trades[0].entry_time) / (365.25 * 24 * 3600))
    sharpe = (mean_return / std_return) * np.sqrt(trades_per_year) if std_return > 0 else 0

    return {
        'total_trades': len(trades),
        'win_rate': round(win_rate, 1),
        'total_return': round(total_return, 1),
        'sharpe_ratio': round(sharpe, 2),
        'max_drawdown': round(max_dd * 100, 1)
    }


# =============================================================================
# Export Functions
# =============================================================================
def export_ohlc_csv(df: pd.DataFrame, output_path: Path):
    """Export OHLC data for candlestick chart."""
    ohlc = df[['time', 'open', 'high', 'low', 'close']].copy()
    ohlc.to_csv(output_path, index=False)
    print(f"Exported OHLC data to: {output_path}")
    print(f"  - {len(ohlc)} bars")
    print(f"  - From: {datetime.fromtimestamp(ohlc['time'].iloc[0])}")
    print(f"  - To: {datetime.fromtimestamp(ohlc['time'].iloc[-1])}")


def export_strategy_json(df: pd.DataFrame, trades: List[Trade], metrics: dict, output_path: Path):
    """Export strategy data as JSON."""

    # Get date range
    start_date = datetime.fromtimestamp(df['time'].iloc[0]).strftime('%Y-%m-%d')
    end_date = datetime.fromtimestamp(df['time'].iloc[-1]).strftime('%Y-%m-%d')

    # Build metadata
    meta = {
        "strategy": "CRSI Mean Reversion (Optimized)",
        "asset": "BTCUSDT",
        "timeframe": "4H",
        "period": f"{start_date} to {end_date}",
        "total_trades": metrics['total_trades'],
        "win_rate": metrics['win_rate'],
        "total_return": metrics['total_return'],
        "sharpe_ratio": metrics['sharpe_ratio'],
        "max_drawdown": metrics['max_drawdown'],
        "params": {
            "crsi_long_entry": CRSI_LONG_ENTRY,
            "crsi_long_exit": CRSI_LONG_EXIT,
            "crsi_short_entry": CRSI_SHORT_ENTRY,
            "crsi_short_exit": CRSI_SHORT_EXIT,
            "max_hold": MAX_HOLD,
            "bb_ma_period": BB_MA_PERIOD,
            "bb_slope_threshold": BB_SLOPE_THRESHOLD
        }
    }

    # Build indicators array (only non-NaN values)
    indicators = []
    for _, row in df.iterrows():
        if pd.notna(row['crsi']) and pd.notna(row['bb_slope']):
            indicators.append({
                "time": int(row['time']),
                "crsi": round(row['crsi'], 2),
                "bb_slope": round(row['bb_slope'], 4),
                "close": round(row['close'], 2)
            })

    # Build trades array
    trades_data = []
    for t in trades:
        trades_data.append({
            "direction": t.direction,
            "entry_time": t.entry_time,
            "entry_price": round(t.entry_price, 2),
            "exit_time": t.exit_time,
            "exit_price": round(t.exit_price, 2) if t.exit_price else None,
            "pnl_pct": t.pnl_pct,
            "bars_held": t.bars_held,
            "exit_reason": t.exit_reason,
            "crsi_at_entry": t.crsi_at_entry
        })

    # Combine into final structure
    output = {
        "meta": meta,
        "indicators": indicators,
        "trades": trades_data
    }

    # Write JSON
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nExported strategy data to: {output_path}")
    print(f"  - Metadata: strategy parameters and performance")
    print(f"  - Indicators: {len(indicators)} data points")
    print(f"  - Trades: {len(trades_data)} trades")


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 80)
    print("CRSI Strategy Data Export")
    print("=" * 80)

    # Load data
    print(f"\nLoading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} bars")

    # Calculate indicators
    print("\nCalculating CRSI indicators...")
    df = calculate_indicators(df)

    # Run strategy
    print("\nRunning OPTIMIZED strategy (BB Slope filter)...")
    print(f"  Long Entry:  CRSI < {CRSI_LONG_ENTRY} AND BB_Slope > {BB_SLOPE_THRESHOLD}%")
    print(f"  Short Entry: CRSI > {CRSI_SHORT_ENTRY} AND BB_Slope < -{BB_SLOPE_THRESHOLD}%")
    print(f"  Long Exit:   CRSI > {CRSI_LONG_EXIT} OR {MAX_HOLD} bars held")
    print(f"  Short Exit:  CRSI < {CRSI_SHORT_EXIT} OR {MAX_HOLD} bars held")

    trades = run_strategy(df)
    print(f"\nGenerated {len(trades)} trades")

    # Calculate metrics
    metrics = calculate_metrics(trades)
    print(f"\nPerformance Metrics:")
    print(f"  Total Trades:   {metrics['total_trades']}")
    print(f"  Win Rate:       {metrics['win_rate']}%")
    print(f"  Total Return:   {metrics['total_return']}%")
    print(f"  Sharpe Ratio:   {metrics['sharpe_ratio']}")
    print(f"  Max Drawdown:   {metrics['max_drawdown']}%")

    # Trade breakdown
    long_trades = [t for t in trades if t.direction == 'long']
    short_trades = [t for t in trades if t.direction == 'short']
    print(f"\nTrade Breakdown:")
    print(f"  Long trades:  {len(long_trades)}")
    print(f"  Short trades: {len(short_trades)}")

    # Export files
    print("\n" + "=" * 80)
    print("Exporting Files")
    print("=" * 80)

    export_ohlc_csv(df, OUTPUT_DIR / 'data.csv')
    export_strategy_json(df, trades, metrics, OUTPUT_DIR / 'strategy_data.json')

    print("\n" + "=" * 80)
    print("Export Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
