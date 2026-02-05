"""
Export Optimized CRSI Strategy Data for 15m Web Visualization
================================================================================
Strategy runs on 4H timeframe but displays on 15m candles.
Limited to last 2 years for browser performance.
================================================================================
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Literal
from datetime import datetime

# =============================================================================
# Configuration
# =============================================================================
DATA_15M_PATH = Path(r"D:\projects\CRSI\data\BTCUSDT_15m.csv")
DATA_4H_PATH = Path(r"D:\projects\CRSI\data\BTCUSDT_4h.csv")
OUTPUT_DIR = Path(r"D:\projects\CRSI\web")

# Optimized Strategy Parameters
CRSI_LONG_ENTRY = 35
CRSI_LONG_EXIT = 65
CRSI_SHORT_ENTRY = 85
CRSI_SHORT_EXIT = 50
MAX_HOLD = 3
BB_MA_PERIOD = 30
BB_SLOPE_THRESHOLD = 0.20

# Limit data for browser performance (seconds)
# 2 years = 2 * 365.25 * 24 * 3600 = 63,115,200 seconds
DATA_LIMIT_SECONDS = 2 * 365.25 * 24 * 3600


@dataclass
class Trade:
    direction: Literal['long', 'short']
    entry_time: int
    entry_price: float
    exit_time: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_pct: float = 0.0
    bars_held: int = 0
    crsi_at_entry: float = 0.0


def calculate_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_streak(close: pd.Series) -> pd.Series:
    streak = np.zeros(len(close))
    for i in range(1, len(close)):
        if close.iloc[i] > close.iloc[i-1]:
            streak[i] = max(0, streak[i-1]) + 1
        elif close.iloc[i] < close.iloc[i-1]:
            streak[i] = min(0, streak[i-1]) - 1
    return pd.Series(streak, index=close.index)


def calculate_streak_rsi(streak: pd.Series, period: int = 2) -> pd.Series:
    delta = streak.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_percent_rank(returns: pd.Series, lookback: int = 100) -> pd.Series:
    def pct_rank(x):
        if len(x) > 1:
            return np.sum(x[-1] > x[:-1]) / (len(x) - 1) * 100
        return 50.0
    return returns.rolling(lookback).apply(pct_rank, raw=True)


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['return'] = df['close'].pct_change()
    df['rsi_3'] = calculate_rsi(df['close'], 3)
    df['streak'] = calculate_streak(df['close'])
    df['streak_rsi'] = calculate_streak_rsi(df['streak'], 2)
    df['pct_rank'] = calculate_percent_rank(df['return'], 100)
    df['crsi'] = (df['rsi_3'].fillna(50) + df['streak_rsi'].fillna(50) + df['pct_rank'].fillna(50)) / 3
    df['bb_middle'] = df['close'].rolling(window=BB_MA_PERIOD).mean()
    prev_middle = df['bb_middle'].shift(1)
    df['bb_slope'] = np.where(prev_middle != 0, (df['bb_middle'] - prev_middle) / prev_middle * 100, np.nan)
    return df


def run_strategy(df: pd.DataFrame) -> List[Trade]:
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        timestamp = int(row['time'])

        if pd.isna(row['crsi']) or pd.isna(row['bb_slope']):
            continue

        price = row['close']
        crsi = row['crsi']
        bb_slope = row['bb_slope']

        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                if crsi > CRSI_LONG_EXIT or current_trade.bars_held >= MAX_HOLD:
                    current_trade.exit_time = timestamp
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > CRSI_LONG_EXIT else 'time'
                    current_trade.pnl_pct = round((price - current_trade.entry_price) / current_trade.entry_price * 100, 2)
                    trades.append(current_trade)
                    current_trade = None
            else:
                if crsi < CRSI_SHORT_EXIT or current_trade.bars_held >= MAX_HOLD:
                    current_trade.exit_time = timestamp
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi < CRSI_SHORT_EXIT else 'time'
                    current_trade.pnl_pct = round((current_trade.entry_price - price) / current_trade.entry_price * 100, 2)
                    trades.append(current_trade)
                    current_trade = None
            continue

        slope_long = bb_slope > BB_SLOPE_THRESHOLD
        slope_short = bb_slope < -BB_SLOPE_THRESHOLD

        if slope_long and crsi < CRSI_LONG_ENTRY:
            current_trade = Trade(direction='long', entry_time=timestamp, entry_price=price, crsi_at_entry=round(crsi, 2))
        elif slope_short and crsi > CRSI_SHORT_ENTRY:
            current_trade = Trade(direction='short', entry_time=timestamp, entry_price=price, crsi_at_entry=round(crsi, 2))

    if current_trade is not None:
        last_row = df.iloc[-1]
        current_trade.exit_time = int(last_row['time'])
        current_trade.exit_price = last_row['close']
        current_trade.exit_reason = 'end'
        if current_trade.direction == 'long':
            current_trade.pnl_pct = round((last_row['close'] - current_trade.entry_price) / current_trade.entry_price * 100, 2)
        else:
            current_trade.pnl_pct = round((current_trade.entry_price - last_row['close']) / current_trade.entry_price * 100, 2)
        trades.append(current_trade)

    return trades


def calculate_metrics(trades: List[Trade], position_size: float = 1.0) -> dict:
    if not trades:
        return {'total_trades': 0, 'win_rate': 0, 'total_return': 0, 'sharpe_ratio': 0, 'max_drawdown': 0}

    sorted_trades = sorted(trades, key=lambda t: t.exit_time if t.exit_time else t.entry_time)
    equity = 1.0
    peak = 1.0
    max_dd = 0.0

    for t in sorted_trades:
        trade_return = t.pnl_pct / 100 * position_size
        equity *= (1 + trade_return)
        equity = max(equity, 0.001)
        peak = max(peak, equity)
        dd = (peak - equity) / peak
        max_dd = max(max_dd, dd)

    total_return = (equity - 1) * 100
    wins = [t for t in trades if t.pnl_pct > 0]
    win_rate = len(wins) / len(trades) * 100

    pnls = [t.pnl_pct / 100 * position_size for t in sorted_trades]
    mean_return = np.mean(pnls)
    std_return = np.std(pnls) if len(pnls) > 1 else 0.001
    trades_per_year = len(trades) / ((sorted_trades[-1].exit_time - sorted_trades[0].entry_time) / (365.25 * 24 * 3600))
    sharpe = (mean_return / std_return) * np.sqrt(trades_per_year) if std_return > 0 else 0

    return {
        'total_trades': len(trades),
        'win_rate': round(win_rate, 1),
        'total_return': round(total_return, 1),
        'sharpe_ratio': round(sharpe, 2),
        'max_drawdown': round(max_dd * 100, 1)
    }


def main():
    print("=" * 80)
    print("CRSI Strategy Data Export - 15m Display (Last 2 Years)")
    print("=" * 80)

    # Load 4H data
    print(f"\nLoading 4H data: {DATA_4H_PATH}")
    df_4h = pd.read_csv(DATA_4H_PATH)
    print(f"  Loaded {len(df_4h):,} bars")

    # Calculate indicators
    print("Calculating indicators...")
    df_4h = calculate_indicators(df_4h)

    # Filter to last 2 years
    max_time = df_4h['time'].max()
    min_time = max_time - DATA_LIMIT_SECONDS
    df_4h_filtered = df_4h[df_4h['time'] >= min_time].copy()
    print(f"  Filtered to last 2 years: {len(df_4h_filtered):,} bars")

    # Run strategy on filtered data
    print("\nRunning strategy...")
    trades = run_strategy(df_4h_filtered)
    print(f"  Generated {len(trades)} trades")

    # Metrics
    metrics = calculate_metrics(trades, position_size=1.0)
    print(f"\nPerformance (last 2 years, 100% position):")
    print(f"  Trades: {metrics['total_trades']} | Win Rate: {metrics['win_rate']}%")
    print(f"  Return: {metrics['total_return']}% | Sharpe: {metrics['sharpe_ratio']} | Max DD: {metrics['max_drawdown']}%")

    # Load 15m data
    print(f"\nLoading 15m data: {DATA_15M_PATH}")
    df_15m = pd.read_csv(DATA_15M_PATH)
    print(f"  Loaded {len(df_15m):,} bars")

    # Filter 15m to same time range
    df_15m_filtered = df_15m[df_15m['time'] >= min_time].copy()
    print(f"  Filtered to last 2 years: {len(df_15m_filtered):,} bars")

    # Export
    print("\nExporting files...")

    # Export 15m OHLC
    ohlc = df_15m_filtered[['time', 'open', 'high', 'low', 'close']].copy()
    ohlc.to_csv(OUTPUT_DIR / 'data.csv', index=False)
    print(f"  data.csv: {len(ohlc):,} 15m bars")

    # Export strategy JSON
    start_date = datetime.fromtimestamp(df_4h_filtered['time'].iloc[0]).strftime('%Y-%m-%d')
    end_date = datetime.fromtimestamp(df_4h_filtered['time'].iloc[-1]).strftime('%Y-%m-%d')

    meta = {
        "strategy": "CRSI Mean Reversion (Optimized)",
        "asset": "BTCUSDT",
        "timeframe": "4H signals on 15m display",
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
            "bb_slope_threshold": BB_SLOPE_THRESHOLD
        }
    }

    indicators = []
    for _, row in df_4h_filtered.iterrows():
        if pd.notna(row['crsi']) and pd.notna(row['bb_slope']):
            indicators.append({
                "time": int(row['time']),
                "crsi": round(row['crsi'], 2),
                "bb_slope": round(row['bb_slope'], 4),
                "close": round(row['close'], 2)
            })

    trades_data = [{
        "direction": t.direction,
        "entry_time": t.entry_time,
        "entry_price": round(t.entry_price, 2),
        "exit_time": t.exit_time,
        "exit_price": round(t.exit_price, 2) if t.exit_price else None,
        "pnl_pct": t.pnl_pct,
        "bars_held": t.bars_held,
        "exit_reason": t.exit_reason,
        "crsi_at_entry": t.crsi_at_entry
    } for t in trades]

    output = {"meta": meta, "indicators": indicators, "trades": trades_data}

    with open(OUTPUT_DIR / 'strategy_data.json', 'w') as f:
        json.dump(output, f)

    print(f"  strategy_data.json: {len(indicators)} indicators, {len(trades_data)} trades")

    print("\n" + "=" * 80)
    print("Export Complete! Open http://localhost:8080")
    print("=" * 80)


if __name__ == '__main__':
    main()
