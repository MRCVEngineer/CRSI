"""
Connors RSI (CRSI) Mean Reversion Strategy
================================================================================
A well-documented mean reversion strategy based on Larry Connors' research.

CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3

Entry:
- LONG: CRSI < oversold threshold AND price > SMA200 (trend filter)
- SHORT: CRSI > overbought threshold AND price < SMA200 (trend filter)

Exit:
- CRSI crosses 50 (mean reversion complete)
- Max hold bars reached

Reference: "Short-Term Trading Strategies That Work" by Larry Connors
================================================================================
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Literal
from datetime import datetime


@dataclass
class Trade:
    """Represents a single trade."""
    direction: Literal['long', 'short']
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_pct: float = 0.0
    bars_held: int = 0
    crsi_at_entry: float = 0.0


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all indicators needed for CRSI strategy.

    Indicators:
    - RSI(3): 3-period RSI
    - StreakRSI(2): RSI of up/down streak
    - PercentRank(100): Where today's return ranks vs last 100 periods
    - CRSI: Average of the three above
    - SMA(200): Trend filter
    """
    df = df.copy()

    # Basic calculations
    df['return'] = df['close'].pct_change()

    # RSI calculation helper
    def calc_rsi(series: pd.Series, period: int) -> pd.Series:
        delta = series.diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    # RSI(3) for CRSI
    df['rsi_3'] = calc_rsi(df['close'], 3)

    # RSI(14) for reference
    df['rsi_14'] = calc_rsi(df['close'], 14)

    # SMA(200) for trend filter
    df['sma_200'] = df['close'].rolling(200).mean()

    # Calculate up/down streak
    up_streak = np.zeros(len(df))
    down_streak = np.zeros(len(df))

    for i in range(1, len(df)):
        if df['close'].iloc[i] > df['close'].iloc[i-1]:
            up_streak[i] = up_streak[i-1] + 1
            down_streak[i] = 0
        elif df['close'].iloc[i] < df['close'].iloc[i-1]:
            down_streak[i] = down_streak[i-1] + 1
            up_streak[i] = 0
        else:
            up_streak[i] = 0
            down_streak[i] = 0

    streak = up_streak - down_streak
    df['streak'] = streak

    # StreakRSI - RSI of the streak values (2-period)
    streak_series = pd.Series(streak, index=df.index)
    streak_delta = streak_series.diff()
    streak_gain = streak_delta.where(streak_delta > 0, 0)
    streak_loss = (-streak_delta).where(streak_delta < 0, 0)
    streak_avg_gain = streak_gain.ewm(span=2, adjust=False).mean()
    streak_avg_loss = streak_loss.ewm(span=2, adjust=False).mean()
    streak_rs = streak_avg_gain / streak_avg_loss.replace(0, np.nan)
    df['streak_rsi'] = 100 - (100 / (1 + streak_rs))

    # PercentRank of returns over 100 periods
    def pct_rank_raw(x):
        if len(x) > 1:
            current = x[-1]
            previous = x[:-1]
            return np.sum(current > previous) / (len(x) - 1) * 100
        return 50

    df['pct_rank'] = df['return'].rolling(100).apply(pct_rank_raw, raw=True)

    # Connors RSI = average of three components
    df['crsi'] = (
        df['rsi_3'].fillna(50) +
        df['streak_rsi'].fillna(50) +
        df['pct_rank'].fillna(50)
    ) / 3

    # Fill SMA200 backwards for initial bars
    df['sma_200'] = df['sma_200'].bfill()

    return df


def run_strategy(df: pd.DataFrame,
                 crsi_oversold: float = 30.0,
                 crsi_overbought: float = 70.0,
                 use_trend_filter: bool = True,
                 max_hold: int = 15) -> List[Trade]:
    """
    Run the Connors RSI strategy.

    Parameters:
    -----------
    df : pd.DataFrame
        OHLC data with calculated indicators
    crsi_oversold : float
        CRSI threshold for long entry (default 30)
    crsi_overbought : float
        CRSI threshold for short entry (default 70)
    use_trend_filter : bool
        If True, only long above SMA200, short below SMA200 (CRITICAL)
    max_hold : int
        Maximum bars to hold a trade (default 15)

    Returns:
    --------
    List[Trade] : List of completed trades
    """
    trades = []
    current_trade = None

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name

        if pd.isna(row['crsi']) or pd.isna(row['sma_200']):
            continue

        price = row['close']
        crsi = row['crsi']
        sma_200 = row['sma_200']

        # Manage existing trade
        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                # Exit when CRSI crosses above 50 (mean reversion complete)
                if crsi > 50 or current_trade.bars_held >= max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi > 50 else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:  # short
                # Exit when CRSI crosses below 50
                if crsi < 50 or current_trade.bars_held >= max_hold:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if crsi < 50 else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            continue

        # New entry conditions
        if current_trade is None:
            # Trend filter: only trade in direction of trend
            if use_trend_filter:
                can_long = price > sma_200
                can_short = price < sma_200
            else:
                can_long = True
                can_short = True

            # LONG: CRSI deeply oversold
            if can_long and crsi < crsi_oversold:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )
            # SHORT: CRSI deeply overbought
            elif can_short and crsi > crsi_overbought:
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
