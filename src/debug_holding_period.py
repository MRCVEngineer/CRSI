"""
Debug: Compare holding period distributions between max_hold=8 and max_hold=3
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade


def run_strategy(df: pd.DataFrame, max_hold: int,
                 long_entry: float = 35.0, long_exit: float = 60.0,
                 short_entry: float = 85.0, short_exit: float = 30.0) -> List[Trade]:
    """Run strategy with specified max hold."""
    trades = []
    current_trade = None
    ema_200 = df['close'].ewm(span=200, adjust=False).mean()

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name
        if pd.isna(row['crsi']) or pd.isna(ema_200.iloc[i]):
            continue

        price = row['close']
        crsi = row['crsi']
        trend_up = price > ema_200.iloc[i]
        trend_down = price < ema_200.iloc[i]

        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                exit_signal = crsi > long_exit
                time_exit = current_trade.bars_held >= max_hold
                if exit_signal or time_exit:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if exit_signal else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:
                exit_signal = crsi < short_exit
                time_exit = current_trade.bars_held >= max_hold
                if exit_signal or time_exit:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if exit_signal else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            continue

        if current_trade is None:
            if trend_up and crsi < long_entry:
                current_trade = Trade(direction='long', entry_time=ts, entry_price=price, crsi_at_entry=crsi)
            elif trend_down and crsi > short_entry:
                current_trade = Trade(direction='short', entry_time=ts, entry_price=price, crsi_at_entry=crsi)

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


def analyze_holding_period(trades: List[Trade], label: str):
    """Analyze trades by holding period."""
    print(f"\n{'='*80}")
    print(f"HOLDING PERIOD ANALYSIS: {label}")
    print(f"{'='*80}")

    if not trades:
        print("No trades!")
        return

    trade_df = pd.DataFrame([{
        'bars_held': t.bars_held,
        'pnl_pct': t.pnl_pct,
        'is_winner': t.pnl_pct > 0,
        'exit_reason': t.exit_reason
    } for t in trades])

    print(f"\nTotal trades: {len(trades)}")
    print(f"Total return: {trade_df['pnl_pct'].sum():+.1f}%")
    print(f"Overall win rate: {trade_df['is_winner'].mean()*100:.1f}%")

    # By bars held
    print(f"\n{'Bars':<6} {'Count':>8} {'Avg P&L':>10} {'Total P&L':>12} {'Win Rate':>10} {'Signal':>8} {'Time':>8}")
    print("-" * 75)

    for bars in sorted(trade_df['bars_held'].unique()):
        subset = trade_df[trade_df['bars_held'] == bars]
        signal_exits = len(subset[subset['exit_reason'] == 'signal'])
        time_exits = len(subset[subset['exit_reason'] == 'time'])
        print(f"{bars:<6} {len(subset):>8} {subset['pnl_pct'].mean():>+9.3f}% {subset['pnl_pct'].sum():>+11.1f}% "
              f"{subset['is_winner'].mean()*100:>9.1f}% {signal_exits:>8} {time_exits:>8}")

    # Summary by exit reason
    print(f"\n--- BY EXIT REASON ---")
    for reason in trade_df['exit_reason'].unique():
        subset = trade_df[trade_df['exit_reason'] == reason]
        print(f"{reason:<10}: {len(subset):>6} trades, Avg P&L: {subset['pnl_pct'].mean():>+.3f}%, "
              f"Win Rate: {subset['is_winner'].mean()*100:.1f}%")


def main():
    print("=" * 80)
    print("DEBUG: HOLDING PERIOD COMPARISON")
    print("=" * 80)

    # Load data
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Data: {len(df)} bars")

    # Run with max_hold = 8
    trades_8 = run_strategy(df, max_hold=8)
    analyze_holding_period(trades_8, "MAX HOLD = 8 bars")

    # Run with max_hold = 3
    trades_3 = run_strategy(df, max_hold=3)
    analyze_holding_period(trades_3, "MAX HOLD = 3 bars")

    # Run with max_hold = 2
    trades_2 = run_strategy(df, max_hold=2)
    analyze_holding_period(trades_2, "MAX HOLD = 2 bars")

    # Key comparison
    print("\n" + "=" * 80)
    print("KEY COMPARISON")
    print("=" * 80)

    # Calculate what SHOULD happen if we only kept bar 1-2 trades from max_hold=8
    trades_8_df = pd.DataFrame([{
        'bars_held': t.bars_held,
        'pnl_pct': t.pnl_pct,
        'is_winner': t.pnl_pct > 0
    } for t in trades_8])

    bar_1_2_only = trades_8_df[trades_8_df['bars_held'] <= 2]

    print(f"\nFrom MAX_HOLD=8, if we ONLY counted bar 1-2 trades:")
    print(f"  Trades: {len(bar_1_2_only)}")
    print(f"  Total Return: {bar_1_2_only['pnl_pct'].sum():+.1f}%")
    print(f"  Win Rate: {bar_1_2_only['is_winner'].mean()*100:.1f}%")
    print(f"  Avg Trade: {bar_1_2_only['pnl_pct'].mean():+.3f}%")

    trades_3_df = pd.DataFrame([{
        'bars_held': t.bars_held,
        'pnl_pct': t.pnl_pct,
        'is_winner': t.pnl_pct > 0
    } for t in trades_3])

    bar_1_2_from_3 = trades_3_df[trades_3_df['bars_held'] <= 2]

    print(f"\nFrom MAX_HOLD=3, bar 1-2 trades:")
    print(f"  Trades: {len(bar_1_2_from_3)}")
    print(f"  Total Return: {bar_1_2_from_3['pnl_pct'].sum():+.1f}%")
    print(f"  Win Rate: {bar_1_2_from_3['is_winner'].mean()*100:.1f}%")
    print(f"  Avg Trade: {bar_1_2_from_3['pnl_pct'].mean():+.3f}%")

    print(f"\n>>> The bar 1-2 trades should be IDENTICAL between max_hold=8 and max_hold=3")
    print(f">>> The difference is what happens to trades that DON'T exit by bar 2")

    # What happened to the bar 3+ trades from max_hold=8?
    bar_3_plus = trades_8_df[trades_8_df['bars_held'] >= 3]
    print(f"\nFrom MAX_HOLD=8, bar 3+ trades (would be forced to exit at bar 3 with max_hold=3):")
    print(f"  Trades: {len(bar_3_plus)}")
    print(f"  Total Return: {bar_3_plus['pnl_pct'].sum():+.1f}%")
    print(f"  Win Rate: {bar_3_plus['is_winner'].mean()*100:.1f}%")
    print(f"  Avg Trade: {bar_3_plus['pnl_pct'].mean():+.3f}%")

    bar_3_from_3 = trades_3_df[trades_3_df['bars_held'] == 3]
    print(f"\nFrom MAX_HOLD=3, bar 3 trades (forced exit):")
    print(f"  Trades: {len(bar_3_from_3)}")
    print(f"  Total Return: {bar_3_from_3['pnl_pct'].sum():+.1f}%")
    print(f"  Win Rate: {bar_3_from_3['is_winner'].mean()*100:.1f}%")
    print(f"  Avg Trade: {bar_3_from_3['pnl_pct'].mean():+.3f}%")


if __name__ == '__main__':
    main()
