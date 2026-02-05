"""
Find Optimal Max Hold Period
================================================================================
Test max_hold from 1 to 20 bars to find the optimal setting.
Key insight: Signal exits are good, Time exits are bad.
================================================================================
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


def analyze_trades(trades: List[Trade], df: pd.DataFrame) -> dict:
    """Calculate metrics for trades."""
    if not trades:
        return {}

    returns = [t.pnl_pct for t in trades]
    winners = [r for r in returns if r > 0]
    losers = [r for r in returns if r <= 0]

    signal_exits = [t for t in trades if t.exit_reason == 'signal']
    time_exits = [t for t in trades if t.exit_reason == 'time']

    # Calculate max drawdown
    equity = [100]
    for r in returns:
        equity.append(equity[-1] * (1 + r/100))
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak * 100
    max_dd = np.max(drawdown)

    # Sharpe
    if len(returns) > 1 and np.std(returns) > 0:
        data_years = (df.index[-1] - df.index[0]).days / 365.25
        trades_per_year = len(trades) / data_years
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(trades_per_year)
    else:
        sharpe = 0

    return {
        'n_trades': len(trades),
        'total_return': sum(returns),
        'sharpe': sharpe,
        'win_rate': len(winners) / len(trades) * 100,
        'max_dd': max_dd,
        'avg_trade': np.mean(returns),
        'avg_winner': np.mean(winners) if winners else 0,
        'avg_loser': np.mean(losers) if losers else 0,
        'n_signal_exits': len(signal_exits),
        'n_time_exits': len(time_exits),
        'pct_signal_exits': len(signal_exits) / len(trades) * 100,
        'signal_exit_wr': len([t for t in signal_exits if t.pnl_pct > 0]) / len(signal_exits) * 100 if signal_exits else 0,
        'time_exit_wr': len([t for t in time_exits if t.pnl_pct > 0]) / len(time_exits) * 100 if time_exits else 0,
        'signal_exit_avg': np.mean([t.pnl_pct for t in signal_exits]) if signal_exits else 0,
        'time_exit_avg': np.mean([t.pnl_pct for t in time_exits]) if time_exits else 0,
    }


def main():
    print("=" * 120)
    print("OPTIMAL MAX HOLD ANALYSIS")
    print("=" * 120)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    # Test max_hold from 1 to 20
    print("\n" + "=" * 120)
    print("TESTING MAX HOLD FROM 1 TO 20 BARS")
    print("=" * 120)

    results = []
    for max_hold in range(1, 21):
        trades = run_strategy(df, max_hold)
        metrics = analyze_trades(trades, df)
        metrics['max_hold'] = max_hold
        results.append(metrics)

    results_df = pd.DataFrame(results)

    # Main comparison table
    print(f"\n{'MaxHold':>8} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8} "
          f"{'Signal%':>9} {'SigWR%':>8} {'TimeWR%':>9} {'SigAvg%':>9} {'TimeAvg%':>10}")
    print("-" * 120)

    for _, row in results_df.iterrows():
        print(f"{row['max_hold']:>8} {row['n_trades']:>8} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}% {row['pct_signal_exits']:>8.1f}% "
              f"{row['signal_exit_wr']:>7.1f}% {row['time_exit_wr']:>8.1f}% "
              f"{row['signal_exit_avg']:>+8.3f}% {row['time_exit_avg']:>+9.3f}%")

    # Find optimal by different criteria
    print("\n" + "=" * 120)
    print("OPTIMAL MAX HOLD BY DIFFERENT CRITERIA")
    print("=" * 120)

    best_sharpe = results_df.loc[results_df['sharpe'].idxmax()]
    best_return = results_df.loc[results_df['total_return'].idxmax()]
    best_return_dd = results_df.loc[(results_df['total_return'] / results_df['max_dd']).idxmax()]
    lowest_dd = results_df.loc[results_df['max_dd'].idxmin()]

    print(f"\nBest by Sharpe Ratio:")
    print(f"  Max Hold: {best_sharpe['max_hold']} bars ({best_sharpe['max_hold']*4} hours)")
    print(f"  Return: {best_sharpe['total_return']:+.1f}%, Sharpe: {best_sharpe['sharpe']:.2f}, "
          f"MaxDD: {best_sharpe['max_dd']:.1f}%, WinRate: {best_sharpe['win_rate']:.1f}%")

    print(f"\nBest by Total Return:")
    print(f"  Max Hold: {best_return['max_hold']} bars ({best_return['max_hold']*4} hours)")
    print(f"  Return: {best_return['total_return']:+.1f}%, Sharpe: {best_return['sharpe']:.2f}, "
          f"MaxDD: {best_return['max_dd']:.1f}%, WinRate: {best_return['win_rate']:.1f}%")

    print(f"\nBest by Return/MaxDD Ratio:")
    print(f"  Max Hold: {best_return_dd['max_hold']} bars ({best_return_dd['max_hold']*4} hours)")
    print(f"  Return: {best_return_dd['total_return']:+.1f}%, Sharpe: {best_return_dd['sharpe']:.2f}, "
          f"MaxDD: {best_return_dd['max_dd']:.1f}%, WinRate: {best_return_dd['win_rate']:.1f}%")

    print(f"\nLowest Max Drawdown:")
    print(f"  Max Hold: {lowest_dd['max_hold']} bars ({lowest_dd['max_hold']*4} hours)")
    print(f"  Return: {lowest_dd['total_return']:+.1f}%, Sharpe: {lowest_dd['sharpe']:.2f}, "
          f"MaxDD: {lowest_dd['max_dd']:.1f}%, WinRate: {lowest_dd['win_rate']:.1f}%")

    # Key insight about max_hold=1
    print("\n" + "=" * 120)
    print("WHY MAX_HOLD=1 DOESN'T GIVE 100% WIN RATE")
    print("=" * 120)

    mh1 = results_df[results_df['max_hold'] == 1].iloc[0]
    print(f"\nWith max_hold=1:")
    print(f"  Total Trades: {mh1['n_trades']}")
    print(f"  Signal Exits: {mh1['n_signal_exits']} ({mh1['pct_signal_exits']:.1f}%) - WR: {mh1['signal_exit_wr']:.1f}%")
    print(f"  Time Exits: {mh1['n_time_exits']} ({100-mh1['pct_signal_exits']:.1f}%) - WR: {mh1['time_exit_wr']:.1f}%")
    print(f"\n  The ~{mh1['n_signal_exits']:.0f} signal exits are trades where CRSI crossed exit threshold in 1 bar.")
    print(f"  The ~{mh1['n_time_exits']:.0f} time exits are trades FORCED to exit - they didn't get a signal!")
    print(f"  These forced exits have {mh1['time_exit_wr']:.1f}% win rate, dragging down overall WR.")

    # Trade-off visualization
    print("\n" + "=" * 120)
    print("THE TRADE-OFF: SIGNAL EXITS vs TIME EXITS")
    print("=" * 120)
    print("\nAs max_hold increases:")
    print("  - More trades get a chance to hit signal exit (good)")
    print("  - But trades that never get signal keep losing more (bad)")
    print("\nAs max_hold decreases:")
    print("  - Bad trades are cut off earlier (good)")
    print("  - But good trades that need more time are also cut off (bad)")

    print(f"\n{'MaxHold':>8} {'Signal Exits':>15} {'Time Exits':>15} {'Signal WR':>12} {'Time WR':>12}")
    print("-" * 70)
    for _, row in results_df.iterrows():
        print(f"{row['max_hold']:>8} {row['n_signal_exits']:>15} {row['n_time_exits']:>15} "
              f"{row['signal_exit_wr']:>11.1f}% {row['time_exit_wr']:>11.1f}%")

    # Recommendation
    print("\n" + "=" * 120)
    print("RECOMMENDATION")
    print("=" * 120)

    # Find the "sweet spot" - highest Sharpe with reasonable return
    # Or use a composite score
    results_df['score'] = (results_df['sharpe'] / results_df['sharpe'].max() * 0.4 +
                           results_df['total_return'] / results_df['total_return'].max() * 0.4 +
                           (1 - results_df['max_dd'] / results_df['max_dd'].max()) * 0.2)

    best_overall = results_df.loc[results_df['score'].idxmax()]

    print(f"\nOptimal Max Hold (balanced score): {best_overall['max_hold']} bars ({best_overall['max_hold']*4} hours)")
    print(f"\nPerformance:")
    print(f"  Total Return: {best_overall['total_return']:+.1f}%")
    print(f"  Sharpe Ratio: {best_overall['sharpe']:.2f}")
    print(f"  Win Rate: {best_overall['win_rate']:.1f}%")
    print(f"  Max Drawdown: {best_overall['max_dd']:.1f}%")
    print(f"  Signal Exit %: {best_overall['pct_signal_exits']:.1f}%")
    print(f"  Time Exit %: {100-best_overall['pct_signal_exits']:.1f}%")

    print("\n" + "=" * 120)
    print("END OF ANALYSIS")
    print("=" * 120)


if __name__ == '__main__':
    main()
