"""
Professional Trade Analysis
================================================================================
Deep dive into trade statistics to understand:
- Why high win rate but high drawdown?
- Winner vs loser asymmetry
- Trade clustering and streaks
- Drawdown decomposition
- Risk/reward analysis
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade


@dataclass
class StrategyParams:
    long_entry: float = 35.0
    long_exit: float = 60.0
    long_max_hold: int = 8
    short_entry: float = 85.0
    short_exit: float = 30.0
    short_max_hold: int = 12
    ema_period: int = 200


def run_strategy(df: pd.DataFrame, params: StrategyParams) -> List[Trade]:
    """Run combined long/short strategy."""
    trades = []
    current_trade = None
    ema = df['close'].ewm(span=params.ema_period, adjust=False).mean()

    for i in range(len(df)):
        row = df.iloc[i]
        ts = row.name
        if pd.isna(row['crsi']) or pd.isna(ema.iloc[i]):
            continue

        price = row['close']
        crsi = row['crsi']
        trend_up = price > ema.iloc[i]
        trend_down = price < ema.iloc[i]

        if current_trade is not None:
            current_trade.bars_held += 1

            if current_trade.direction == 'long':
                exit_signal = crsi > params.long_exit
                time_exit = current_trade.bars_held >= params.long_max_hold
                if exit_signal or time_exit:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if exit_signal else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:
                exit_signal = crsi < params.short_exit
                time_exit = current_trade.bars_held >= params.short_max_hold
                if exit_signal or time_exit:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if exit_signal else 'time'
                    current_trade.pnl_pct = (current_trade.entry_price - price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            continue

        if current_trade is None:
            if trend_up and crsi < params.long_entry:
                current_trade = Trade(direction='long', entry_time=ts, entry_price=price, crsi_at_entry=crsi)
            elif trend_down and crsi > params.short_entry:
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


def analyze_trades(trades: List[Trade], df: pd.DataFrame):
    """Comprehensive trade analysis."""

    print("=" * 100)
    print("PROFESSIONAL TRADE ANALYSIS")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Trades: {len(trades)}")

    # Convert to DataFrame for analysis
    trade_df = pd.DataFrame([{
        'entry_time': t.entry_time,
        'exit_time': t.exit_time,
        'direction': t.direction,
        'entry_price': t.entry_price,
        'exit_price': t.exit_price,
        'crsi_entry': t.crsi_at_entry,
        'bars_held': t.bars_held,
        'exit_reason': t.exit_reason,
        'pnl_pct': t.pnl_pct
    } for t in trades])

    trade_df['is_winner'] = trade_df['pnl_pct'] > 0
    trade_df['pnl_abs'] = abs(trade_df['pnl_pct'])

    # =========================================================================
    # 1. WINNER VS LOSER ASYMMETRY ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("1. WINNER VS LOSER ASYMMETRY (The Core Problem)")
    print("=" * 100)

    winners = trade_df[trade_df['is_winner']]
    losers = trade_df[~trade_df['is_winner']]

    print(f"\n{'Metric':<25} {'Winners':>15} {'Losers':>15} {'Ratio':>15}")
    print("-" * 75)
    print(f"{'Count':<25} {len(winners):>15} {len(losers):>15} {len(winners)/len(losers):>15.2f}")
    print(f"{'Average P&L':<25} {winners['pnl_pct'].mean():>+14.3f}% {losers['pnl_pct'].mean():>+14.3f}% {abs(winners['pnl_pct'].mean()/losers['pnl_pct'].mean()):>15.2f}")
    print(f"{'Median P&L':<25} {winners['pnl_pct'].median():>+14.3f}% {losers['pnl_pct'].median():>+14.3f}% {abs(winners['pnl_pct'].median()/losers['pnl_pct'].median()):>15.2f}")
    print(f"{'Max P&L':<25} {winners['pnl_pct'].max():>+14.3f}% {losers['pnl_pct'].min():>+14.3f}%")
    print(f"{'Std Dev':<25} {winners['pnl_pct'].std():>15.3f} {losers['pnl_pct'].std():>15.3f}")
    print(f"{'Total P&L':<25} {winners['pnl_pct'].sum():>+14.1f}% {losers['pnl_pct'].sum():>+14.1f}%")

    # Key insight
    avg_win = winners['pnl_pct'].mean()
    avg_loss = abs(losers['pnl_pct'].mean())
    win_rate = len(winners) / len(trade_df)

    print(f"\n>>> KEY INSIGHT: Win/Loss Ratio = {avg_win/avg_loss:.2f}")
    print(f"    Average Winner: +{avg_win:.3f}%")
    print(f"    Average Loser:  -{avg_loss:.3f}%")
    print(f"    Winners are {avg_loss/avg_win:.1f}x SMALLER than losers!")

    # Expected value
    expected_value = (win_rate * avg_win) - ((1-win_rate) * avg_loss)
    print(f"\n>>> EXPECTED VALUE PER TRADE: {expected_value:+.4f}%")
    print(f"    (Win Rate * Avg Win) - (Loss Rate * Avg Loss)")
    print(f"    ({win_rate:.1%} * {avg_win:.3f}%) - ({1-win_rate:.1%} * {avg_loss:.3f}%)")

    # =========================================================================
    # 2. P&L DISTRIBUTION ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("2. P&L DISTRIBUTION ANALYSIS")
    print("=" * 100)

    # Percentile analysis
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    print(f"\n{'Percentile':<15} {'P&L %':>15}")
    print("-" * 35)
    for p in percentiles:
        val = np.percentile(trade_df['pnl_pct'], p)
        print(f"{p}th{'':<12} {val:>+14.3f}%")

    # Histogram buckets
    print(f"\n--- P&L DISTRIBUTION BUCKETS ---")
    buckets = [(-100, -5), (-5, -3), (-3, -2), (-2, -1), (-1, -0.5), (-0.5, 0),
               (0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5), (5, 100)]

    print(f"\n{'P&L Range':<15} {'Count':>10} {'% of Trades':>15} {'Cumulative':>15}")
    print("-" * 60)
    cumulative = 0
    for low, high in buckets:
        count = len(trade_df[(trade_df['pnl_pct'] >= low) & (trade_df['pnl_pct'] < high)])
        pct = count / len(trade_df) * 100
        cumulative += pct
        label = f"{low:+.1f}% to {high:+.1f}%"
        print(f"{label:<15} {count:>10} {pct:>14.1f}% {cumulative:>14.1f}%")

    # =========================================================================
    # 3. TAIL RISK ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("3. TAIL RISK ANALYSIS (Extreme Losses)")
    print("=" * 100)

    # Worst trades
    worst_10 = trade_df.nsmallest(10, 'pnl_pct')
    print(f"\n--- 10 WORST TRADES ---")
    print(f"{'Entry Time':<22} {'Dir':<6} {'Entry$':>12} {'Exit$':>12} {'CRSI':>8} {'Bars':>6} {'P&L%':>10}")
    print("-" * 85)
    for _, t in worst_10.iterrows():
        print(f"{str(t['entry_time']):<22} {t['direction']:<6} ${t['entry_price']:>10,.0f} ${t['exit_price']:>10,.0f} "
              f"{t['crsi_entry']:>7.1f} {t['bars_held']:>6} {t['pnl_pct']:>+9.2f}%")

    # Tail statistics
    tail_5pct = trade_df.nsmallest(int(len(trade_df) * 0.05), 'pnl_pct')
    tail_10pct = trade_df.nsmallest(int(len(trade_df) * 0.10), 'pnl_pct')

    print(f"\n--- TAIL RISK STATISTICS ---")
    print(f"Worst 5% of trades ({len(tail_5pct)} trades):")
    print(f"  Average Loss: {tail_5pct['pnl_pct'].mean():+.2f}%")
    print(f"  Total Loss: {tail_5pct['pnl_pct'].sum():+.1f}%")
    print(f"  % of Total Losses: {tail_5pct['pnl_pct'].sum() / losers['pnl_pct'].sum() * 100:.1f}%")

    print(f"\nWorst 10% of trades ({len(tail_10pct)} trades):")
    print(f"  Average Loss: {tail_10pct['pnl_pct'].mean():+.2f}%")
    print(f"  Total Loss: {tail_10pct['pnl_pct'].sum():+.1f}%")
    print(f"  % of Total Losses: {tail_10pct['pnl_pct'].sum() / losers['pnl_pct'].sum() * 100:.1f}%")

    # =========================================================================
    # 4. CONSECUTIVE LOSS ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("4. CONSECUTIVE LOSS ANALYSIS (Drawdown Drivers)")
    print("=" * 100)

    # Calculate streaks
    trade_df['streak'] = 0
    streak = 0
    for i in range(len(trade_df)):
        if trade_df.iloc[i]['is_winner']:
            if streak < 0:
                streak = 1
            else:
                streak += 1
        else:
            if streak > 0:
                streak = -1
            else:
                streak -= 1
        trade_df.iloc[i, trade_df.columns.get_loc('streak')] = streak

    # Find losing streaks
    losing_streaks = []
    current_streak_start = None
    current_streak_loss = 0

    for i in range(len(trade_df)):
        if trade_df.iloc[i]['streak'] < 0:
            if current_streak_start is None:
                current_streak_start = i
                current_streak_loss = trade_df.iloc[i]['pnl_pct']
            else:
                current_streak_loss += trade_df.iloc[i]['pnl_pct']
        else:
            if current_streak_start is not None:
                streak_len = i - current_streak_start
                losing_streaks.append({
                    'start_idx': current_streak_start,
                    'length': streak_len,
                    'total_loss': current_streak_loss,
                    'start_time': trade_df.iloc[current_streak_start]['entry_time'],
                    'end_time': trade_df.iloc[i-1]['exit_time']
                })
                current_streak_start = None
                current_streak_loss = 0

    losing_streaks_df = pd.DataFrame(losing_streaks)

    if len(losing_streaks_df) > 0:
        print(f"\n--- LOSING STREAK STATISTICS ---")
        print(f"Total Losing Streaks: {len(losing_streaks_df)}")
        print(f"Average Streak Length: {losing_streaks_df['length'].mean():.1f} trades")
        print(f"Max Streak Length: {losing_streaks_df['length'].max()} trades")
        print(f"Average Streak Loss: {losing_streaks_df['total_loss'].mean():.2f}%")

        # Worst streaks
        print(f"\n--- 10 WORST LOSING STREAKS ---")
        worst_streaks = losing_streaks_df.nsmallest(10, 'total_loss')
        print(f"{'Start Time':<22} {'Length':>8} {'Total Loss%':>12}")
        print("-" * 50)
        for _, s in worst_streaks.iterrows():
            print(f"{str(s['start_time']):<22} {s['length']:>8} {s['total_loss']:>+11.2f}%")

    # =========================================================================
    # 5. DRAWDOWN DECOMPOSITION
    # =========================================================================
    print("\n" + "=" * 100)
    print("5. DRAWDOWN DECOMPOSITION")
    print("=" * 100)

    # Calculate equity curve and drawdowns
    equity = [100]
    for pnl in trade_df['pnl_pct']:
        equity.append(equity[-1] * (1 + pnl/100))

    equity = np.array(equity[1:])
    trade_df['equity'] = equity
    peak = np.maximum.accumulate(equity)
    trade_df['drawdown'] = (peak - equity) / peak * 100

    # Find drawdown periods
    in_drawdown = False
    dd_start = None
    dd_peak = None
    drawdown_periods = []

    for i in range(len(trade_df)):
        if trade_df.iloc[i]['drawdown'] > 0 and not in_drawdown:
            in_drawdown = True
            dd_start = i
            dd_peak = peak[i]
        elif trade_df.iloc[i]['drawdown'] == 0 and in_drawdown:
            in_drawdown = False
            dd_trough = trade_df.iloc[dd_start:i]['equity'].min()
            dd_depth = (dd_peak - dd_trough) / dd_peak * 100
            dd_length = i - dd_start
            drawdown_periods.append({
                'start_idx': dd_start,
                'end_idx': i,
                'start_time': trade_df.iloc[dd_start]['entry_time'],
                'end_time': trade_df.iloc[i-1]['exit_time'],
                'depth': dd_depth,
                'length': dd_length
            })

    if drawdown_periods:
        dd_df = pd.DataFrame(drawdown_periods)
        print(f"\n--- DRAWDOWN PERIODS > 10% ---")
        major_dd = dd_df[dd_df['depth'] > 10].sort_values('depth', ascending=False)

        print(f"{'Start Time':<22} {'End Time':<22} {'Depth%':>10} {'Trades':>10}")
        print("-" * 70)
        for _, d in major_dd.iterrows():
            print(f"{str(d['start_time']):<22} {str(d['end_time']):<22} {d['depth']:>9.1f}% {d['length']:>10}")

    # =========================================================================
    # 6. EXIT REASON ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("6. EXIT REASON ANALYSIS")
    print("=" * 100)

    exit_analysis = trade_df.groupby(['direction', 'exit_reason']).agg({
        'pnl_pct': ['count', 'mean', 'sum'],
        'is_winner': 'mean'
    }).round(3)
    exit_analysis.columns = ['Count', 'Avg P&L', 'Total P&L', 'Win Rate']

    print(f"\n{'Direction':<10} {'Exit Reason':<12} {'Count':>8} {'Avg P&L%':>12} {'Total P&L%':>12} {'Win Rate':>10}")
    print("-" * 75)
    for (direction, exit_reason), row in exit_analysis.iterrows():
        print(f"{direction:<10} {exit_reason:<12} {row['Count']:>8.0f} {row['Avg P&L']:>+11.3f}% "
              f"{row['Total P&L']:>+11.1f}% {row['Win Rate']:>9.1%}")

    # =========================================================================
    # 7. CRSI ENTRY LEVEL ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("7. CRSI ENTRY LEVEL ANALYSIS")
    print("=" * 100)

    # Long trades by CRSI entry level
    long_trades = trade_df[trade_df['direction'] == 'long'].copy()
    long_trades['crsi_bin'] = pd.cut(long_trades['crsi_entry'], bins=[0, 10, 15, 20, 25, 30, 35, 100])

    print(f"\n--- LONG TRADES BY CRSI ENTRY LEVEL ---")
    long_by_crsi = long_trades.groupby('crsi_bin').agg({
        'pnl_pct': ['count', 'mean', 'sum'],
        'is_winner': 'mean'
    }).round(3)
    long_by_crsi.columns = ['Count', 'Avg P&L', 'Total P&L', 'Win Rate']

    print(f"{'CRSI Range':<15} {'Count':>8} {'Avg P&L%':>12} {'Total P&L%':>12} {'Win Rate':>10}")
    print("-" * 65)
    for crsi_bin, row in long_by_crsi.iterrows():
        print(f"{str(crsi_bin):<15} {row['Count']:>8.0f} {row['Avg P&L']:>+11.3f}% "
              f"{row['Total P&L']:>+11.1f}% {row['Win Rate']:>9.1%}")

    # Short trades by CRSI entry level
    short_trades = trade_df[trade_df['direction'] == 'short'].copy()
    short_trades['crsi_bin'] = pd.cut(short_trades['crsi_entry'], bins=[0, 85, 90, 95, 100])

    print(f"\n--- SHORT TRADES BY CRSI ENTRY LEVEL ---")
    short_by_crsi = short_trades.groupby('crsi_bin').agg({
        'pnl_pct': ['count', 'mean', 'sum'],
        'is_winner': 'mean'
    }).round(3)
    short_by_crsi.columns = ['Count', 'Avg P&L', 'Total P&L', 'Win Rate']

    print(f"{'CRSI Range':<15} {'Count':>8} {'Avg P&L%':>12} {'Total P&L%':>12} {'Win Rate':>10}")
    print("-" * 65)
    for crsi_bin, row in short_by_crsi.iterrows():
        print(f"{str(crsi_bin):<15} {row['Count']:>8.0f} {row['Avg P&L']:>+11.3f}% "
              f"{row['Total P&L']:>+11.1f}% {row['Win Rate']:>9.1%}")

    # =========================================================================
    # 8. BARS HELD ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("8. HOLDING PERIOD ANALYSIS")
    print("=" * 100)

    print(f"\n--- P&L BY BARS HELD ---")
    by_bars = trade_df.groupby('bars_held').agg({
        'pnl_pct': ['count', 'mean', 'sum'],
        'is_winner': 'mean'
    }).round(3)
    by_bars.columns = ['Count', 'Avg P&L', 'Total P&L', 'Win Rate']

    print(f"{'Bars Held':>10} {'Count':>8} {'Avg P&L%':>12} {'Total P&L%':>12} {'Win Rate':>10}")
    print("-" * 55)
    for bars, row in by_bars.iterrows():
        print(f"{bars:>10} {row['Count']:>8.0f} {row['Avg P&L']:>+11.3f}% "
              f"{row['Total P&L']:>+11.1f}% {row['Win Rate']:>9.1%}")

    # =========================================================================
    # 9. TIME-BASED PATTERN ANALYSIS
    # =========================================================================
    print("\n" + "=" * 100)
    print("9. TIME-BASED PATTERN ANALYSIS")
    print("=" * 100)

    trade_df['entry_hour'] = pd.to_datetime(trade_df['entry_time']).dt.hour
    trade_df['entry_dow'] = pd.to_datetime(trade_df['entry_time']).dt.dayofweek
    trade_df['entry_month'] = pd.to_datetime(trade_df['entry_time']).dt.month

    # By hour
    print(f"\n--- P&L BY ENTRY HOUR (UTC) ---")
    by_hour = trade_df.groupby('entry_hour').agg({
        'pnl_pct': ['count', 'mean'],
        'is_winner': 'mean'
    }).round(3)
    by_hour.columns = ['Count', 'Avg P&L', 'Win Rate']

    print(f"{'Hour':>6} {'Count':>8} {'Avg P&L%':>12} {'Win Rate':>10}")
    print("-" * 40)
    for hour, row in by_hour.iterrows():
        print(f"{hour:>6} {row['Count']:>8.0f} {row['Avg P&L']:>+11.3f}% {row['Win Rate']:>9.1%}")

    # By day of week
    print(f"\n--- P&L BY DAY OF WEEK ---")
    dow_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday',
                 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
    by_dow = trade_df.groupby('entry_dow').agg({
        'pnl_pct': ['count', 'mean', 'sum'],
        'is_winner': 'mean'
    }).round(3)
    by_dow.columns = ['Count', 'Avg P&L', 'Total P&L', 'Win Rate']

    print(f"{'Day':<12} {'Count':>8} {'Avg P&L%':>12} {'Total P&L%':>12} {'Win Rate':>10}")
    print("-" * 60)
    for dow, row in by_dow.iterrows():
        print(f"{dow_names[dow]:<12} {row['Count']:>8.0f} {row['Avg P&L']:>+11.3f}% "
              f"{row['Total P&L']:>+11.1f}% {row['Win Rate']:>9.1%}")

    # =========================================================================
    # 10. DIAGNOSIS AND RECOMMENDATIONS
    # =========================================================================
    print("\n" + "=" * 100)
    print("10. DIAGNOSIS AND RECOMMENDATIONS")
    print("=" * 100)

    print(f"""
    ============================================================
    ROOT CAUSE ANALYSIS: Why High Win Rate + High Drawdown?
    ============================================================

    FINDING #1: ASYMMETRIC RISK/REWARD
    -----------------------------------
    - Average Winner: +{avg_win:.3f}%
    - Average Loser:  -{avg_loss:.3f}%
    - Win/Loss Ratio: {avg_win/avg_loss:.2f}

    PROBLEM: Your winners are {avg_loss/avg_win:.1f}x SMALLER than losers.
    With 70% win rate, you need Win/Loss ratio > 0.43 to be profitable.
    Current ratio ({avg_win/avg_loss:.2f}) is barely above breakeven.

    FINDING #2: FAT TAIL LOSSES
    -----------------------------------
    - Worst 5% of trades ({len(tail_5pct)}) account for {tail_5pct['pnl_pct'].sum() / losers['pnl_pct'].sum() * 100:.1f}% of all losses
    - Worst 10% of trades ({len(tail_10pct)}) account for {tail_10pct['pnl_pct'].sum() / losers['pnl_pct'].sum() * 100:.1f}% of all losses

    PROBLEM: A few catastrophic losses drive most of the drawdown.
    These are likely trend reversals or gap events.

    FINDING #3: TIME EXIT PERFORMANCE
    -----------------------------------""")

    time_exits = trade_df[trade_df['exit_reason'] == 'time']
    signal_exits = trade_df[trade_df['exit_reason'] == 'signal']

    print(f"""    - Time exits: {len(time_exits)} trades, Avg P&L: {time_exits['pnl_pct'].mean():+.3f}%
    - Signal exits: {len(signal_exits)} trades, Avg P&L: {signal_exits['pnl_pct'].mean():+.3f}%

    PROBLEM: Time exits often happen on losing trades that never recovered.

    ============================================================
    RECOMMENDATIONS TO IMPROVE STRATEGY
    ============================================================

    1. ADD STOP LOSS
       - Current: No stop loss, trades can lose 10%+
       - Suggestion: Add 2-3% stop loss to limit tail risk
       - Trade-off: Will reduce win rate but improve risk/reward

    2. TIGHTEN CRSI ENTRY
       - More extreme CRSI (< 15 instead of < 35) may give better entries
       - Fewer trades but higher quality

    3. ADD VOLATILITY FILTER
       - Avoid entries during high volatility (e.g., ATR > threshold)
       - Large losses often occur in volatile periods

    4. SCALE EXIT
       - Exit 50% at CRSI=50, remaining 50% at CRSI=60
       - Locks in profits, reduces reversal risk

    5. TRAILING STOP
       - After X% profit, add trailing stop to protect gains
       - Lets winners run while limiting reversal losses
    """)

    print("=" * 100)
    print("END OF TRADE ANALYSIS")
    print("=" * 100)


def main():
    # Load data
    print("Loading data...")
    df = load_data('btc')
    df = calculate_indicators(df)

    # Run strategy
    params = StrategyParams()
    trades = run_strategy(df, params)

    # Analyze
    analyze_trades(trades, df)


if __name__ == '__main__':
    main()
