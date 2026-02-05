"""
MTF Strategy: Better Entry Timing (Not Filtering)
================================================================================
Instead of using LTF patterns to FILTER which trades to take,
use them to get BETTER ENTRY PRICES within the 4H signal bar.

Approach:
1. When 4H signals a trade zone, ALWAYS enter
2. But look for a better price within that 4H bar using LTF data
3. If LTF shows reversal pattern, enter at that price (potentially better)
4. If no LTF pattern, still enter at 4H close (baseline behavior)

This way we don't miss any trades, we just try to improve entry prices.
================================================================================
"""
import pandas as pd
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

from mtf_data_loader import MTFDataLoader
from pattern_detection import PatternScanner


@dataclass
class Trade:
    direction: str
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    pnl_pct: float = 0.0
    bars_held: int = 0
    exit_reason: str = ''
    entry_type: str = '4h'  # '4h' or 'ltf_pattern'
    pattern_used: str = ''


def calculate_crsi(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Connors RSI on a DataFrame with close prices."""
    df = df.copy()

    # RSI(3)
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(span=3, adjust=False).mean()
    avg_loss = loss.ewm(span=3, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['rsi_3'] = 100 - (100 / (1 + rs))

    # Streak RSI(2)
    streak = np.zeros(len(df))
    for i in range(1, len(df)):
        if df['close'].iloc[i] > df['close'].iloc[i-1]:
            streak[i] = streak[i-1] + 1 if streak[i-1] >= 0 else 1
        elif df['close'].iloc[i] < df['close'].iloc[i-1]:
            streak[i] = streak[i-1] - 1 if streak[i-1] <= 0 else -1
        else:
            streak[i] = 0
    df['streak'] = streak

    # RSI of streak
    streak_delta = pd.Series(streak).diff()
    streak_gain = streak_delta.clip(lower=0)
    streak_loss = (-streak_delta).clip(lower=0)
    streak_avg_gain = streak_gain.ewm(span=2, adjust=False).mean()
    streak_avg_loss = streak_loss.ewm(span=2, adjust=False).mean()
    streak_rs = streak_avg_gain / streak_avg_loss.replace(0, np.nan)
    df['streak_rsi'] = 100 - (100 / (1 + streak_rs))

    # Percent Rank(100)
    df['pct_rank'] = df['close'].rolling(100).apply(
        lambda x: (x.iloc[-1] > x.iloc[:-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else 50
    )

    # CRSI = average of the three
    df['crsi'] = (df['rsi_3'].fillna(50) + df['streak_rsi'].fillna(50) + df['pct_rank'].fillna(50)) / 3

    # EMA(200)
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()

    return df


def run_better_entry_strategy(
    df_4h: pd.DataFrame,
    df_ltf: pd.DataFrame,
    ltf_timeframe: str,  # '15m' or '1h'
    long_entry: float = 35.0,
    long_exit: float = 65.0,
    short_entry: float = 85.0,
    short_exit: float = 50.0,
    max_hold: int = 3,
    use_ltf_entry: bool = True
) -> List[Trade]:
    """
    Run strategy with better entry timing.

    If use_ltf_entry=True, look for LTF reversal patterns for better entry.
    If no pattern found, still enter at 4H close.
    """
    trades = []
    current_trade = None

    # Calculate indicators on 4H
    df_4h = calculate_crsi(df_4h)

    # Initialize pattern scanner for LTF
    scanner = PatternScanner() if use_ltf_entry else None

    # Determine how many LTF bars per 4H bar
    bars_per_4h = 4 if ltf_timeframe == '1h' else 16

    for i in range(200, len(df_4h)):
        row = df_4h.iloc[i]
        ts = row.name
        crsi = row['crsi']
        ema = row['ema_200']
        price = row['close']

        if pd.isna(crsi) or pd.isna(ema):
            continue

        trend_up = price > ema
        trend_down = price < ema

        # Check for exit first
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

        # Check for entry
        if current_trade is None:
            entry_signal_long = trend_up and crsi < long_entry
            entry_signal_short = trend_down and crsi > short_entry

            if entry_signal_long or entry_signal_short:
                direction = 'long' if entry_signal_long else 'short'
                entry_price = price  # Default: 4H close
                entry_type = '4h'
                pattern_used = ''

                # Try to find better entry using LTF patterns
                if use_ltf_entry and scanner is not None:
                    # Get LTF bars for this 4H period
                    ts_start = ts - pd.Timedelta(hours=4)
                    ts_end = ts

                    # Find LTF bars within this 4H bar
                    mask = (df_ltf.index >= ts_start) & (df_ltf.index <= ts_end)
                    ltf_bars = df_ltf[mask]

                    if len(ltf_bars) >= 2:
                        # Look for reversal patterns
                        if direction == 'long':
                            patterns = ['bullish_engulfing', 'bullish_pin_bar']
                        else:
                            patterns = ['bearish_engulfing', 'bearish_pin_bar']

                        # Scan for patterns
                        scanned = scanner.scan(ltf_bars)

                        # Find the best (earliest) pattern for better entry
                        best_pattern_idx = None
                        best_pattern_name = ''

                        for pattern in patterns:
                            if pattern in scanned.columns:
                                pattern_signals = scanned[scanned[pattern] == True]
                                if not pattern_signals.empty:
                                    first_idx = pattern_signals.index[0]
                                    if best_pattern_idx is None or first_idx < best_pattern_idx:
                                        best_pattern_idx = first_idx
                                        best_pattern_name = pattern

                        if best_pattern_idx is not None:
                            # Found a pattern - use its entry price
                            pattern_bar = ltf_bars.loc[best_pattern_idx]
                            entry_price = pattern_bar['close']
                            entry_type = 'ltf_pattern'
                            pattern_used = best_pattern_name

                current_trade = Trade(
                    direction=direction,
                    entry_time=ts,
                    entry_price=entry_price,
                    entry_type=entry_type,
                    pattern_used=pattern_used
                )

    # Close any open trade
    if current_trade is not None:
        last_row = df_4h.iloc[-1]
        current_trade.exit_time = last_row.name
        current_trade.exit_price = last_row['close']
        current_trade.exit_reason = 'end'
        if current_trade.direction == 'long':
            current_trade.pnl_pct = (last_row['close'] - current_trade.entry_price) / current_trade.entry_price * 100
        else:
            current_trade.pnl_pct = (current_trade.entry_price - last_row['close']) / current_trade.entry_price * 100
        trades.append(current_trade)

    return trades


def calculate_metrics(trades: List[Trade]) -> Dict[str, float]:
    """Calculate performance metrics from trades."""
    if not trades:
        return {
            'total_return': 0, 'sharpe': 0, 'win_rate': 0,
            'max_dd': 0, 'trades': 0, 'avg_trade': 0,
            'ltf_entry_pct': 0, 'ltf_entry_improvement': 0
        }

    returns = [t.pnl_pct for t in trades]
    n_trades = len(trades)

    # Basic metrics
    total_return = sum(returns)
    win_rate = len([r for r in returns if r > 0]) / n_trades * 100
    avg_trade = np.mean(returns)

    # Sharpe
    if np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(n_trades)
    else:
        sharpe = 0

    # Drawdown
    equity = [100]
    for r in returns:
        equity.append(equity[-1] * (1 + r/100))
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak * 100
    max_dd = np.max(drawdown)

    # LTF entry analysis
    ltf_entries = [t for t in trades if t.entry_type == 'ltf_pattern']
    ltf_entry_pct = len(ltf_entries) / n_trades * 100 if n_trades > 0 else 0

    # Compare LTF vs 4H entry performance
    ltf_returns = [t.pnl_pct for t in ltf_entries]
    h4_entries = [t for t in trades if t.entry_type == '4h']
    h4_returns = [t.pnl_pct for t in h4_entries]

    ltf_avg = np.mean(ltf_returns) if ltf_returns else 0
    h4_avg = np.mean(h4_returns) if h4_returns else 0
    ltf_improvement = ltf_avg - h4_avg

    return {
        'total_return': total_return,
        'sharpe': sharpe,
        'win_rate': win_rate,
        'max_dd': max_dd,
        'trades': n_trades,
        'avg_trade': avg_trade,
        'ltf_entry_pct': ltf_entry_pct,
        'ltf_entry_improvement': ltf_improvement,
        'ltf_avg': ltf_avg,
        'h4_avg': h4_avg,
        'ltf_count': len(ltf_entries),
        'h4_count': len(h4_entries)
    }


def main():
    print("=" * 100)
    print("MTF STRATEGY: BETTER ENTRY TIMING (NOT FILTERING)")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    print("\nLoading data...")
    loader = MTFDataLoader()
    loader.load_all()

    df_4h = loader.df_4h.copy()
    df_15m = loader.df_15m.copy()
    df_1h = loader.df_1h.copy()

    print(f"4H bars: {len(df_4h)}")
    print(f"15M bars: {len(df_15m)}")
    print(f"1H bars: {len(df_1h)}")

    results = []

    # ==========================================================================
    # BASELINE: 4H Only (no LTF enhancement)
    # ==========================================================================
    print("\n" + "=" * 100)
    print("BASELINE: 4H Only")
    print("=" * 100)

    trades_baseline = run_better_entry_strategy(
        df_4h, df_15m, '15m',
        long_entry=35, long_exit=65, short_entry=85, short_exit=50,
        use_ltf_entry=False
    )
    metrics_baseline = calculate_metrics(trades_baseline)
    results.append({'name': 'Baseline_4H_Only', **metrics_baseline})
    print(f"  Baseline: {metrics_baseline['trades']} trades, {metrics_baseline['total_return']:.1f}% return, Sharpe={metrics_baseline['sharpe']:.2f}")

    # ==========================================================================
    # WITH LTF BETTER ENTRY: 15min
    # ==========================================================================
    print("\n" + "=" * 100)
    print("WITH LTF BETTER ENTRY: 15min")
    print("=" * 100)

    trades_15m = run_better_entry_strategy(
        df_4h, df_15m, '15m',
        long_entry=35, long_exit=65, short_entry=85, short_exit=50,
        use_ltf_entry=True
    )
    metrics_15m = calculate_metrics(trades_15m)
    results.append({'name': '15m_BetterEntry', **metrics_15m})
    print(f"  15m Better Entry: {metrics_15m['trades']} trades, {metrics_15m['total_return']:.1f}% return, Sharpe={metrics_15m['sharpe']:.2f}")
    print(f"    LTF entries: {metrics_15m['ltf_count']} ({metrics_15m['ltf_entry_pct']:.1f}%)")
    print(f"    4H entries: {metrics_15m['h4_count']}")
    print(f"    LTF avg return: {metrics_15m['ltf_avg']:.3f}%, 4H avg return: {metrics_15m['h4_avg']:.3f}%")
    print(f"    LTF improvement: {metrics_15m['ltf_entry_improvement']:+.3f}%")

    # ==========================================================================
    # WITH LTF BETTER ENTRY: 1H
    # ==========================================================================
    print("\n" + "=" * 100)
    print("WITH LTF BETTER ENTRY: 1H")
    print("=" * 100)

    trades_1h = run_better_entry_strategy(
        df_4h, df_1h, '1h',
        long_entry=35, long_exit=65, short_entry=85, short_exit=50,
        use_ltf_entry=True
    )
    metrics_1h = calculate_metrics(trades_1h)
    results.append({'name': '1h_BetterEntry', **metrics_1h})
    print(f"  1H Better Entry: {metrics_1h['trades']} trades, {metrics_1h['total_return']:.1f}% return, Sharpe={metrics_1h['sharpe']:.2f}")
    print(f"    LTF entries: {metrics_1h['ltf_count']} ({metrics_1h['ltf_entry_pct']:.1f}%)")
    print(f"    4H entries: {metrics_1h['h4_count']}")
    print(f"    LTF avg return: {metrics_1h['ltf_avg']:.3f}%, 4H avg return: {metrics_1h['h4_avg']:.3f}%")
    print(f"    LTF improvement: {metrics_1h['ltf_entry_improvement']:+.3f}%")

    # ==========================================================================
    # ANALYSIS: COMPARE LTF ENTRY VS 4H ENTRY WITHIN SAME STRATEGY
    # ==========================================================================
    print("\n" + "=" * 100)
    print("ANALYSIS: LTF ENTRY vs 4H ENTRY PERFORMANCE")
    print("=" * 100)

    for name, trades, metrics in [
        ('15m', trades_15m, metrics_15m),
        ('1h', trades_1h, metrics_1h)
    ]:
        ltf_trades = [t for t in trades if t.entry_type == 'ltf_pattern']
        h4_trades = [t for t in trades if t.entry_type == '4h']

        ltf_wr = len([t for t in ltf_trades if t.pnl_pct > 0]) / len(ltf_trades) * 100 if ltf_trades else 0
        h4_wr = len([t for t in h4_trades if t.pnl_pct > 0]) / len(h4_trades) * 100 if h4_trades else 0

        ltf_total = sum(t.pnl_pct for t in ltf_trades) if ltf_trades else 0
        h4_total = sum(t.pnl_pct for t in h4_trades) if h4_trades else 0

        print(f"\n  {name} Analysis:")
        print(f"    {'Metric':<25} {'LTF Entry':>15} {'4H Entry':>15}")
        print(f"    {'-'*55}")
        print(f"    {'Count':<25} {len(ltf_trades):>15} {len(h4_trades):>15}")
        print(f"    {'Win Rate':<25} {ltf_wr:>14.1f}% {h4_wr:>14.1f}%")
        print(f"    {'Avg Return':<25} {metrics['ltf_avg']:>+14.3f}% {metrics['h4_avg']:>+14.3f}%")
        print(f"    {'Total Return':<25} {ltf_total:>+14.1f}% {h4_total:>+14.1f}%")

        # Breakdown by pattern
        patterns_used = {}
        for t in ltf_trades:
            p = t.pattern_used
            if p not in patterns_used:
                patterns_used[p] = []
            patterns_used[p].append(t.pnl_pct)

        if patterns_used:
            print(f"\n    LTF Entry by Pattern:")
            for p, rets in sorted(patterns_used.items()):
                p_wr = len([r for r in rets if r > 0]) / len(rets) * 100
                print(f"      {p:<25}: {len(rets):>4} trades, WR={p_wr:>5.1f}%, Avg={np.mean(rets):>+.3f}%")

    # ==========================================================================
    # RESULTS SUMMARY
    # ==========================================================================
    print("\n" + "=" * 100)
    print("RESULTS SUMMARY")
    print("=" * 100)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('sharpe', ascending=False)

    print(f"\n{'Configuration':<25} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8} {'LTF%':>8}")
    print("-" * 85)

    for _, row in results_df.iterrows():
        print(f"{row['name']:<25} {row['trades']:>8} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}% {row['ltf_entry_pct']:>7.1f}%")

    # Key comparison
    print("\n" + "=" * 100)
    print("KEY FINDING")
    print("=" * 100)

    baseline_sharpe = metrics_baseline['sharpe']
    best_ltf_sharpe = max(metrics_15m['sharpe'], metrics_1h['sharpe'])
    best_ltf_name = '15m' if metrics_15m['sharpe'] > metrics_1h['sharpe'] else '1h'

    if best_ltf_sharpe > baseline_sharpe:
        print(f"\n>>> LTF BETTER ENTRY IMPROVES Sharpe: {baseline_sharpe:.2f} -> {best_ltf_sharpe:.2f} (+{best_ltf_sharpe-baseline_sharpe:.2f})")
        print(f"    Best LTF timeframe: {best_ltf_name}")
    else:
        print(f"\n>>> Baseline still better: Sharpe {baseline_sharpe:.2f} vs {best_ltf_sharpe:.2f}")
        print(f"    LTF entry timing does NOT improve overall performance")

    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETE")
    print("=" * 100)


if __name__ == '__main__':
    main()
