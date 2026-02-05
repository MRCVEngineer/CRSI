"""
CRSI Threshold Optimization - Fast Version
================================================================================
Optimize CRSI thresholds using walk-forward validation.
Reduced parameter grid for faster execution.
================================================================================
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Tuple
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade

MAX_HOLD = 3


def run_strategy(df: pd.DataFrame, long_entry: float, long_exit: float,
                 short_entry: float, short_exit: float) -> List[Trade]:
    """Run strategy with specified parameters."""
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
                time_exit = current_trade.bars_held >= MAX_HOLD
                if exit_signal or time_exit:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = 'signal' if exit_signal else 'time'
                    current_trade.pnl_pct = (price - current_trade.entry_price) / current_trade.entry_price * 100
                    trades.append(current_trade)
                    current_trade = None
            else:
                exit_signal = crsi < short_exit
                time_exit = current_trade.bars_held >= MAX_HOLD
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


def calculate_metrics(trades: List[Trade]) -> dict:
    """Calculate performance metrics."""
    if not trades or len(trades) < 10:
        return {'n_trades': len(trades) if trades else 0, 'total_return': 0,
                'sharpe': 0, 'win_rate': 0, 'max_dd': 100, 'profit_factor': 0}

    returns = [t.pnl_pct for t in trades]
    winners = [r for r in returns if r > 0]
    losers = [r for r in returns if r <= 0]

    n_trades = len(trades)
    total_return = sum(returns)
    win_rate = len(winners) / n_trades * 100

    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 0.0001
    profit_factor = gross_profit / gross_loss

    if np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(len(trades))
    else:
        sharpe = 0

    equity = [100]
    for r in returns:
        equity.append(equity[-1] * (1 + r/100))
    equity = np.array(equity)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak * 100
    max_dd = np.max(drawdown)

    return {
        'n_trades': n_trades,
        'total_return': total_return,
        'sharpe': sharpe,
        'win_rate': win_rate,
        'max_dd': max_dd,
        'profit_factor': profit_factor,
        'avg_trade': np.mean(returns)
    }


def main():
    print("=" * 100)
    print("CRSI THRESHOLD OPTIMIZATION (Walk-Forward)")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    # Reduced parameter grid for speed
    long_entries = [20, 25, 30, 35, 40]
    long_exits = [50, 55, 60, 65]
    short_entries = [65, 70, 75, 80, 85]
    short_exits = [35, 40, 45, 50]

    # =========================================================================
    # STEP 1: IN-SAMPLE GRID SEARCH
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 1: IN-SAMPLE GRID SEARCH")
    print("=" * 100)

    results = []
    total = len(long_entries) * len(long_exits) * len(short_entries) * len(short_exits)
    print(f"Testing {total} parameter combinations...")

    count = 0
    for le in long_entries:
        for lx in long_exits:
            for se in short_entries:
                for sx in short_exits:
                    if le >= lx or sx >= se:
                        continue
                    count += 1

                    trades = run_strategy(df, le, lx, se, sx)
                    metrics = calculate_metrics(trades)

                    results.append({
                        'long_entry': le, 'long_exit': lx,
                        'short_entry': se, 'short_exit': sx,
                        **metrics
                    })

    results_df = pd.DataFrame(results)
    print(f"Valid combinations: {len(results_df)}")

    # Top 10 by Sharpe
    print("\n--- TOP 10 BY SHARPE (In-Sample) ---")
    top10 = results_df.nlargest(10, 'sharpe')
    print(f"\n{'L_Ent':>6} {'L_Exit':>7} {'S_Ent':>6} {'S_Exit':>7} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WR%':>8} {'MaxDD%':>8}")
    print("-" * 85)
    for _, row in top10.iterrows():
        print(f"{row['long_entry']:>6.0f} {row['long_exit']:>7.0f} {row['short_entry']:>6.0f} {row['short_exit']:>7.0f} "
              f"{row['n_trades']:>8.0f} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}%")

    # =========================================================================
    # STEP 2: WALK-FORWARD VALIDATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 2: WALK-FORWARD VALIDATION (5 Folds)")
    print("=" * 100)

    n_folds = 5
    fold_size = len(df) // (n_folds + 1)

    wf_results = []
    best_params_list = []

    for fold in range(n_folds):
        train_end = (fold + 2) * fold_size
        test_start = train_end
        test_end = min(test_start + fold_size, len(df))

        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[test_start:test_end].copy()

        # Find best params on training data
        best_sharpe = -999
        best_params = None

        for le in long_entries:
            for lx in long_exits:
                for se in short_entries:
                    for sx in short_exits:
                        if le >= lx or sx >= se:
                            continue

                        trades = run_strategy(train_df, le, lx, se, sx)
                        metrics = calculate_metrics(trades)

                        if metrics['sharpe'] > best_sharpe and metrics['n_trades'] >= 30:
                            best_sharpe = metrics['sharpe']
                            best_params = {'long_entry': le, 'long_exit': lx,
                                          'short_entry': se, 'short_exit': sx}

        if best_params is None:
            continue

        best_params_list.append(best_params)

        # Test on holdout
        test_trades = run_strategy(test_df, **best_params)
        test_metrics = calculate_metrics(test_trades)

        wf_results.append({
            'fold': fold + 1,
            **best_params,
            'train_sharpe': best_sharpe,
            'test_return': test_metrics['total_return'],
            'test_sharpe': test_metrics['sharpe'],
            'test_wr': test_metrics['win_rate']
        })

        print(f"Fold {fold+1}: Best params L<{best_params['long_entry']}, L>{best_params['long_exit']}, "
              f"S>{best_params['short_entry']}, S<{best_params['short_exit']} | "
              f"Test: {test_metrics['total_return']:+.1f}%, Sharpe={test_metrics['sharpe']:.2f}")

    wf_df = pd.DataFrame(wf_results)

    print(f"\n--- WALK-FORWARD SUMMARY ---")
    print(f"Avg Out-of-Sample Return: {wf_df['test_return'].mean():+.1f}%")
    print(f"Avg Out-of-Sample Sharpe: {wf_df['test_sharpe'].mean():.2f}")
    print(f"Profitable Folds: {(wf_df['test_return'] > 0).sum()}/{len(wf_df)}")

    # =========================================================================
    # STEP 3: FIND ROBUST PARAMETERS
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 3: ROBUST PARAMETER SELECTION")
    print("=" * 100)

    le_counts = Counter([p['long_entry'] for p in best_params_list])
    lx_counts = Counter([p['long_exit'] for p in best_params_list])
    se_counts = Counter([p['short_entry'] for p in best_params_list])
    sx_counts = Counter([p['short_exit'] for p in best_params_list])

    print("\nParameter frequency across folds:")
    print(f"\n  Long Entry (CRSI <):")
    for val, cnt in sorted(le_counts.items()):
        print(f"    {val}: {'*' * cnt} ({cnt} folds)")

    print(f"\n  Long Exit (CRSI >):")
    for val, cnt in sorted(lx_counts.items()):
        print(f"    {val}: {'*' * cnt} ({cnt} folds)")

    print(f"\n  Short Entry (CRSI >):")
    for val, cnt in sorted(se_counts.items()):
        print(f"    {val}: {'*' * cnt} ({cnt} folds)")

    print(f"\n  Short Exit (CRSI <):")
    for val, cnt in sorted(sx_counts.items()):
        print(f"    {val}: {'*' * cnt} ({cnt} folds)")

    # Most common parameters
    robust_params = {
        'long_entry': le_counts.most_common(1)[0][0],
        'long_exit': lx_counts.most_common(1)[0][0],
        'short_entry': se_counts.most_common(1)[0][0],
        'short_exit': sx_counts.most_common(1)[0][0]
    }

    print(f"\n>>> ROBUST PARAMETERS (most frequent):")
    print(f"    Long Entry:  CRSI < {robust_params['long_entry']}")
    print(f"    Long Exit:   CRSI > {robust_params['long_exit']}")
    print(f"    Short Entry: CRSI > {robust_params['short_entry']}")
    print(f"    Short Exit:  CRSI < {robust_params['short_exit']}")

    # =========================================================================
    # STEP 4: PARAMETER STABILITY
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 4: PARAMETER STABILITY CHECK")
    print("=" * 100)

    stability_results = []
    for le_d in [-5, 0, 5]:
        for lx_d in [-5, 0, 5]:
            le = robust_params['long_entry'] + le_d
            lx = robust_params['long_exit'] + lx_d

            if le < 10 or lx > 80 or le >= lx:
                continue

            trades = run_strategy(df, le, lx, robust_params['short_entry'], robust_params['short_exit'])
            m = calculate_metrics(trades)
            is_center = (le_d == 0 and lx_d == 0)
            stability_results.append({'le': le, 'lx': lx, 'sharpe': m['sharpe'],
                                      'return': m['total_return'], 'is_center': is_center})

    stab_df = pd.DataFrame(stability_results)
    center = stab_df[stab_df['is_center']].iloc[0]

    print(f"\nLong parameter sensitivity (varying +/- 5):")
    print(f"  Center (L<{robust_params['long_entry']}, L>{robust_params['long_exit']}): "
          f"Sharpe={center['sharpe']:.2f}, Return={center['return']:+.1f}%")
    print(f"  Sharpe range: {stab_df['sharpe'].min():.2f} to {stab_df['sharpe'].max():.2f}")
    print(f"  Sharpe Std Dev: {stab_df['sharpe'].std():.3f}")

    stable = stab_df['sharpe'].std() < 0.15
    print(f"\n>>> {'STABLE' if stable else 'CAUTION'}: Parameters are {'robust' if stable else 'sensitive'}")

    # =========================================================================
    # STEP 5: FINAL COMPARISON
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 5: FINAL COMPARISON")
    print("=" * 100)

    # Baseline
    baseline_trades = run_strategy(df, 35, 60, 85, 30)
    baseline = calculate_metrics(baseline_trades)

    # Optimized
    opt_trades = run_strategy(df, **robust_params)
    opt = calculate_metrics(opt_trades)

    print(f"\n{'Metric':<20} {'Baseline':>15} {'Optimized':>15} {'Change':>15}")
    print("-" * 70)
    print(f"{'Long Entry':<20} {'< 35':>15} {'< ' + str(robust_params['long_entry']):>15}")
    print(f"{'Long Exit':<20} {'> 60':>15} {'> ' + str(robust_params['long_exit']):>15}")
    print(f"{'Short Entry':<20} {'> 85':>15} {'> ' + str(robust_params['short_entry']):>15}")
    print(f"{'Short Exit':<20} {'< 30':>15} {'< ' + str(robust_params['short_exit']):>15}")
    print("-" * 70)
    print(f"{'Trades':<20} {baseline['n_trades']:>15} {opt['n_trades']:>15} {opt['n_trades']-baseline['n_trades']:>+15}")
    print(f"{'Total Return':<20} {baseline['total_return']:>+14.1f}% {opt['total_return']:>+14.1f}% {opt['total_return']-baseline['total_return']:>+14.1f}%")
    print(f"{'Sharpe':<20} {baseline['sharpe']:>15.2f} {opt['sharpe']:>15.2f} {opt['sharpe']-baseline['sharpe']:>+15.2f}")
    print(f"{'Win Rate':<20} {baseline['win_rate']:>14.1f}% {opt['win_rate']:>14.1f}% {opt['win_rate']-baseline['win_rate']:>+14.1f}%")
    print(f"{'Max Drawdown':<20} {baseline['max_dd']:>14.1f}% {opt['max_dd']:>14.1f}% {opt['max_dd']-baseline['max_dd']:>+14.1f}%")
    print(f"{'Profit Factor':<20} {baseline['profit_factor']:>15.2f} {opt['profit_factor']:>15.2f} {opt['profit_factor']-baseline['profit_factor']:>+15.2f}")

    # =========================================================================
    # FINAL STRATEGY
    # =========================================================================
    print("\n" + "=" * 100)
    print("FINAL OPTIMIZED STRATEGY")
    print("=" * 100)

    print(f"""
    ENTRY CONDITIONS:
      LONG:  Price > EMA(200) AND CRSI < {robust_params['long_entry']}
      SHORT: Price < EMA(200) AND CRSI > {robust_params['short_entry']}

    EXIT CONDITIONS:
      LONG:  CRSI > {robust_params['long_exit']} OR {MAX_HOLD} bars held
      SHORT: CRSI < {robust_params['short_exit']} OR {MAX_HOLD} bars held

    VALIDATION:
      Walk-Forward Avg Return: {wf_df['test_return'].mean():+.1f}%
      Walk-Forward Sharpe: {wf_df['test_sharpe'].mean():.2f}
      Profitable Folds: {(wf_df['test_return'] > 0).sum()}/{len(wf_df)}
      Parameter Stability: {'STABLE' if stable else 'CAUTION'}

    FULL PERIOD PERFORMANCE:
      Return: {opt['total_return']:+.1f}%
      Sharpe: {opt['sharpe']:.2f}
      Win Rate: {opt['win_rate']:.1f}%
      Max DD: {opt['max_dd']:.1f}%
    """)

    print("=" * 100)


if __name__ == '__main__':
    main()
