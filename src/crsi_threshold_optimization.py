"""
CRSI Threshold Optimization with Walk-Forward Validation
================================================================================
Fine-tune CRSI entry/exit thresholds while preventing overfitting:

1. Grid search over parameter combinations
2. Walk-forward validation (train on past, test on future)
3. Parameter stability analysis
4. Out-of-sample performance verification

Parameters to tune:
- Long Entry: CRSI < X (test 15, 20, 25, 30, 35, 40)
- Long Exit: CRSI > Y (test 50, 55, 60, 65, 70)
- Short Entry: CRSI > Z (test 65, 70, 75, 80, 85, 90)
- Short Exit: CRSI < W (test 30, 35, 40, 45, 50)

Fixed: Max Hold = 3 bars
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade


MAX_HOLD = 3  # Fixed based on previous analysis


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

    # Close any open trade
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

    # Sharpe (simplified)
    if np.std(returns) > 0:
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(len(trades))
    else:
        sharpe = 0

    # Max drawdown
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


def walk_forward_optimization(df: pd.DataFrame, param_grid: dict, n_folds: int = 5) -> Tuple[pd.DataFrame, dict]:
    """
    Walk-forward optimization to prevent overfitting.

    For each fold:
    1. Train on data up to fold boundary
    2. Find best parameters on training data
    3. Test those parameters on holdout (future) data
    4. Track which parameters are consistently best
    """
    fold_size = len(df) // (n_folds + 1)

    fold_results = []
    best_params_per_fold = []

    print(f"\nRunning {n_folds}-fold walk-forward optimization...")
    print(f"Fold size: ~{fold_size} bars ({fold_size * 4 / 24:.0f} days)")

    for fold in range(n_folds):
        train_end = (fold + 2) * fold_size  # At least 2 folds for training
        test_start = train_end
        test_end = min(test_start + fold_size, len(df))

        if test_end <= test_start:
            continue

        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[test_start:test_end].copy()

        print(f"\nFold {fold + 1}: Train up to {train_df.index[-1].date()}, Test {test_df.index[0].date()} to {test_df.index[-1].date()}")

        # Grid search on training data
        best_sharpe = -999
        best_params = None

        for long_entry in param_grid['long_entry']:
            for long_exit in param_grid['long_exit']:
                for short_entry in param_grid['short_entry']:
                    for short_exit in param_grid['short_exit']:
                        # Skip invalid combinations
                        if long_entry >= long_exit or short_exit >= short_entry:
                            continue

                        trades = run_strategy(train_df, long_entry, long_exit, short_entry, short_exit)
                        metrics = calculate_metrics(trades)

                        if metrics['sharpe'] > best_sharpe and metrics['n_trades'] >= 50:
                            best_sharpe = metrics['sharpe']
                            best_params = {
                                'long_entry': long_entry,
                                'long_exit': long_exit,
                                'short_entry': short_entry,
                                'short_exit': short_exit
                            }

        if best_params is None:
            continue

        best_params_per_fold.append(best_params)

        # Test best params on holdout data
        test_trades = run_strategy(test_df, **best_params)
        test_metrics = calculate_metrics(test_trades)

        fold_results.append({
            'fold': fold + 1,
            'train_end': train_df.index[-1],
            'test_start': test_df.index[0],
            'test_end': test_df.index[-1],
            **best_params,
            'train_sharpe': best_sharpe,
            'test_trades': test_metrics['n_trades'],
            'test_return': test_metrics['total_return'],
            'test_sharpe': test_metrics['sharpe'],
            'test_win_rate': test_metrics['win_rate'],
            'test_max_dd': test_metrics['max_dd']
        })

        print(f"  Best params: L_entry<{best_params['long_entry']}, L_exit>{best_params['long_exit']}, "
              f"S_entry>{best_params['short_entry']}, S_exit<{best_params['short_exit']}")
        print(f"  Train Sharpe: {best_sharpe:.2f}, Test: Return={test_metrics['total_return']:+.1f}%, "
              f"Sharpe={test_metrics['sharpe']:.2f}, WR={test_metrics['win_rate']:.1f}%")

    return pd.DataFrame(fold_results), best_params_per_fold


def find_robust_parameters(best_params_per_fold: list) -> dict:
    """Find parameters that appear most frequently across folds (robust to overfitting)."""
    if not best_params_per_fold:
        return None

    # Count frequency of each parameter value
    from collections import Counter

    long_entry_counts = Counter([p['long_entry'] for p in best_params_per_fold])
    long_exit_counts = Counter([p['long_exit'] for p in best_params_per_fold])
    short_entry_counts = Counter([p['short_entry'] for p in best_params_per_fold])
    short_exit_counts = Counter([p['short_exit'] for p in best_params_per_fold])

    # Most common (or median if no clear winner)
    robust_params = {
        'long_entry': long_entry_counts.most_common(1)[0][0],
        'long_exit': long_exit_counts.most_common(1)[0][0],
        'short_entry': short_entry_counts.most_common(1)[0][0],
        'short_exit': short_exit_counts.most_common(1)[0][0]
    }

    return robust_params, {
        'long_entry': dict(long_entry_counts),
        'long_exit': dict(long_exit_counts),
        'short_entry': dict(short_entry_counts),
        'short_exit': dict(short_exit_counts)
    }


def parameter_stability_test(df: pd.DataFrame, center_params: dict,
                              variation: int = 5) -> pd.DataFrame:
    """Test if nearby parameters give similar results (stable = good, cliff = bad)."""
    results = []

    for le_delta in [-variation, 0, variation]:
        for lx_delta in [-variation, 0, variation]:
            for se_delta in [-variation, 0, variation]:
                for sx_delta in [-variation, 0, variation]:
                    params = {
                        'long_entry': center_params['long_entry'] + le_delta,
                        'long_exit': center_params['long_exit'] + lx_delta,
                        'short_entry': center_params['short_entry'] + se_delta,
                        'short_exit': center_params['short_exit'] + sx_delta
                    }

                    # Skip invalid
                    if params['long_entry'] >= params['long_exit']:
                        continue
                    if params['short_exit'] >= params['short_entry']:
                        continue
                    if params['long_entry'] < 5 or params['long_exit'] > 95:
                        continue
                    if params['short_entry'] > 95 or params['short_exit'] < 5:
                        continue

                    trades = run_strategy(df, **params)
                    metrics = calculate_metrics(trades)

                    is_center = (le_delta == 0 and lx_delta == 0 and
                                se_delta == 0 and sx_delta == 0)

                    results.append({
                        **params,
                        'is_center': is_center,
                        'n_trades': metrics['n_trades'],
                        'total_return': metrics['total_return'],
                        'sharpe': metrics['sharpe'],
                        'win_rate': metrics['win_rate'],
                        'max_dd': metrics['max_dd']
                    })

    return pd.DataFrame(results)


def main():
    print("=" * 100)
    print("CRSI THRESHOLD OPTIMIZATION (Walk-Forward)")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Fixed: Max Hold = {MAX_HOLD} bars ({MAX_HOLD * 4} hours)")

    # Load data
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"\nData: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    # Parameter grid
    param_grid = {
        'long_entry': [15, 20, 25, 30, 35, 40, 45],
        'long_exit': [45, 50, 55, 60, 65, 70],
        'short_entry': [60, 65, 70, 75, 80, 85, 90],
        'short_exit': [30, 35, 40, 45, 50, 55]
    }

    total_combos = (len(param_grid['long_entry']) * len(param_grid['long_exit']) *
                    len(param_grid['short_entry']) * len(param_grid['short_exit']))
    print(f"Parameter combinations to test: {total_combos}")

    # =========================================================================
    # STEP 1: FULL IN-SAMPLE GRID SEARCH (for reference)
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 1: IN-SAMPLE GRID SEARCH (Full Data)")
    print("=" * 100)

    print("\nTesting all parameter combinations on full data...")

    in_sample_results = []
    for long_entry in param_grid['long_entry']:
        for long_exit in param_grid['long_exit']:
            for short_entry in param_grid['short_entry']:
                for short_exit in param_grid['short_exit']:
                    if long_entry >= long_exit or short_exit >= short_entry:
                        continue

                    trades = run_strategy(df, long_entry, long_exit, short_entry, short_exit)
                    metrics = calculate_metrics(trades)

                    in_sample_results.append({
                        'long_entry': long_entry,
                        'long_exit': long_exit,
                        'short_entry': short_entry,
                        'short_exit': short_exit,
                        **metrics
                    })

    in_sample_df = pd.DataFrame(in_sample_results)

    # Top 10 in-sample
    print("\nTop 10 In-Sample (WARNING: May be overfit!):")
    top_in_sample = in_sample_df.nlargest(10, 'sharpe')
    print(f"\n{'L_Entry':>8} {'L_Exit':>8} {'S_Entry':>8} {'S_Exit':>8} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WR%':>8} {'MaxDD%':>8}")
    print("-" * 90)
    for _, row in top_in_sample.iterrows():
        print(f"{row['long_entry']:>8.0f} {row['long_exit']:>8.0f} {row['short_entry']:>8.0f} {row['short_exit']:>8.0f} "
              f"{row['n_trades']:>8.0f} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}%")

    # =========================================================================
    # STEP 2: WALK-FORWARD OPTIMIZATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 2: WALK-FORWARD OPTIMIZATION (Prevents Overfitting)")
    print("=" * 100)

    wf_results, best_params_per_fold = walk_forward_optimization(df, param_grid, n_folds=5)

    # Show fold results
    print("\n--- Walk-Forward Results ---")
    print(f"\n{'Fold':>5} {'L_Ent':>6} {'L_Exit':>7} {'S_Ent':>6} {'S_Exit':>7} {'Test Ret%':>10} {'Test Sharpe':>12} {'Test WR%':>9}")
    print("-" * 80)
    for _, row in wf_results.iterrows():
        print(f"{row['fold']:>5} {row['long_entry']:>6.0f} {row['long_exit']:>7.0f} "
              f"{row['short_entry']:>6.0f} {row['short_exit']:>7.0f} "
              f"{row['test_return']:>+9.1f}% {row['test_sharpe']:>12.2f} {row['test_win_rate']:>8.1f}%")

    # Summary
    print(f"\nWalk-Forward Summary:")
    print(f"  Avg Out-of-Sample Return: {wf_results['test_return'].mean():+.1f}%")
    print(f"  Avg Out-of-Sample Sharpe: {wf_results['test_sharpe'].mean():.2f}")
    print(f"  Profitable Folds: {(wf_results['test_return'] > 0).sum()}/{len(wf_results)}")

    # =========================================================================
    # STEP 3: FIND ROBUST PARAMETERS
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 3: ROBUST PARAMETER SELECTION")
    print("=" * 100)

    robust_params, param_counts = find_robust_parameters(best_params_per_fold)

    print("\nParameter frequency across folds (most common = most robust):")
    print(f"\n  Long Entry < X:")
    for val, count in sorted(param_counts['long_entry'].items()):
        bar = "*" * count
        print(f"    {val:>3}: {bar} ({count} folds)")

    print(f"\n  Long Exit > Y:")
    for val, count in sorted(param_counts['long_exit'].items()):
        bar = "*" * count
        print(f"    {val:>3}: {bar} ({count} folds)")

    print(f"\n  Short Entry > Z:")
    for val, count in sorted(param_counts['short_entry'].items()):
        bar = "*" * count
        print(f"    {val:>3}: {bar} ({count} folds)")

    print(f"\n  Short Exit < W:")
    for val, count in sorted(param_counts['short_exit'].items()):
        bar = "*" * count
        print(f"    {val:>3}: {bar} ({count} folds)")

    print(f"\n>>> ROBUST PARAMETERS (most frequent across folds):")
    print(f"    Long Entry:  CRSI < {robust_params['long_entry']}")
    print(f"    Long Exit:   CRSI > {robust_params['long_exit']}")
    print(f"    Short Entry: CRSI > {robust_params['short_entry']}")
    print(f"    Short Exit:  CRSI < {robust_params['short_exit']}")

    # =========================================================================
    # STEP 4: PARAMETER STABILITY TEST
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 4: PARAMETER STABILITY TEST")
    print("=" * 100)
    print("Testing if nearby parameters give similar results (stable = good)")

    stability_df = parameter_stability_test(df, robust_params, variation=5)

    # Sort by sharpe to see range
    stability_df = stability_df.sort_values('sharpe', ascending=False)

    center_row = stability_df[stability_df['is_center']].iloc[0]

    print(f"\nCenter parameters (robust): Sharpe = {center_row['sharpe']:.2f}, Return = {center_row['total_return']:+.1f}%")
    print(f"Nearby parameter range:")
    print(f"  Sharpe range: {stability_df['sharpe'].min():.2f} to {stability_df['sharpe'].max():.2f}")
    print(f"  Return range: {stability_df['total_return'].min():+.1f}% to {stability_df['total_return'].max():+.1f}%")
    print(f"  Sharpe Std Dev: {stability_df['sharpe'].std():.3f}")

    if stability_df['sharpe'].std() < 0.2:
        print("\n>>> STABLE: Parameters are robust (small changes don't drastically affect results)")
    else:
        print("\n>>> WARNING: Parameters may not be stable")

    # =========================================================================
    # STEP 5: FINAL VALIDATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 5: FINAL PERFORMANCE WITH ROBUST PARAMETERS")
    print("=" * 100)

    # Run with robust params on full data
    final_trades = run_strategy(df, **robust_params)
    final_metrics = calculate_metrics(final_trades)

    # Compare to baseline (original params)
    baseline_trades = run_strategy(df, long_entry=35, long_exit=60, short_entry=85, short_exit=30)
    baseline_metrics = calculate_metrics(baseline_trades)

    print(f"\n{'Metric':<20} {'Baseline':>15} {'Optimized':>15} {'Change':>15}")
    print("-" * 70)
    opt_le = f"< {robust_params['long_entry']}"
    opt_lx = f"> {robust_params['long_exit']}"
    opt_se = f"> {robust_params['short_entry']}"
    opt_sx = f"< {robust_params['short_exit']}"
    print(f"{'Long Entry':<20} {'< 35':>15} {opt_le:>15}")
    print(f"{'Long Exit':<20} {'> 60':>15} {opt_lx:>15}")
    print(f"{'Short Entry':<20} {'> 85':>15} {opt_se:>15}")
    print(f"{'Short Exit':<20} {'< 30':>15} {opt_sx:>15}")
    print("-" * 70)
    print(f"{'Trades':<20} {baseline_metrics['n_trades']:>15} {final_metrics['n_trades']:>15} "
          f"{final_metrics['n_trades'] - baseline_metrics['n_trades']:>+15}")
    print(f"{'Total Return':<20} {baseline_metrics['total_return']:>+14.1f}% {final_metrics['total_return']:>+14.1f}% "
          f"{final_metrics['total_return'] - baseline_metrics['total_return']:>+14.1f}%")
    print(f"{'Sharpe Ratio':<20} {baseline_metrics['sharpe']:>15.2f} {final_metrics['sharpe']:>15.2f} "
          f"{final_metrics['sharpe'] - baseline_metrics['sharpe']:>+15.2f}")
    print(f"{'Win Rate':<20} {baseline_metrics['win_rate']:>14.1f}% {final_metrics['win_rate']:>14.1f}% "
          f"{final_metrics['win_rate'] - baseline_metrics['win_rate']:>+14.1f}%")
    print(f"{'Max Drawdown':<20} {baseline_metrics['max_dd']:>14.1f}% {final_metrics['max_dd']:>14.1f}% "
          f"{final_metrics['max_dd'] - baseline_metrics['max_dd']:>+14.1f}%")
    print(f"{'Profit Factor':<20} {baseline_metrics['profit_factor']:>15.2f} {final_metrics['profit_factor']:>15.2f} "
          f"{final_metrics['profit_factor'] - baseline_metrics['profit_factor']:>+15.2f}")

    # =========================================================================
    # FINAL RECOMMENDATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("FINAL OPTIMIZED STRATEGY")
    print("=" * 100)

    print(f"""
    ENTRY CONDITIONS:
      LONG:  Price > EMA(200) AND CRSI < {robust_params['long_entry']}
      SHORT: Price < EMA(200) AND CRSI > {robust_params['short_entry']}

    EXIT CONDITIONS:
      LONG:  CRSI > {robust_params['long_exit']} OR {MAX_HOLD} bars held ({MAX_HOLD * 4} hours)
      SHORT: CRSI < {robust_params['short_exit']} OR {MAX_HOLD} bars held ({MAX_HOLD * 4} hours)

    PERFORMANCE (Full Period):
      Total Return: {final_metrics['total_return']:+.1f}%
      Sharpe Ratio: {final_metrics['sharpe']:.2f}
      Win Rate: {final_metrics['win_rate']:.1f}%
      Max Drawdown: {final_metrics['max_dd']:.1f}%
      Total Trades: {final_metrics['n_trades']}

    VALIDATION:
      Walk-Forward Avg Return: {wf_results['test_return'].mean():+.1f}%
      Walk-Forward Profitable Folds: {(wf_results['test_return'] > 0).sum()}/{len(wf_results)}
      Parameter Stability: {'STABLE' if stability_df['sharpe'].std() < 0.2 else 'CAUTION'}
    """)

    print("=" * 100)
    print("END OF OPTIMIZATION")
    print("=" * 100)


if __name__ == '__main__':
    main()
