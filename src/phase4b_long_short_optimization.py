"""
Phase 4B: CRSI + EMA(200) LONG + SHORT Strategy Optimization
================================================================================
Optimize both LONG and SHORT strategies:
- LONG: CRSI < oversold AND Price > EMA(200)
- SHORT: CRSI > overbought AND Price < EMA(200)
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators, Trade

project_root = Path(__file__).parent.parent


@dataclass
class StrategyParams:
    """Strategy parameters for both long and short."""
    # Long parameters
    long_entry: float = 35.0      # CRSI < this for long entry
    long_exit: float = 60.0       # CRSI > this for long exit
    long_max_hold: int = 8

    # Short parameters
    short_entry: float = 65.0     # CRSI > this for short entry
    short_exit: float = 40.0      # CRSI < this for short exit
    short_max_hold: int = 8

    ema_period: int = 200


def run_long_short_strategy(df: pd.DataFrame, params: StrategyParams) -> List[Trade]:
    """Run strategy with both LONG and SHORT trades."""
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

        # Manage existing trade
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

            else:  # short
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

        # New entries
        if current_trade is None:
            # LONG: oversold in uptrend
            if trend_up and crsi < params.long_entry:
                current_trade = Trade(
                    direction='long',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )
            # SHORT: overbought in downtrend
            elif trend_down and crsi > params.short_entry:
                current_trade = Trade(
                    direction='short',
                    entry_time=ts,
                    entry_price=price,
                    crsi_at_entry=crsi
                )

    # Close open trade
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


def calculate_metrics(trades: List[Trade], df: pd.DataFrame, direction: str = 'all') -> dict:
    """Calculate performance metrics, optionally filtered by direction."""
    if direction != 'all':
        trades = [t for t in trades if t.direction == direction]

    if not trades:
        return {'n_trades': 0, 'total_return': 0, 'sharpe': 0, 'win_rate': 0,
                'max_dd': 0, 'profit_factor': 0, 'avg_trade': 0, 'avg_winner': 0,
                'avg_loser': 0, 'avg_bars': 0, 'expectancy': 0}

    returns = [t.pnl_pct for t in trades]
    winners = [r for r in returns if r > 0]
    losers = [r for r in returns if r <= 0]

    n_trades = len(trades)
    total_return = sum(returns)
    win_rate = len(winners) / n_trades * 100 if n_trades > 0 else 0
    avg_trade = np.mean(returns)
    avg_winner = np.mean(winners) if winners else 0
    avg_loser = np.mean(losers) if losers else 0
    avg_bars = np.mean([t.bars_held for t in trades])

    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 0.0001
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

    expectancy = (win_rate/100 * avg_winner) + ((1 - win_rate/100) * avg_loser)

    if len(returns) > 1 and np.std(returns) > 0:
        data_years = (df.index[-1] - df.index[0]).days / 365.25
        trades_per_year = n_trades / data_years if data_years > 0 else 252
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(trades_per_year)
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
        'avg_trade': avg_trade,
        'avg_winner': avg_winner,
        'avg_loser': avg_loser,
        'avg_bars': avg_bars,
        'expectancy': expectancy
    }


def grid_search_short(df: pd.DataFrame) -> pd.DataFrame:
    """Grid search for SHORT parameters only."""
    results = []

    # Short parameters to test
    short_entries = [65, 70, 75, 80, 85, 90, 95]
    short_exits = [30, 35, 40, 45, 50]
    max_holds = [5, 8, 10, 12, 15, 20]

    total = len(short_entries) * len(short_exits) * len(max_holds)
    print(f"Testing {total} SHORT parameter combinations...")

    combo = 0
    for entry in short_entries:
        for exit_thresh in short_exits:
            for max_hold in max_holds:
                combo += 1
                if combo % 50 == 0:
                    print(f"  Progress: {combo}/{total}")

                # Run SHORT only
                params = StrategyParams(
                    long_entry=0,  # Disable longs
                    long_exit=100,
                    long_max_hold=1,
                    short_entry=entry,
                    short_exit=exit_thresh,
                    short_max_hold=max_hold,
                    ema_period=200
                )

                trades = run_long_short_strategy(df, params)
                short_trades = [t for t in trades if t.direction == 'short']
                metrics = calculate_metrics(short_trades, df)

                results.append({
                    'short_entry': entry,
                    'short_exit': exit_thresh,
                    'max_hold': max_hold,
                    **metrics
                })

    return pd.DataFrame(results)


def walk_forward_validation(df: pd.DataFrame, params: StrategyParams, n_folds: int = 5) -> Tuple[pd.DataFrame, dict]:
    """Walk-forward validation for combined strategy."""
    fold_size = len(df) // (n_folds + 1)
    results = []

    for fold in range(n_folds):
        train_end = (fold + 1) * fold_size
        test_start = train_end
        test_end = min(test_start + fold_size, len(df))

        if test_end <= test_start:
            continue

        test_df = df.iloc[test_start:test_end].copy()
        trades = run_long_short_strategy(test_df, params)

        long_trades = [t for t in trades if t.direction == 'long']
        short_trades = [t for t in trades if t.direction == 'short']

        all_metrics = calculate_metrics(trades, test_df)
        long_metrics = calculate_metrics(long_trades, test_df)
        short_metrics = calculate_metrics(short_trades, test_df)

        results.append({
            'fold': fold + 1,
            'test_start': df.index[test_start],
            'test_end': df.index[test_end-1],
            'total_trades': all_metrics['n_trades'],
            'total_return': all_metrics['total_return'],
            'long_trades': long_metrics['n_trades'],
            'long_return': long_metrics['total_return'],
            'short_trades': short_metrics['n_trades'],
            'short_return': short_metrics['total_return'],
            'sharpe': all_metrics['sharpe'],
            'win_rate': all_metrics['win_rate'],
            'max_dd': all_metrics['max_dd']
        })

    results_df = pd.DataFrame(results)

    summary = {
        'avg_return': results_df['total_return'].mean(),
        'std_return': results_df['total_return'].std(),
        'avg_sharpe': results_df['sharpe'].mean(),
        'avg_win_rate': results_df['win_rate'].mean(),
        'profitable_folds': (results_df['total_return'] > 0).sum(),
        'total_folds': len(results_df),
        'consistency': (results_df['total_return'] > 0).sum() / len(results_df) * 100
    }

    return results_df, summary


def monte_carlo_bootstrap(trades: List[Trade], n_simulations: int = 10000) -> dict:
    """Monte Carlo bootstrap."""
    if len(trades) < 10:
        return {'mc_mean': 0, 'mc_std': 0, 'mc_p95': 0, 'mc_p5': 0,
                'prob_profit': 0, 'prob_sharpe_positive': 0}

    returns = np.array([t.pnl_pct for t in trades])
    n_trades = len(returns)

    sim_returns = []
    for _ in range(n_simulations):
        sample = np.random.choice(returns, size=n_trades, replace=True)
        sim_returns.append(np.sum(sample))

    sim_returns = np.array(sim_returns)

    return {
        'mc_mean': np.mean(sim_returns),
        'mc_std': np.std(sim_returns),
        'mc_p95': np.percentile(sim_returns, 95),
        'mc_p5': np.percentile(sim_returns, 5),
        'mc_median': np.median(sim_returns),
        'prob_profit': (sim_returns > 0).mean() * 100
    }


def main():
    print("=" * 100)
    print("PHASE 4B: CRSI + EMA(200) LONG + SHORT OPTIMIZATION")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load data
    print("\nLoading BTC 4H data...")
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Data: {len(df)} bars from {df.index[0]} to {df.index[-1]}")
    data_years = (df.index[-1] - df.index[0]).days / 365.25
    print(f"Period: {data_years:.1f} years")

    # =========================================================================
    # STEP 1: OPTIMIZE SHORT PARAMETERS
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 1: GRID SEARCH FOR SHORT PARAMETERS")
    print("=" * 100)

    short_results = grid_search_short(df)

    min_trades = 50
    valid_short = short_results[short_results['n_trades'] >= min_trades].copy()

    print(f"\nTotal combinations tested: {len(short_results)}")
    print(f"Valid combinations (>={min_trades} trades): {len(valid_short)}")

    # Top 10 SHORT by Sharpe
    print("\n--- TOP 10 SHORT PARAMETERS BY SHARPE ---")
    top_short = valid_short.nlargest(10, 'sharpe')
    print(f"\n{'Entry':>8} {'Exit':>8} {'MaxHold':>8} {'Trades':>8} {'Return%':>10} {'Sharpe':>8} {'WinRate':>8} {'MaxDD%':>8}")
    print("-" * 80)
    for _, row in top_short.iterrows():
        print(f"{row['short_entry']:>8.0f} {row['short_exit']:>8.0f} {row['max_hold']:>8.0f} "
              f"{row['n_trades']:>8.0f} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f} "
              f"{row['win_rate']:>7.1f}% {row['max_dd']:>7.1f}%")

    # Best SHORT params
    if len(valid_short) > 0:
        best_short_row = valid_short.loc[valid_short['sharpe'].idxmax()]
        best_short_entry = best_short_row['short_entry']
        best_short_exit = best_short_row['short_exit']
        best_short_hold = int(best_short_row['max_hold'])
    else:
        best_short_entry = 70
        best_short_exit = 40
        best_short_hold = 10

    print(f"\n>>> BEST SHORT PARAMETERS <<<")
    print(f"    CRSI Entry: > {best_short_entry}")
    print(f"    CRSI Exit: < {best_short_exit}")
    print(f"    Max Hold: {best_short_hold} bars")

    # =========================================================================
    # STEP 2: COMBINE BEST LONG + SHORT
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 2: COMBINED LONG + SHORT STRATEGY")
    print("=" * 100)

    # Use best long params from Phase 4 and best short from above
    combined_params = StrategyParams(
        long_entry=35.0,
        long_exit=60.0,
        long_max_hold=8,
        short_entry=best_short_entry,
        short_exit=best_short_exit,
        short_max_hold=best_short_hold,
        ema_period=200
    )

    all_trades = run_long_short_strategy(df, combined_params)
    long_trades = [t for t in all_trades if t.direction == 'long']
    short_trades = [t for t in all_trades if t.direction == 'short']

    all_metrics = calculate_metrics(all_trades, df)
    long_metrics = calculate_metrics(long_trades, df)
    short_metrics = calculate_metrics(short_trades, df)

    print(f"\n{'Metric':<20} {'LONG':>15} {'SHORT':>15} {'COMBINED':>15}")
    print("-" * 70)
    print(f"{'Trades':<20} {long_metrics['n_trades']:>15} {short_metrics['n_trades']:>15} {all_metrics['n_trades']:>15}")
    print(f"{'Total Return':<20} {long_metrics['total_return']:>+14.1f}% {short_metrics['total_return']:>+14.1f}% {all_metrics['total_return']:>+14.1f}%")
    print(f"{'Sharpe Ratio':<20} {long_metrics['sharpe']:>15.2f} {short_metrics['sharpe']:>15.2f} {all_metrics['sharpe']:>15.2f}")
    print(f"{'Win Rate':<20} {long_metrics['win_rate']:>14.1f}% {short_metrics['win_rate']:>14.1f}% {all_metrics['win_rate']:>14.1f}%")
    print(f"{'Max Drawdown':<20} {long_metrics['max_dd']:>14.1f}% {short_metrics['max_dd']:>14.1f}% {all_metrics['max_dd']:>14.1f}%")
    print(f"{'Profit Factor':<20} {long_metrics['profit_factor']:>15.2f} {short_metrics['profit_factor']:>15.2f} {all_metrics['profit_factor']:>15.2f}")
    print(f"{'Avg Trade':<20} {long_metrics['avg_trade']:>+14.2f}% {short_metrics['avg_trade']:>+14.2f}% {all_metrics['avg_trade']:>+14.2f}%")
    print(f"{'Avg Bars Held':<20} {long_metrics['avg_bars']:>15.1f} {short_metrics['avg_bars']:>15.1f} {all_metrics['avg_bars']:>15.1f}")

    # =========================================================================
    # STEP 3: WALK-FORWARD VALIDATION
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 3: WALK-FORWARD VALIDATION (5 Folds)")
    print("=" * 100)

    wf_results, wf_summary = walk_forward_validation(df, combined_params, n_folds=5)

    print(f"\n{'Fold':>6} {'Test Period':<25} {'Total':>8} {'Long':>8} {'Short':>8} {'Return%':>10} {'Sharpe':>8}")
    print("-" * 90)
    for _, row in wf_results.iterrows():
        test_period = f"{row['test_start'].strftime('%Y-%m-%d')} to {row['test_end'].strftime('%Y-%m-%d')}"
        print(f"{row['fold']:>6} {test_period:<25} {row['total_trades']:>8.0f} {row['long_trades']:>8.0f} "
              f"{row['short_trades']:>8.0f} {row['total_return']:>+9.1f}% {row['sharpe']:>8.2f}")

    print(f"\n--- WALK-FORWARD SUMMARY ---")
    print(f"Average Return: {wf_summary['avg_return']:+.1f}% (+/- {wf_summary['std_return']:.1f}%)")
    print(f"Average Sharpe: {wf_summary['avg_sharpe']:.2f}")
    print(f"Profitable Folds: {wf_summary['profitable_folds']}/{wf_summary['total_folds']}")
    print(f"Consistency: {wf_summary['consistency']:.0f}%")

    # =========================================================================
    # STEP 4: MONTE CARLO
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 4: MONTE CARLO BOOTSTRAP (10,000 Simulations)")
    print("=" * 100)

    mc_all = monte_carlo_bootstrap(all_trades)
    mc_long = monte_carlo_bootstrap(long_trades)
    mc_short = monte_carlo_bootstrap(short_trades)

    print(f"\n{'Metric':<25} {'LONG':>15} {'SHORT':>15} {'COMBINED':>15}")
    print("-" * 75)
    print(f"{'MC Mean Return':<25} {mc_long['mc_mean']:>+14.1f}% {mc_short['mc_mean']:>+14.1f}% {mc_all['mc_mean']:>+14.1f}%")
    print(f"{'MC 5th Percentile':<25} {mc_long['mc_p5']:>+14.1f}% {mc_short['mc_p5']:>+14.1f}% {mc_all['mc_p5']:>+14.1f}%")
    print(f"{'MC 95th Percentile':<25} {mc_long['mc_p95']:>+14.1f}% {mc_short['mc_p95']:>+14.1f}% {mc_all['mc_p95']:>+14.1f}%")
    print(f"{'P(Profit > 0)':<25} {mc_long['prob_profit']:>14.1f}% {mc_short['prob_profit']:>14.1f}% {mc_all['prob_profit']:>14.1f}%")

    # =========================================================================
    # STEP 5: YEARLY BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 100)
    print("STEP 5: YEARLY BREAKDOWN BY DIRECTION")
    print("=" * 100)

    df_trades = pd.DataFrame([{
        'exit_time': t.exit_time,
        'direction': t.direction,
        'pnl_pct': t.pnl_pct
    } for t in all_trades])
    df_trades['year'] = pd.to_datetime(df_trades['exit_time']).dt.year

    yearly_all = df_trades.groupby('year')['pnl_pct'].agg(['count', 'sum']).round(1)
    yearly_long = df_trades[df_trades['direction'] == 'long'].groupby('year')['pnl_pct'].agg(['count', 'sum']).round(1)
    yearly_short = df_trades[df_trades['direction'] == 'short'].groupby('year')['pnl_pct'].agg(['count', 'sum']).round(1)

    print(f"\n{'Year':>6} {'Long Trades':>12} {'Long Ret%':>12} {'Short Trades':>13} {'Short Ret%':>12} {'Total Ret%':>12}")
    print("-" * 75)

    for year in sorted(df_trades['year'].unique()):
        l_count = yearly_long.loc[year, 'count'] if year in yearly_long.index else 0
        l_ret = yearly_long.loc[year, 'sum'] if year in yearly_long.index else 0
        s_count = yearly_short.loc[year, 'count'] if year in yearly_short.index else 0
        s_ret = yearly_short.loc[year, 'sum'] if year in yearly_short.index else 0
        total_ret = l_ret + s_ret
        print(f"{year:>6} {l_count:>12.0f} {l_ret:>+11.1f}% {s_count:>13.0f} {s_ret:>+11.1f}% {total_ret:>+11.1f}%")

    # =========================================================================
    # FINAL REPORT
    # =========================================================================
    print("\n" + "=" * 100)
    print("FINAL PERFORMANCE REPORT: LONG + SHORT STRATEGY")
    print("=" * 100)

    print(f"""
============================================================
STRATEGY PARAMETERS
============================================================
LONG TRADES:
  - Entry: Price > EMA(200) AND CRSI < {combined_params.long_entry}
  - Exit: CRSI > {combined_params.long_exit} OR {combined_params.long_max_hold} bars held

SHORT TRADES:
  - Entry: Price < EMA(200) AND CRSI > {combined_params.short_entry}
  - Exit: CRSI < {combined_params.short_exit} OR {combined_params.short_max_hold} bars held

============================================================
COMBINED PERFORMANCE ({data_years:.1f} years)
============================================================
Total Return:      {all_metrics['total_return']:+.1f}%
Annualized Return: {all_metrics['total_return']/data_years:+.1f}%
Sharpe Ratio:      {all_metrics['sharpe']:.2f}
Win Rate:          {all_metrics['win_rate']:.1f}%
Max Drawdown:      {all_metrics['max_dd']:.1f}%
Profit Factor:     {all_metrics['profit_factor']:.2f}
Total Trades:      {all_metrics['n_trades']} ({all_metrics['n_trades']/data_years:.0f}/year)

============================================================
BREAKDOWN BY DIRECTION
============================================================
                    LONG              SHORT
Trades:             {long_metrics['n_trades']:<18} {short_metrics['n_trades']}
Return:             {long_metrics['total_return']:+.1f}%{' '*(14-len(f"{long_metrics['total_return']:+.1f}%"))} {short_metrics['total_return']:+.1f}%
Sharpe:             {long_metrics['sharpe']:.2f}{' '*(16-len(f"{long_metrics['sharpe']:.2f}"))} {short_metrics['sharpe']:.2f}
Win Rate:           {long_metrics['win_rate']:.1f}%{' '*(15-len(f"{long_metrics['win_rate']:.1f}%"))} {short_metrics['win_rate']:.1f}%
Profit Factor:      {long_metrics['profit_factor']:.2f}{' '*(16-len(f"{long_metrics['profit_factor']:.2f}"))} {short_metrics['profit_factor']:.2f}

============================================================
VALIDATION RESULTS
============================================================
Walk-Forward Consistency: {wf_summary['consistency']:.0f}%
Walk-Forward Avg Return:  {wf_summary['avg_return']:+.1f}%
Monte Carlo P(Profit):    {mc_all['prob_profit']:.1f}%
Monte Carlo 5th Pctl:     {mc_all['mc_p5']:+.1f}%
""")

    # Final verdict
    print("=" * 60)
    print("FINAL VERDICT")
    print("=" * 60)

    tests_passed = 0
    total_tests = 5

    if all_metrics['sharpe'] > 0.5:
        tests_passed += 1
        print(f"[PASS] Sharpe Ratio > 0.5: {all_metrics['sharpe']:.2f}")
    else:
        print(f"[FAIL] Sharpe Ratio > 0.5: {all_metrics['sharpe']:.2f}")

    if wf_summary['consistency'] >= 60:
        tests_passed += 1
        print(f"[PASS] Walk-Forward >= 60%: {wf_summary['consistency']:.0f}%")
    else:
        print(f"[FAIL] Walk-Forward >= 60%: {wf_summary['consistency']:.0f}%")

    if mc_all['prob_profit'] >= 95:
        tests_passed += 1
        print(f"[PASS] MC P(Profit) >= 95%: {mc_all['prob_profit']:.1f}%")
    else:
        print(f"[FAIL] MC P(Profit) >= 95%: {mc_all['prob_profit']:.1f}%")

    if all_metrics['expectancy'] > 0:
        tests_passed += 1
        print(f"[PASS] Positive Expectancy: {all_metrics['expectancy']:+.3f}%")
    else:
        print(f"[FAIL] Positive Expectancy: {all_metrics['expectancy']:+.3f}%")

    if all_metrics['profit_factor'] > 1.2:
        tests_passed += 1
        print(f"[PASS] Profit Factor > 1.2: {all_metrics['profit_factor']:.2f}")
    else:
        print(f"[FAIL] Profit Factor > 1.2: {all_metrics['profit_factor']:.2f}")

    print(f"\n>>> TESTS PASSED: {tests_passed}/{total_tests}")

    # Analysis
    print("\n" + "=" * 60)
    print("ANALYSIS: LONG vs SHORT")
    print("=" * 60)

    if short_metrics['total_return'] > 0:
        print(f"\nSHORT SIDE ADDS VALUE:")
        print(f"  - Short Return: {short_metrics['total_return']:+.1f}%")
        print(f"  - Short Sharpe: {short_metrics['sharpe']:.2f}")
        print(f"  - Long+Short improves diversification")
    else:
        print(f"\nSHORT SIDE ANALYSIS:")
        print(f"  - Short Return: {short_metrics['total_return']:+.1f}%")
        print(f"  - Short Sharpe: {short_metrics['sharpe']:.2f}")
        if short_metrics['sharpe'] < 0.3:
            print(f"  - WARNING: Short side has weak edge")
            print(f"  - Consider: Long-only strategy may be better")

    print("\n" + "=" * 100)
    print("END OF PHASE 4B LONG + SHORT OPTIMIZATION")
    print("=" * 100)


if __name__ == '__main__':
    main()
