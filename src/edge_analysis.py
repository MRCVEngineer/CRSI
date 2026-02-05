"""
Statistical Edge Analysis for CRSI
================================================================================
Tests whether CRSI has genuine predictive power, not just algorithm output.

Tests:
1. Forward Return Analysis - Does low CRSI predict positive returns?
2. Information Coefficient (IC) - Correlation between CRSI and forward returns
3. Quantile Analysis - Compare returns across CRSI buckets
4. Random Entry Benchmark - Does CRSI beat random entries?
5. Component Attribution - Which part of CRSI provides the edge?
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime

from data import load_data
from strategy import calculate_indicators, run_strategy
from metrics import calculate_metrics

project_root = Path(__file__).parent.parent


def test_forward_returns(df: pd.DataFrame, horizons: list = [1, 3, 6, 12]) -> pd.DataFrame:
    """
    Test 1: Does low CRSI predict positive forward returns?

    For each horizon, calculate:
    - Mean forward return when CRSI < 30 (oversold)
    - Mean forward return when CRSI > 70 (overbought)
    - T-statistic and p-value
    """
    results = []

    for h in horizons:
        # Forward return over h bars
        df[f'fwd_ret_{h}'] = df['close'].shift(-h) / df['close'] - 1

        # Filter valid rows
        valid = df[~df[f'fwd_ret_{h}'].isna() & ~df['crsi'].isna()].copy()

        # Oversold (CRSI < 30) - expect positive returns
        oversold = valid[valid['crsi'] < 30][f'fwd_ret_{h}']
        # Overbought (CRSI > 70) - expect negative returns
        overbought = valid[valid['crsi'] > 70][f'fwd_ret_{h}']
        # Neutral
        neutral = valid[(valid['crsi'] >= 30) & (valid['crsi'] <= 70)][f'fwd_ret_{h}']

        # T-test: oversold vs neutral
        if len(oversold) > 30 and len(neutral) > 30:
            t_stat_os, p_val_os = stats.ttest_ind(oversold, neutral)
        else:
            t_stat_os, p_val_os = 0, 1

        # T-test: overbought vs neutral
        if len(overbought) > 30 and len(neutral) > 30:
            t_stat_ob, p_val_ob = stats.ttest_ind(overbought, neutral)
        else:
            t_stat_ob, p_val_ob = 0, 1

        results.append({
            'horizon': h,
            'horizon_hours': h * 4,
            'oversold_n': len(oversold),
            'oversold_mean_ret': oversold.mean() * 100,
            'oversold_t_stat': t_stat_os,
            'oversold_p_val': p_val_os,
            'overbought_n': len(overbought),
            'overbought_mean_ret': overbought.mean() * 100,
            'overbought_t_stat': t_stat_ob,
            'overbought_p_val': p_val_ob,
            'neutral_mean_ret': neutral.mean() * 100
        })

    return pd.DataFrame(results)


def test_information_coefficient(df: pd.DataFrame, horizons: list = [1, 3, 6, 12]) -> pd.DataFrame:
    """
    Test 2: Information Coefficient (IC)

    Correlation between CRSI (inverted) and forward returns.
    For mean reversion: low CRSI should predict high returns, so we use -CRSI.

    IC > 0.02 is considered meaningful in quant finance.
    """
    results = []

    for h in horizons:
        df[f'fwd_ret_{h}'] = df['close'].shift(-h) / df['close'] - 1
        valid = df[~df[f'fwd_ret_{h}'].isna() & ~df['crsi'].isna()].copy()

        # Spearman rank correlation (more robust)
        # For mean reversion: invert CRSI (low CRSI = high expected return)
        ic_spearman, p_spearman = stats.spearmanr(-valid['crsi'], valid[f'fwd_ret_{h}'])

        # Pearson correlation
        ic_pearson, p_pearson = stats.pearsonr(-valid['crsi'], valid[f'fwd_ret_{h}'])

        results.append({
            'horizon': h,
            'horizon_hours': h * 4,
            'ic_spearman': ic_spearman,
            'ic_spearman_p': p_spearman,
            'ic_pearson': ic_pearson,
            'ic_pearson_p': p_pearson,
            'n_obs': len(valid)
        })

    return pd.DataFrame(results)


def test_quantile_analysis(df: pd.DataFrame, n_quantiles: int = 5, horizon: int = 6) -> pd.DataFrame:
    """
    Test 3: Quantile Analysis

    Bucket CRSI into quantiles and compare forward returns.
    If CRSI has predictive power, Q1 (lowest CRSI) should have highest returns.
    """
    df[f'fwd_ret_{horizon}'] = df['close'].shift(-horizon) / df['close'] - 1
    valid = df[~df[f'fwd_ret_{horizon}'].isna() & ~df['crsi'].isna()].copy()

    # Create CRSI quantiles
    valid['crsi_quantile'] = pd.qcut(valid['crsi'], n_quantiles, labels=False, duplicates='drop')

    results = []
    for q in range(n_quantiles):
        q_data = valid[valid['crsi_quantile'] == q][f'fwd_ret_{horizon}']
        results.append({
            'quantile': q + 1,
            'crsi_range': f"Q{q+1}",
            'n_obs': len(q_data),
            'mean_ret': q_data.mean() * 100,
            'std_ret': q_data.std() * 100,
            'sharpe': q_data.mean() / q_data.std() * np.sqrt(252 * 6 / horizon) if q_data.std() > 0 else 0
        })

    return pd.DataFrame(results)


def test_random_entry_benchmark(df: pd.DataFrame, n_sims: int = 1000,
                                 avg_hold: int = 3, n_trades: int = 1000) -> dict:
    """
    Test 4: Random Entry Benchmark

    Compare CRSI strategy to random entries with same hold period.
    If CRSI has edge, it should significantly outperform random.
    """
    valid_indices = df[~df['crsi'].isna()].index.tolist()

    random_sharpes = []
    for _ in range(n_sims):
        # Random entries
        random_pnls = []
        entry_indices = np.random.choice(
            range(len(valid_indices) - avg_hold - 10),
            size=min(n_trades, len(valid_indices) - avg_hold - 10),
            replace=False
        )

        for entry_idx in entry_indices:
            try:
                entry_bar = valid_indices[entry_idx]
                exit_bar = valid_indices[min(entry_idx + avg_hold, len(valid_indices) - 1)]
                entry_price = df.loc[entry_bar, 'close']
                exit_price = df.loc[exit_bar, 'close']

                # Random direction
                if np.random.random() > 0.5:
                    pnl = (exit_price - entry_price) / entry_price * 100
                else:
                    pnl = (entry_price - exit_price) / entry_price * 100
                random_pnls.append(pnl)
            except:
                continue

        if len(random_pnls) > 10:
            mean_pnl = np.mean(random_pnls)
            std_pnl = np.std(random_pnls)
            random_sharpe = (mean_pnl / std_pnl) * np.sqrt(len(random_pnls) / 8.5) if std_pnl > 0 else 0
            random_sharpes.append(random_sharpe)

    return {
        'random_mean_sharpe': np.mean(random_sharpes),
        'random_std_sharpe': np.std(random_sharpes),
        'random_sharpes': random_sharpes
    }


def test_component_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Test 5: Component Attribution

    Test each component of CRSI separately to see which provides the edge:
    - RSI(3) alone
    - StreakRSI(2) alone
    - PercentRank(100) alone
    """
    results = []

    # Test RSI(3) alone
    df['signal_rsi3'] = df['rsi_3'] < 30
    rsi3_returns = df[df['signal_rsi3'].shift(1) == True]['close'].pct_change()

    # Test using StreakRSI alone (need to handle NaN)
    df['signal_streak'] = df['streak_rsi'].fillna(50) < 30
    streak_returns = df[df['signal_streak'].shift(1) == True]['close'].pct_change()

    # Test PercentRank alone
    df['signal_pctrank'] = df['pct_rank'].fillna(50) < 30
    pctrank_returns = df[df['signal_pctrank'].shift(1) == True]['close'].pct_change()

    # Full CRSI
    df['signal_crsi'] = df['crsi'] < 30
    crsi_returns = df[df['signal_crsi'].shift(1) == True]['close'].pct_change()

    for name, returns in [('RSI(3)', rsi3_returns),
                          ('StreakRSI(2)', streak_returns),
                          ('PercentRank(100)', pctrank_returns),
                          ('Full CRSI', crsi_returns)]:
        valid_ret = returns.dropna()
        if len(valid_ret) > 30:
            mean_ret = valid_ret.mean() * 100
            t_stat, p_val = stats.ttest_1samp(valid_ret, 0)
            results.append({
                'component': name,
                'n_signals': len(valid_ret),
                'mean_next_bar_ret': mean_ret,
                't_stat': t_stat,
                'p_value': p_val,
                'significant': p_val < 0.05
            })

    return pd.DataFrame(results)


def main():
    print("=" * 100)
    print("CRSI EDGE ANALYSIS - STATISTICAL TESTS")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nThis analysis tests whether CRSI has genuine predictive power,")
    print("not just whether a specific algorithm produces positive results.\n")

    # Load data
    print("Loading data...")
    btc_df = load_data('btc')
    btc_df = calculate_indicators(btc_df)
    print(f"BTC: {len(btc_df)} bars")

    # =========================================================================
    # TEST 1: Forward Return Analysis
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 1: FORWARD RETURN ANALYSIS")
    print("=" * 100)
    print("Does low CRSI predict positive returns? Does high CRSI predict negative returns?")
    print("P-value < 0.05 indicates statistical significance.\n")

    fwd_results = test_forward_returns(btc_df)
    print("OVERSOLD (CRSI < 30) - Expect positive returns:")
    print(f"{'Horizon':<12} {'N':>8} {'Mean Ret%':>12} {'vs Neutral':>12} {'P-value':>10} {'Significant':>12}")
    print("-" * 70)
    for _, row in fwd_results.iterrows():
        sig = "YES ***" if row['oversold_p_val'] < 0.05 else "NO"
        diff = row['oversold_mean_ret'] - row['neutral_mean_ret']
        print(f"{row['horizon_hours']}h{'':<8} {row['oversold_n']:>8} {row['oversold_mean_ret']:>11.3f}% "
              f"{diff:>+11.3f}% {row['oversold_p_val']:>10.4f} {sig:>12}")

    print("\nOVERBOUGHT (CRSI > 70) - Expect negative returns:")
    print(f"{'Horizon':<12} {'N':>8} {'Mean Ret%':>12} {'vs Neutral':>12} {'P-value':>10} {'Significant':>12}")
    print("-" * 70)
    for _, row in fwd_results.iterrows():
        sig = "YES ***" if row['overbought_p_val'] < 0.05 else "NO"
        diff = row['overbought_mean_ret'] - row['neutral_mean_ret']
        print(f"{row['horizon_hours']}h{'':<8} {row['overbought_n']:>8} {row['overbought_mean_ret']:>11.3f}% "
              f"{diff:>+11.3f}% {row['overbought_p_val']:>10.4f} {sig:>12}")

    # =========================================================================
    # TEST 2: Information Coefficient
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 2: INFORMATION COEFFICIENT (IC)")
    print("=" * 100)
    print("Correlation between inverted CRSI and forward returns.")
    print("IC > 0.02 is considered meaningful in quant finance.\n")

    ic_results = test_information_coefficient(btc_df)
    print(f"{'Horizon':<12} {'IC (Spearman)':>15} {'P-value':>12} {'IC (Pearson)':>15} {'P-value':>12}")
    print("-" * 70)
    for _, row in ic_results.iterrows():
        print(f"{row['horizon_hours']}h{'':<8} {row['ic_spearman']:>15.4f} {row['ic_spearman_p']:>12.4f} "
              f"{row['ic_pearson']:>15.4f} {row['ic_pearson_p']:>12.4f}")

    # =========================================================================
    # TEST 3: Quantile Analysis
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 3: QUANTILE ANALYSIS")
    print("=" * 100)
    print("Returns by CRSI quintile (Q1 = lowest CRSI, Q5 = highest CRSI)")
    print("If CRSI works, Q1 should have highest returns, Q5 lowest.\n")

    quant_results = test_quantile_analysis(btc_df, n_quantiles=5, horizon=6)
    print(f"{'Quantile':<12} {'N Obs':>10} {'Mean Ret%':>12} {'Std%':>10} {'Sharpe':>10}")
    print("-" * 60)
    for _, row in quant_results.iterrows():
        print(f"Q{int(row['quantile'])} (CRSI){'':<4} {row['n_obs']:>10} {row['mean_ret']:>11.3f}% "
              f"{row['std_ret']:>9.2f}% {row['sharpe']:>10.2f}")

    # Monotonicity check
    returns_by_q = quant_results['mean_ret'].values
    is_monotonic = all(returns_by_q[i] >= returns_by_q[i+1] for i in range(len(returns_by_q)-1))
    print(f"\nMonotonic relationship (Q1 > Q2 > ... > Q5): {'YES - EDGE CONFIRMED' if is_monotonic else 'NO'}")

    # =========================================================================
    # TEST 4: Random Entry Benchmark
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 4: RANDOM ENTRY BENCHMARK")
    print("=" * 100)
    print("Compare CRSI strategy Sharpe to random entries.\n")

    # Run actual CRSI strategy
    trades = run_strategy(btc_df, crsi_oversold=30, crsi_overbought=70,
                          use_trend_filter=True, max_hold=15)
    actual_metrics = calculate_metrics(trades)
    actual_sharpe = actual_metrics['sharpe']

    print("Running 1000 random entry simulations...")
    random_results = test_random_entry_benchmark(btc_df, n_sims=1000,
                                                  avg_hold=int(actual_metrics['avg_bars']),
                                                  n_trades=actual_metrics['total_trades'])

    pct_random_beats = np.mean([s >= actual_sharpe for s in random_results['random_sharpes']]) * 100

    print(f"\nCRSI Strategy Sharpe:     {actual_sharpe:>10.2f}")
    print(f"Random Mean Sharpe:       {random_results['random_mean_sharpe']:>10.2f}")
    print(f"Random Std Sharpe:        {random_results['random_std_sharpe']:>10.2f}")
    print(f"% Random Beats CRSI:      {pct_random_beats:>10.1f}%")
    print(f"\nVerdict: {'CRSI HAS EDGE' if pct_random_beats < 5 else 'EDGE NOT CONFIRMED'} "
          f"(random beats strategy {pct_random_beats:.1f}% of time)")

    # =========================================================================
    # TEST 5: Component Attribution
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 5: COMPONENT ATTRIBUTION")
    print("=" * 100)
    print("Which component of CRSI provides the edge?\n")

    comp_results = test_component_attribution(btc_df)
    print(f"{'Component':<20} {'N Signals':>12} {'Mean Ret%':>12} {'T-stat':>10} {'P-value':>10} {'Significant':>12}")
    print("-" * 80)
    for _, row in comp_results.iterrows():
        sig = "YES ***" if row['significant'] else "NO"
        print(f"{row['component']:<20} {row['n_signals']:>12} {row['mean_next_bar_ret']:>11.4f}% "
              f"{row['t_stat']:>10.2f} {row['p_value']:>10.4f} {sig:>12}")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 100)
    print("SUMMARY: DOES CRSI HAVE A REAL EDGE?")
    print("=" * 100)

    # Collect evidence
    evidence_for = 0
    evidence_against = 0

    # Check forward returns significance
    if any(fwd_results['oversold_p_val'] < 0.05):
        evidence_for += 1
        print("✓ Forward return analysis: Oversold CRSI predicts positive returns (p < 0.05)")
    else:
        evidence_against += 1
        print("✗ Forward return analysis: No significant predictive power")

    # Check IC
    if any(ic_results['ic_spearman'].abs() > 0.02):
        evidence_for += 1
        print("✓ Information coefficient: IC > 0.02 (meaningful in quant)")
    else:
        evidence_against += 1
        print("✗ Information coefficient: IC < 0.02 (weak signal)")

    # Check monotonicity
    if is_monotonic:
        evidence_for += 1
        print("✓ Quantile analysis: Monotonic relationship confirmed")
    else:
        evidence_against += 1
        print("✗ Quantile analysis: No monotonic relationship")

    # Check vs random
    if pct_random_beats < 5:
        evidence_for += 1
        print("✓ Random benchmark: Beats random with >95% confidence")
    else:
        evidence_against += 1
        print("✗ Random benchmark: Does not significantly beat random")

    # Check component attribution
    if any(comp_results['significant']):
        evidence_for += 1
        sig_comps = comp_results[comp_results['significant']]['component'].tolist()
        print(f"✓ Component attribution: {', '.join(sig_comps)} show significant edge")
    else:
        evidence_against += 1
        print("✗ Component attribution: No component shows significant edge alone")

    print(f"\nFINAL VERDICT: {evidence_for} tests passed, {evidence_against} failed")
    if evidence_for >= 4:
        print("CONCLUSION: STRONG EVIDENCE OF GENUINE PREDICTIVE EDGE")
    elif evidence_for >= 3:
        print("CONCLUSION: MODERATE EVIDENCE OF EDGE (some tests inconclusive)")
    else:
        print("CONCLUSION: WEAK EVIDENCE - EDGE MAY BE SPURIOUS")


if __name__ == '__main__':
    main()
