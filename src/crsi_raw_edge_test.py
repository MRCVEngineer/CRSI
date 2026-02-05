"""
Raw CRSI Edge Test
================================================================================
Test whether the CRSI indicator itself has predictive power,
independent of any trading algorithm.

Focus on:
1. Extreme thresholds (5, 10, 15, 20 for oversold; 80, 85, 90, 95 for overbought)
2. Simple next-bar return prediction (no algorithm, no filters)
3. Statistical significance via t-test
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime

from data import load_data
from strategy import calculate_indicators

project_root = Path(__file__).parent.parent


def test_threshold_edge(df: pd.DataFrame, thresholds: list, direction: str = 'oversold',
                        horizons: list = [1, 2, 3, 6, 12]) -> pd.DataFrame:
    """
    Test if extreme CRSI predicts returns at various thresholds.

    No algorithm - just: "When CRSI < X, what is the next N-bar return?"
    """
    results = []

    for thresh in thresholds:
        for h in horizons:
            # Forward return
            fwd_col = f'fwd_ret_{h}'
            df[fwd_col] = (df['close'].shift(-h) / df['close'] - 1) * 100  # in percent

            valid = df[~df[fwd_col].isna() & ~df['crsi'].isna()].copy()

            if direction == 'oversold':
                signal_mask = valid['crsi'] < thresh
            else:  # overbought
                signal_mask = valid['crsi'] > thresh

            signal_returns = valid.loc[signal_mask, fwd_col]
            baseline_returns = valid.loc[~signal_mask, fwd_col]

            if len(signal_returns) < 30:
                continue

            # T-test: signal returns vs 0
            t_stat_zero, p_val_zero = stats.ttest_1samp(signal_returns, 0)

            # T-test: signal returns vs baseline
            t_stat_base, p_val_base = stats.ttest_ind(signal_returns, baseline_returns)

            # Effect size (Cohen's d)
            pooled_std = np.sqrt((signal_returns.std()**2 + baseline_returns.std()**2) / 2)
            cohens_d = (signal_returns.mean() - baseline_returns.mean()) / pooled_std if pooled_std > 0 else 0

            results.append({
                'direction': direction,
                'threshold': thresh,
                'horizon_bars': h,
                'horizon_hours': h * 4,
                'n_signals': len(signal_returns),
                'pct_of_data': len(signal_returns) / len(valid) * 100,
                'mean_ret': signal_returns.mean(),
                'std_ret': signal_returns.std(),
                'baseline_ret': baseline_returns.mean(),
                't_stat_vs_zero': t_stat_zero,
                'p_val_vs_zero': p_val_zero,
                't_stat_vs_base': t_stat_base,
                'p_val_vs_base': p_val_base,
                'cohens_d': cohens_d,
                'sharpe_like': signal_returns.mean() / signal_returns.std() * np.sqrt(252 * 6 / h) if signal_returns.std() > 0 else 0
            })

    return pd.DataFrame(results)


def test_component_raw_edge(df: pd.DataFrame, thresholds: list = [10, 20, 30],
                            horizon: int = 3) -> pd.DataFrame:
    """
    Test each CRSI component separately at various thresholds.
    """
    results = []
    fwd_col = f'fwd_ret_{horizon}'
    df[fwd_col] = (df['close'].shift(-horizon) / df['close'] - 1) * 100

    valid = df[~df[fwd_col].isna()].copy()

    components = {
        'RSI(3)': 'rsi_3',
        'StreakRSI(2)': 'streak_rsi',
        'PercentRank(100)': 'pct_rank',
        'Full CRSI': 'crsi'
    }

    for comp_name, col in components.items():
        if col not in valid.columns or valid[col].isna().all():
            continue

        comp_valid = valid[~valid[col].isna()].copy()

        for thresh in thresholds:
            signal_mask = comp_valid[col] < thresh
            signal_returns = comp_valid.loc[signal_mask, fwd_col]
            baseline_returns = comp_valid.loc[~signal_mask, fwd_col]

            if len(signal_returns) < 30:
                continue

            t_stat, p_val = stats.ttest_ind(signal_returns, baseline_returns)

            results.append({
                'component': comp_name,
                'threshold': thresh,
                'n_signals': len(signal_returns),
                'pct_of_data': len(signal_returns) / len(comp_valid) * 100,
                'signal_mean_ret': signal_returns.mean(),
                'baseline_mean_ret': baseline_returns.mean(),
                'edge': signal_returns.mean() - baseline_returns.mean(),
                't_stat': t_stat,
                'p_value': p_val,
                'significant': p_val < 0.05
            })

    return pd.DataFrame(results)


def test_crsi_bins(df: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    """
    Divide CRSI into fine bins and show returns for each.
    This reveals the full relationship between CRSI and returns.
    """
    fwd_col = f'fwd_ret_{horizon}'
    df[fwd_col] = (df['close'].shift(-horizon) / df['close'] - 1) * 100

    valid = df[~df[fwd_col].isna() & ~df['crsi'].isna()].copy()

    # Create CRSI bins: 0-10, 10-20, ..., 90-100
    bins = list(range(0, 101, 10))
    labels = [f'{bins[i]}-{bins[i+1]}' for i in range(len(bins)-1)]
    valid['crsi_bin'] = pd.cut(valid['crsi'], bins=bins, labels=labels, include_lowest=True)

    results = []
    for bin_label in labels:
        bin_data = valid[valid['crsi_bin'] == bin_label][fwd_col]
        if len(bin_data) > 10:
            t_stat, p_val = stats.ttest_1samp(bin_data, 0)
            results.append({
                'crsi_bin': bin_label,
                'n_obs': len(bin_data),
                'mean_ret': bin_data.mean(),
                'std_ret': bin_data.std(),
                't_stat': t_stat,
                'p_value': p_val,
                'significant': p_val < 0.05
            })

    return pd.DataFrame(results)


def main():
    print("=" * 100)
    print("RAW CRSI EDGE TEST - INDICATOR PREDICTIVE POWER")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nTesting raw CRSI indicator - NO algorithm, NO filters, NO exit rules.")
    print("Just: 'When CRSI < X, what is the forward return?'\n")

    # Load data
    print("Loading data...")
    btc_df = load_data('btc')
    btc_df = calculate_indicators(btc_df)
    print(f"BTC: {len(btc_df)} bars\n")

    # =========================================================================
    # TEST 1: OVERSOLD THRESHOLDS (5, 10, 15, 20, 25, 30)
    # =========================================================================
    print("=" * 100)
    print("TEST 1: OVERSOLD THRESHOLDS (CRSI < X)")
    print("=" * 100)
    print("When CRSI drops below threshold, what is the forward return?")
    print("Expecting: POSITIVE returns (mean reversion up)\n")

    oversold_results = test_threshold_edge(
        btc_df,
        thresholds=[5, 10, 15, 20, 25, 30],
        direction='oversold',
        horizons=[1, 3, 6, 12]
    )

    # Show results grouped by threshold
    for thresh in [5, 10, 15, 20, 25, 30]:
        thresh_data = oversold_results[oversold_results['threshold'] == thresh]
        if thresh_data.empty:
            continue
        print(f"\n--- CRSI < {thresh} ---")
        print(f"{'Horizon':<10} {'N Signals':>10} {'% Data':>8} {'Mean Ret%':>12} {'vs Base':>10} {'T-stat':>8} {'P-value':>10} {'Sig?':>6}")
        print("-" * 85)
        for _, row in thresh_data.iterrows():
            edge = row['mean_ret'] - row['baseline_ret']
            sig = "***" if row['p_val_vs_base'] < 0.05 else ("*" if row['p_val_vs_base'] < 0.1 else "")
            print(f"{row['horizon_hours']}h{'':<6} {row['n_signals']:>10} {row['pct_of_data']:>7.1f}% "
                  f"{row['mean_ret']:>11.3f}% {edge:>+9.3f}% {row['t_stat_vs_base']:>8.2f} "
                  f"{row['p_val_vs_base']:>10.4f} {sig:>6}")

    # =========================================================================
    # TEST 2: OVERBOUGHT THRESHOLDS (70, 75, 80, 85, 90, 95)
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 2: OVERBOUGHT THRESHOLDS (CRSI > X)")
    print("=" * 100)
    print("When CRSI rises above threshold, what is the forward return?")
    print("Expecting: NEGATIVE returns (mean reversion down)\n")

    overbought_results = test_threshold_edge(
        btc_df,
        thresholds=[70, 75, 80, 85, 90, 95],
        direction='overbought',
        horizons=[1, 3, 6, 12]
    )

    for thresh in [70, 75, 80, 85, 90, 95]:
        thresh_data = overbought_results[overbought_results['threshold'] == thresh]
        if thresh_data.empty:
            continue
        print(f"\n--- CRSI > {thresh} ---")
        print(f"{'Horizon':<10} {'N Signals':>10} {'% Data':>8} {'Mean Ret%':>12} {'vs Base':>10} {'T-stat':>8} {'P-value':>10} {'Sig?':>6}")
        print("-" * 85)
        for _, row in thresh_data.iterrows():
            edge = row['mean_ret'] - row['baseline_ret']
            sig = "***" if row['p_val_vs_base'] < 0.05 else ("*" if row['p_val_vs_base'] < 0.1 else "")
            print(f"{row['horizon_hours']}h{'':<6} {row['n_signals']:>10} {row['pct_of_data']:>7.1f}% "
                  f"{row['mean_ret']:>11.3f}% {edge:>+9.3f}% {row['t_stat_vs_base']:>8.2f} "
                  f"{row['p_val_vs_base']:>10.4f} {sig:>6}")

    # =========================================================================
    # TEST 3: COMPONENT COMPARISON AT EXTREME THRESHOLDS
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 3: COMPONENT EDGE COMPARISON")
    print("=" * 100)
    print("Which component has the strongest edge at extreme levels?")
    print("Testing at thresholds: 5, 10, 15, 20\n")

    comp_results = test_component_raw_edge(btc_df, thresholds=[5, 10, 15, 20], horizon=3)

    print(f"{'Component':<18} {'Thresh':>6} {'N':>8} {'Signal Ret%':>12} {'Base Ret%':>11} {'Edge%':>10} {'P-value':>10} {'Sig?':>6}")
    print("-" * 95)
    for _, row in comp_results.iterrows():
        sig = "***" if row['significant'] else ""
        print(f"{row['component']:<18} {row['threshold']:>6} {row['n_signals']:>8} "
              f"{row['signal_mean_ret']:>11.3f}% {row['baseline_mean_ret']:>10.3f}% "
              f"{row['edge']:>+9.3f}% {row['p_value']:>10.4f} {sig:>6}")

    # =========================================================================
    # TEST 4: FULL CRSI DISTRIBUTION
    # =========================================================================
    print("\n" + "=" * 100)
    print("TEST 4: CRSI BIN ANALYSIS (3-bar forward return)")
    print("=" * 100)
    print("Forward returns for each CRSI decile:\n")

    bin_results = test_crsi_bins(btc_df, horizon=3)

    print(f"{'CRSI Bin':<12} {'N Obs':>10} {'Mean Ret%':>12} {'Std%':>10} {'T-stat':>10} {'P-value':>10} {'Sig?':>6}")
    print("-" * 75)
    for _, row in bin_results.iterrows():
        sig = "***" if row['significant'] else ""
        print(f"{row['crsi_bin']:<12} {row['n_obs']:>10} {row['mean_ret']:>11.3f}% "
              f"{row['std_ret']:>9.2f}% {row['t_stat']:>10.2f} {row['p_value']:>10.4f} {sig:>6}")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 100)
    print("SUMMARY: RAW CRSI PREDICTIVE POWER")
    print("=" * 100)

    # Find best oversold threshold
    if not oversold_results.empty:
        best_oversold = oversold_results.loc[oversold_results['p_val_vs_base'].idxmin()]
        print(f"\nBest OVERSOLD signal:")
        print(f"  Threshold: CRSI < {best_oversold['threshold']}")
        print(f"  Horizon: {best_oversold['horizon_hours']}h")
        print(f"  Edge: {best_oversold['mean_ret'] - best_oversold['baseline_ret']:+.3f}%")
        print(f"  P-value: {best_oversold['p_val_vs_base']:.4f}")
        print(f"  Significant: {'YES' if best_oversold['p_val_vs_base'] < 0.05 else 'NO'}")

    # Find best overbought threshold
    if not overbought_results.empty:
        best_overbought = overbought_results.loc[overbought_results['p_val_vs_base'].idxmin()]
        print(f"\nBest OVERBOUGHT signal:")
        print(f"  Threshold: CRSI > {best_overbought['threshold']}")
        print(f"  Horizon: {best_overbought['horizon_hours']}h")
        print(f"  Edge: {best_overbought['mean_ret'] - best_overbought['baseline_ret']:+.3f}%")
        print(f"  P-value: {best_overbought['p_val_vs_base']:.4f}")
        print(f"  Significant: {'YES' if best_overbought['p_val_vs_base'] < 0.05 else 'NO'}")

    # Count significant results
    all_results = pd.concat([oversold_results, overbought_results])
    n_significant = (all_results['p_val_vs_base'] < 0.05).sum()
    n_total = len(all_results)

    print(f"\nOverall: {n_significant}/{n_total} tests significant at p<0.05")
    print(f"Expected by chance: {n_total * 0.05:.1f}")

    if n_significant > n_total * 0.05 * 2:
        print("\nCONCLUSION: CRSI shows SOME raw predictive power beyond chance")
    else:
        print("\nCONCLUSION: CRSI raw predictive power is WEAK or not significant")


if __name__ == '__main__':
    main()
