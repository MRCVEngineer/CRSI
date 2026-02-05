"""
Phase 1: CRSI Raw Predictive Edge Analysis
================================================================================
Comprehensive statistical analysis of CRSI indicator's predictive power.

CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3

This module tests whether CRSI has genuine predictive power across multiple
thresholds and time horizons using rigorous statistical methods.

Author: Quantitative Research Team
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, List


# =============================================================================
# CRSI CALCULATION
# =============================================================================

def calculate_rsi(series: pd.Series, period: int) -> pd.Series:
    """Calculate RSI using exponential moving average."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_streak(close: pd.Series) -> pd.Series:
    """
    Calculate up/down streak.
    Positive = consecutive up days, Negative = consecutive down days.
    """
    streak = np.zeros(len(close))
    for i in range(1, len(close)):
        if close.iloc[i] > close.iloc[i-1]:
            streak[i] = max(streak[i-1], 0) + 1
        elif close.iloc[i] < close.iloc[i-1]:
            streak[i] = min(streak[i-1], 0) - 1
        else:
            streak[i] = 0
    return pd.Series(streak, index=close.index)


def calculate_streak_rsi(streak: pd.Series, period: int = 2) -> pd.Series:
    """Calculate RSI of the streak values."""
    delta = streak.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    streak_rsi = 100 - (100 / (1 + rs))
    return streak_rsi


def calculate_percent_rank(returns: pd.Series, lookback: int = 100) -> pd.Series:
    """
    Calculate percent rank: where current return ranks vs last N periods.
    Returns 0-100.
    """
    def pct_rank(x):
        if len(x) > 1 and not np.isnan(x[-1]):
            current = x[-1]
            previous = x[:-1]
            valid_prev = previous[~np.isnan(previous)]
            if len(valid_prev) > 0:
                return np.sum(current > valid_prev) / len(valid_prev) * 100
        return 50.0

    return returns.rolling(lookback).apply(pct_rank, raw=True)


def calculate_crsi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Connors RSI indicator.
    CRSI = (RSI(3) + StreakRSI(2) + PercentRank(100)) / 3
    """
    df = df.copy()

    # Component 1: RSI(3)
    df['rsi_3'] = calculate_rsi(df['close'], 3)

    # Component 2: StreakRSI(2)
    df['streak'] = calculate_streak(df['close'])
    df['streak_rsi'] = calculate_streak_rsi(df['streak'], 2)

    # Component 3: PercentRank(100)
    df['return'] = df['close'].pct_change()
    df['pct_rank'] = calculate_percent_rank(df['return'], 100)

    # CRSI = average of three components
    # Handle NaN by using 50 as neutral value for missing components
    df['crsi'] = (
        df['rsi_3'].fillna(50) +
        df['streak_rsi'].fillna(50) +
        df['pct_rank'].fillna(50)
    ) / 3

    return df


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def calculate_cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """
    Calculate Cohen's d effect size.
    d = (mean1 - mean2) / pooled_std

    Interpretation:
    |d| < 0.2: negligible
    0.2 <= |d| < 0.5: small
    0.5 <= |d| < 0.8: medium
    |d| >= 0.8: large
    """
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return np.nan

    var1 = np.var(group1, ddof=1)
    var2 = np.var(group2, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return np.nan

    d = (np.mean(group1) - np.mean(group2)) / pooled_std
    return d


def calculate_confidence_interval(data: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    """Calculate confidence interval for the mean."""
    if len(data) < 2:
        return (np.nan, np.nan)

    mean = np.mean(data)
    sem = stats.sem(data)

    # t-critical value for the given confidence level
    t_crit = stats.t.ppf((1 + confidence) / 2, len(data) - 1)

    margin = t_crit * sem
    return (mean - margin, mean + margin)


def test_threshold_horizon(
    df: pd.DataFrame,
    threshold: float,
    horizon: int,
    signal_type: str  # 'oversold' or 'overbought'
) -> Dict:
    """
    Test a single threshold/horizon combination.

    Parameters:
    -----------
    df : DataFrame with 'crsi' and 'close' columns
    threshold : CRSI threshold value
    horizon : Forward return horizon in bars
    signal_type : 'oversold' (CRSI < threshold) or 'overbought' (CRSI > threshold)

    Returns:
    --------
    Dict with all statistical test results
    """
    # Calculate forward returns
    fwd_ret = df['close'].shift(-horizon) / df['close'] - 1

    # Create mask for valid observations (both CRSI and forward return are available)
    valid_mask = ~df['crsi'].isna() & ~fwd_ret.isna()

    # Signal mask
    if signal_type == 'oversold':
        signal_mask = (df['crsi'] < threshold) & valid_mask
    else:  # overbought
        signal_mask = (df['crsi'] > threshold) & valid_mask

    # Baseline mask (non-signal periods)
    baseline_mask = ~signal_mask & valid_mask

    # Get return arrays
    signal_returns = fwd_ret[signal_mask].values * 100  # Convert to %
    baseline_returns = fwd_ret[baseline_mask].values * 100

    n_signal = len(signal_returns)
    n_baseline = len(baseline_returns)
    n_total = n_signal + n_baseline

    result = {
        'threshold': threshold,
        'horizon': horizon,
        'horizon_hours': horizon * 4,
        'signal_type': signal_type,
        'n_obs': n_signal,
        'pct_of_data': n_signal / n_total * 100 if n_total > 0 else 0,
        'n_baseline': n_baseline,
    }

    # Handle edge case: not enough observations
    if n_signal < 10:
        result.update({
            'mean_return': np.nan,
            'std_return': np.nan,
            't_stat_vs_zero': np.nan,
            'p_value_vs_zero': np.nan,
            't_stat_vs_baseline': np.nan,
            'p_value_vs_baseline': np.nan,
            'cohens_d': np.nan,
            'ci_lower': np.nan,
            'ci_upper': np.nan,
            'baseline_mean': np.mean(baseline_returns) if n_baseline > 0 else np.nan,
        })
        return result

    # Basic statistics
    mean_ret = np.mean(signal_returns)
    std_ret = np.std(signal_returns, ddof=1)
    baseline_mean = np.mean(baseline_returns) if n_baseline > 0 else 0

    # T-test vs zero
    t_stat_zero, p_value_zero = stats.ttest_1samp(signal_returns, 0)

    # T-test vs baseline (independent samples)
    if n_baseline >= 10:
        t_stat_base, p_value_base = stats.ttest_ind(signal_returns, baseline_returns)
        cohens_d = calculate_cohens_d(signal_returns, baseline_returns)
    else:
        t_stat_base, p_value_base = np.nan, np.nan
        cohens_d = np.nan

    # Confidence interval
    ci_lower, ci_upper = calculate_confidence_interval(signal_returns, 0.95)

    result.update({
        'mean_return': mean_ret,
        'std_return': std_ret,
        't_stat_vs_zero': t_stat_zero,
        'p_value_vs_zero': p_value_zero,
        't_stat_vs_baseline': t_stat_base,
        'p_value_vs_baseline': p_value_base,
        'cohens_d': cohens_d,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'baseline_mean': baseline_mean,
    })

    return result


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def run_comprehensive_analysis(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run comprehensive analysis across all threshold/horizon combinations.

    Returns:
    --------
    Tuple of (oversold_results_df, overbought_results_df)
    """
    # Calculate CRSI if not already done
    if 'crsi' not in df.columns:
        df = calculate_crsi(df)

    # Thresholds to test
    oversold_thresholds = [5, 10, 15, 20, 25, 30]
    overbought_thresholds = [95, 90, 85, 80, 75, 70]

    # Forward return horizons (in bars)
    horizons = [1, 2, 4, 8, 12]  # 4H, 8H, 16H, 32H, 48H

    oversold_results = []
    overbought_results = []

    # Test oversold thresholds
    for thresh in oversold_thresholds:
        for horizon in horizons:
            result = test_threshold_horizon(df, thresh, horizon, 'oversold')
            oversold_results.append(result)

    # Test overbought thresholds
    for thresh in overbought_thresholds:
        for horizon in horizons:
            result = test_threshold_horizon(df, thresh, horizon, 'overbought')
            overbought_results.append(result)

    return pd.DataFrame(oversold_results), pd.DataFrame(overbought_results)


def print_results_table(results_df: pd.DataFrame, signal_type: str):
    """Print formatted results table."""
    print(f"\n{'='*120}")
    if signal_type == 'oversold':
        print("OVERSOLD ANALYSIS: CRSI < Threshold")
        print("Hypothesis: Low CRSI predicts POSITIVE forward returns (mean reversion)")
    else:
        print("OVERBOUGHT ANALYSIS: CRSI > Threshold")
        print("Hypothesis: High CRSI predicts NEGATIVE forward returns (mean reversion)")
    print(f"{'='*120}")

    # Group by threshold
    thresholds = results_df['threshold'].unique()

    for thresh in thresholds:
        thresh_data = results_df[results_df['threshold'] == thresh]

        if signal_type == 'oversold':
            print(f"\n--- CRSI < {thresh} ---")
        else:
            print(f"\n--- CRSI > {thresh} ---")

        print(f"{'Horizon':<8} {'N':>6} {'%Data':>6} {'Mean%':>8} {'Std%':>8} "
              f"{'t(0)':>7} {'p(0)':>8} {'t(base)':>8} {'p(base)':>8} "
              f"{'Cohen d':>8} {'95% CI':>18}")
        print("-" * 110)

        for _, row in thresh_data.iterrows():
            if pd.isna(row['mean_return']):
                print(f"{row['horizon_hours']:>3}h    {row['n_obs']:>6} {row['pct_of_data']:>5.1f}%  "
                      f"{'N/A':>8} {'N/A':>8} {'N/A':>7} {'N/A':>8} {'N/A':>8} {'N/A':>8} "
                      f"{'N/A':>8} {'N/A':>18}")
            else:
                ci_str = f"[{row['ci_lower']:+.2f}, {row['ci_upper']:+.2f}]"

                # Significance markers
                sig_zero = "*" if row['p_value_vs_zero'] < 0.05 else ""
                sig_base = "*" if row['p_value_vs_baseline'] < 0.05 else ""

                print(f"{row['horizon_hours']:>3}h    {row['n_obs']:>6} {row['pct_of_data']:>5.1f}%  "
                      f"{row['mean_return']:>+7.3f} {row['std_return']:>8.3f} "
                      f"{row['t_stat_vs_zero']:>6.2f}{sig_zero:<1} {row['p_value_vs_zero']:>7.4f} "
                      f"{row['t_stat_vs_baseline']:>7.2f}{sig_base:<1} {row['p_value_vs_baseline']:>7.4f} "
                      f"{row['cohens_d']:>+7.3f} {ci_str:>18}")


def identify_significant_signals(oversold_df: pd.DataFrame, overbought_df: pd.DataFrame):
    """Identify and print statistically significant signals."""
    print(f"\n{'='*120}")
    print("STATISTICALLY SIGNIFICANT SIGNALS (p < 0.05)")
    print(f"{'='*120}")

    # Filter for significance
    sig_oversold = oversold_df[
        (oversold_df['p_value_vs_zero'] < 0.05) |
        (oversold_df['p_value_vs_baseline'] < 0.05)
    ].copy()

    sig_overbought = overbought_df[
        (overbought_df['p_value_vs_zero'] < 0.05) |
        (overbought_df['p_value_vs_baseline'] < 0.05)
    ].copy()

    print("\n--- OVERSOLD SIGNALS (CRSI < threshold) ---")
    if len(sig_oversold) > 0:
        print(f"{'Threshold':<12} {'Horizon':>8} {'Mean%':>10} {'p(0)':>10} {'p(base)':>10} {'Effect':>10}")
        print("-" * 65)
        for _, row in sig_oversold.iterrows():
            print(f"CRSI < {row['threshold']:<5} {row['horizon_hours']:>5}h   {row['mean_return']:>+9.3f} "
                  f"{row['p_value_vs_zero']:>10.4f} {row['p_value_vs_baseline']:>10.4f} {row['cohens_d']:>+9.3f}")
    else:
        print("No statistically significant oversold signals found.")

    print("\n--- OVERBOUGHT SIGNALS (CRSI > threshold) ---")
    if len(sig_overbought) > 0:
        print(f"{'Threshold':<12} {'Horizon':>8} {'Mean%':>10} {'p(0)':>10} {'p(base)':>10} {'Effect':>10}")
        print("-" * 65)
        for _, row in sig_overbought.iterrows():
            print(f"CRSI > {row['threshold']:<5} {row['horizon_hours']:>5}h   {row['mean_return']:>+9.3f} "
                  f"{row['p_value_vs_zero']:>10.4f} {row['p_value_vs_baseline']:>10.4f} {row['cohens_d']:>+9.3f}")
    else:
        print("No statistically significant overbought signals found.")

    return sig_oversold, sig_overbought


def identify_meaningful_effects(oversold_df: pd.DataFrame, overbought_df: pd.DataFrame):
    """Identify signals with meaningful effect sizes (|Cohen's d| > 0.1)."""
    print(f"\n{'='*120}")
    print("SIGNALS WITH MEANINGFUL EFFECT SIZE (|Cohen's d| > 0.1)")
    print(f"{'='*120}")

    # Filter for meaningful effect size
    eff_oversold = oversold_df[
        oversold_df['cohens_d'].abs() > 0.1
    ].copy()

    eff_overbought = overbought_df[
        overbought_df['cohens_d'].abs() > 0.1
    ].copy()

    print("\n--- OVERSOLD SIGNALS ---")
    if len(eff_oversold) > 0:
        eff_oversold_sorted = eff_oversold.sort_values('cohens_d', ascending=False)
        print(f"{'Threshold':<12} {'Horizon':>8} {'Mean%':>10} {'Cohen d':>10} {'p(base)':>10} {'Interpretation':>15}")
        print("-" * 75)
        for _, row in eff_oversold_sorted.iterrows():
            d = row['cohens_d']
            if abs(d) >= 0.8:
                interp = "LARGE"
            elif abs(d) >= 0.5:
                interp = "MEDIUM"
            elif abs(d) >= 0.2:
                interp = "SMALL"
            else:
                interp = "NEGLIGIBLE"
            print(f"CRSI < {row['threshold']:<5} {row['horizon_hours']:>5}h   {row['mean_return']:>+9.3f} "
                  f"{d:>+9.3f} {row['p_value_vs_baseline']:>10.4f} {interp:>15}")
    else:
        print("No oversold signals with meaningful effect size.")

    print("\n--- OVERBOUGHT SIGNALS ---")
    if len(eff_overbought) > 0:
        eff_overbought_sorted = eff_overbought.sort_values('cohens_d', ascending=True)
        print(f"{'Threshold':<12} {'Horizon':>8} {'Mean%':>10} {'Cohen d':>10} {'p(base)':>10} {'Interpretation':>15}")
        print("-" * 75)
        for _, row in eff_overbought_sorted.iterrows():
            d = row['cohens_d']
            if abs(d) >= 0.8:
                interp = "LARGE"
            elif abs(d) >= 0.5:
                interp = "MEDIUM"
            elif abs(d) >= 0.2:
                interp = "SMALL"
            else:
                interp = "NEGLIGIBLE"
            print(f"CRSI > {row['threshold']:<5} {row['horizon_hours']:>5}h   {row['mean_return']:>+9.3f} "
                  f"{d:>+9.3f} {row['p_value_vs_baseline']:>10.4f} {interp:>15}")
    else:
        print("No overbought signals with meaningful effect size.")

    return eff_oversold, eff_overbought


def print_summary(oversold_df: pd.DataFrame, overbought_df: pd.DataFrame):
    """Print comprehensive summary and conclusions."""
    print(f"\n{'='*120}")
    print("SUMMARY: CRSI PREDICTIVE POWER ANALYSIS")
    print(f"{'='*120}")

    # Calculate summary statistics
    valid_oversold = oversold_df[~oversold_df['mean_return'].isna()]
    valid_overbought = overbought_df[~overbought_df['mean_return'].isna()]

    # Check for momentum vs mean reversion
    # Mean reversion: low CRSI -> positive returns, high CRSI -> negative returns
    # Momentum: low CRSI -> negative returns, high CRSI -> positive returns

    oversold_avg_return = valid_oversold['mean_return'].mean()
    overbought_avg_return = valid_overbought['mean_return'].mean()

    print("\n1. AVERAGE FORWARD RETURNS BY SIGNAL TYPE:")
    print(f"   - Oversold (CRSI < threshold):  {oversold_avg_return:+.4f}%")
    print(f"   - Overbought (CRSI > threshold): {overbought_avg_return:+.4f}%")

    # Determine signal type
    print("\n2. PREDICTIVE PATTERN:")
    if oversold_avg_return > 0 and overbought_avg_return < 0:
        print("   CRSI exhibits MEAN REVERSION behavior:")
        print("   - Low CRSI (oversold) predicts POSITIVE future returns")
        print("   - High CRSI (overbought) predicts NEGATIVE future returns")
        pattern = "MEAN_REVERSION"
    elif oversold_avg_return < 0 and overbought_avg_return > 0:
        print("   CRSI exhibits MOMENTUM behavior:")
        print("   - Low CRSI (oversold) predicts NEGATIVE future returns (continuation)")
        print("   - High CRSI (overbought) predicts POSITIVE future returns (continuation)")
        pattern = "MOMENTUM"
    elif oversold_avg_return > 0 and overbought_avg_return > 0:
        print("   CRSI shows ASYMMETRIC behavior:")
        print("   - Both oversold and overbought predict POSITIVE returns")
        print("   - This suggests general bullish bias in the data")
        pattern = "ASYMMETRIC_BULLISH"
    elif oversold_avg_return < 0 and overbought_avg_return < 0:
        print("   CRSI shows ASYMMETRIC behavior:")
        print("   - Both oversold and overbought predict NEGATIVE returns")
        print("   - This suggests general bearish bias in the data")
        pattern = "ASYMMETRIC_BEARISH"
    else:
        print("   CRSI shows NO CLEAR PATTERN")
        pattern = "NONE"

    # Statistical significance summary
    sig_oversold = valid_oversold[valid_oversold['p_value_vs_baseline'] < 0.05]
    sig_overbought = valid_overbought[valid_overbought['p_value_vs_baseline'] < 0.05]

    print("\n3. STATISTICAL SIGNIFICANCE (p < 0.05 vs baseline):")
    print(f"   - Oversold:   {len(sig_oversold):>3} / {len(valid_oversold):>3} "
          f"combinations significant ({len(sig_oversold)/len(valid_oversold)*100:.1f}%)")
    print(f"   - Overbought: {len(sig_overbought):>3} / {len(valid_overbought):>3} "
          f"combinations significant ({len(sig_overbought)/len(valid_overbought)*100:.1f}%)")

    # Effect size summary
    eff_oversold = valid_oversold[valid_oversold['cohens_d'].abs() > 0.1]
    eff_overbought = valid_overbought[valid_overbought['cohens_d'].abs() > 0.1]

    print("\n4. MEANINGFUL EFFECT SIZES (|Cohen's d| > 0.1):")
    print(f"   - Oversold:   {len(eff_oversold):>3} / {len(valid_oversold):>3} "
          f"combinations have meaningful effect ({len(eff_oversold)/len(valid_oversold)*100:.1f}%)")
    print(f"   - Overbought: {len(eff_overbought):>3} / {len(valid_overbought):>3} "
          f"combinations have meaningful effect ({len(eff_overbought)/len(valid_overbought)*100:.1f}%)")

    # Find strongest signals
    print("\n5. STRONGEST SIGNALS:")

    # Best oversold (highest mean return with significance)
    best_oversold = valid_oversold[valid_oversold['p_value_vs_baseline'] < 0.05]
    if len(best_oversold) > 0:
        best_os = best_oversold.loc[best_oversold['mean_return'].idxmax()]
        print(f"   - Best Oversold:   CRSI < {best_os['threshold']:.0f}, "
              f"Horizon: {best_os['horizon_hours']:.0f}h, "
              f"Return: {best_os['mean_return']:+.3f}%, "
              f"p-value: {best_os['p_value_vs_baseline']:.4f}, "
              f"Cohen's d: {best_os['cohens_d']:+.3f}")
    else:
        print("   - Best Oversold:   No statistically significant signals")

    # Best overbought (most negative mean return with significance - for mean reversion)
    best_overbought = valid_overbought[valid_overbought['p_value_vs_baseline'] < 0.05]
    if len(best_overbought) > 0:
        best_ob = best_overbought.loc[best_overbought['mean_return'].idxmin()]
        print(f"   - Best Overbought: CRSI > {best_ob['threshold']:.0f}, "
              f"Horizon: {best_ob['horizon_hours']:.0f}h, "
              f"Return: {best_ob['mean_return']:+.3f}%, "
              f"p-value: {best_ob['p_value_vs_baseline']:.4f}, "
              f"Cohen's d: {best_ob['cohens_d']:+.3f}")
    else:
        print("   - Best Overbought: No statistically significant signals")

    # Final verdict
    print("\n" + "="*120)
    print("FINAL VERDICT")
    print("="*120)

    total_sig = len(sig_oversold) + len(sig_overbought)
    total_tests = len(valid_oversold) + len(valid_overbought)

    if total_sig > 0:
        if pattern == "MEAN_REVERSION":
            print("\nCONCLUSION: CRSI demonstrates MEAN REVERSION predictive power.")
            print("  - When CRSI is extremely low, prices tend to rise.")
            print("  - When CRSI is extremely high, prices tend to fall.")
            print(f"  - {total_sig}/{total_tests} ({total_sig/total_tests*100:.1f}%) threshold/horizon "
                  f"combinations are statistically significant.")
        elif pattern == "MOMENTUM":
            print("\nCONCLUSION: CRSI demonstrates MOMENTUM predictive power.")
            print("  - Extreme CRSI values predict continuation of the trend.")
            print(f"  - {total_sig}/{total_tests} ({total_sig/total_tests*100:.1f}%) threshold/horizon "
                  f"combinations are statistically significant.")
        else:
            print(f"\nCONCLUSION: CRSI shows {pattern} behavior.")
            print(f"  - {total_sig}/{total_tests} ({total_sig/total_tests*100:.1f}%) threshold/horizon "
                  f"combinations are statistically significant.")
    else:
        print("\nCONCLUSION: NO STATISTICALLY SIGNIFICANT PREDICTIVE POWER DETECTED.")
        print("  - CRSI does not reliably predict forward returns at the tested thresholds.")
        print("  - Consider testing different parameters or using as confirmation only.")

    # Practical recommendations
    print("\n" + "-"*120)
    print("PRACTICAL RECOMMENDATIONS:")
    if len(sig_oversold) > 0:
        best_os = sig_oversold.loc[sig_oversold['mean_return'].idxmax()]
        print(f"  - For LONG entries: Consider CRSI < {best_os['threshold']:.0f} with {best_os['horizon_hours']:.0f}h holding period")
    if len(sig_overbought) > 0:
        best_ob = sig_overbought.loc[sig_overbought['mean_return'].idxmin()]
        print(f"  - For SHORT entries: Consider CRSI > {best_ob['threshold']:.0f} with {best_ob['horizon_hours']:.0f}h holding period")

    print("-"*120)

    return pattern


def main():
    """Main entry point."""
    print("="*120)
    print("PHASE 1: CRSI RAW PREDICTIVE EDGE ANALYSIS")
    print("="*120)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nObjective: Test whether raw CRSI indicator has genuine predictive power")
    print("across multiple thresholds and time horizons.\n")

    # Load data
    data_path = Path(r"D:\projects\CRSI\data\BTCUSDT_4h.csv")
    print(f"Loading data from: {data_path}")

    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('timestamp', inplace=True)
    df = df[['open', 'high', 'low', 'close']].copy()

    print(f"Data loaded: {len(df)} bars")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")

    # Calculate CRSI
    print("\nCalculating CRSI indicator...")
    df = calculate_crsi(df)

    # Show CRSI distribution
    crsi_valid = df['crsi'].dropna()
    print(f"\nCRSI Distribution:")
    print(f"  - Min:    {crsi_valid.min():.2f}")
    print(f"  - 5%:     {crsi_valid.quantile(0.05):.2f}")
    print(f"  - 25%:    {crsi_valid.quantile(0.25):.2f}")
    print(f"  - Median: {crsi_valid.median():.2f}")
    print(f"  - 75%:    {crsi_valid.quantile(0.75):.2f}")
    print(f"  - 95%:    {crsi_valid.quantile(0.95):.2f}")
    print(f"  - Max:    {crsi_valid.max():.2f}")

    # Run comprehensive analysis
    print("\n" + "="*120)
    print("RUNNING STATISTICAL TESTS")
    print("="*120)
    print("\nThresholds tested:")
    print("  - Oversold:   CRSI < {5, 10, 15, 20, 25, 30}")
    print("  - Overbought: CRSI > {95, 90, 85, 80, 75, 70}")
    print("\nHorizons tested: 1, 2, 4, 8, 12 bars (4H, 8H, 16H, 32H, 48H)")

    oversold_results, overbought_results = run_comprehensive_analysis(df)

    # Print detailed tables
    print_results_table(oversold_results, 'oversold')
    print_results_table(overbought_results, 'overbought')

    # Identify significant signals
    sig_oversold, sig_overbought = identify_significant_signals(oversold_results, overbought_results)

    # Identify meaningful effects
    eff_oversold, eff_overbought = identify_meaningful_effects(oversold_results, overbought_results)

    # Print summary and conclusions
    pattern = print_summary(oversold_results, overbought_results)

    print("\n" + "="*120)
    print("END OF ANALYSIS")
    print("="*120)


if __name__ == '__main__':
    main()
