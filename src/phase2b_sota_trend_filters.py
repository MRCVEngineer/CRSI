"""
Phase 2B: SOTA Trend Filter Edge Analysis
================================================================================
Test state-of-the-art trend detection methods for trading edge:

1. Hidden Markov Model (HMM) - Regime detection (bull/bear/neutral)
2. Hurst Exponent - Trend persistence measurement
3. Linear Regression R² - Trend quality/significance filter
4. KAMA (Kaufman Adaptive MA) - Adaptive trend filter

Compare against baseline EMA(200) from Phase 2.
================================================================================
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from data import load_data
from strategy import calculate_indicators

project_root = Path(__file__).parent.parent


def calculate_hurst_exponent(series: pd.Series, max_lag: int = 100) -> float:
    """
    Calculate Hurst Exponent using Rescaled Range (R/S) analysis.

    H < 0.5: Mean-reverting
    H = 0.5: Random walk
    H > 0.5: Trending/persistent
    """
    n = len(series)
    if n < max_lag:
        return 0.5

    lags = range(10, min(max_lag, n // 4))
    rs_values = []

    for lag in lags:
        rs_list = []
        for start in range(0, n - lag, lag):
            segment = series.iloc[start:start + lag].values
            if len(segment) < lag:
                continue
            mean = np.mean(segment)
            cumdev = np.cumsum(segment - mean)
            r = np.max(cumdev) - np.min(cumdev)
            s = np.std(segment, ddof=1)
            if s > 0:
                rs_list.append(r / s)
        if rs_list:
            rs_values.append((np.log(lag), np.log(np.mean(rs_list))))

    if len(rs_values) < 3:
        return 0.5

    x = np.array([v[0] for v in rs_values])
    y = np.array([v[1] for v in rs_values])
    slope, _, _, _, _ = stats.linregress(x, y)

    return np.clip(slope, 0, 1)


def calculate_rolling_hurst(df: pd.DataFrame, window: int = 100) -> pd.Series:
    """Calculate rolling Hurst exponent on returns."""
    returns = df['close'].pct_change().dropna()
    hurst_values = pd.Series(index=df.index, dtype=float)

    for i in range(window, len(returns)):
        segment = returns.iloc[i-window:i]
        h = calculate_hurst_exponent(segment, max_lag=50)
        hurst_values.iloc[i] = h

    return hurst_values


def calculate_rolling_r_squared(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Calculate rolling R² from linear regression.
    High R² = strong linear trend, Low R² = no trend (good for mean reversion)
    """
    r_squared = pd.Series(index=df.index, dtype=float)

    for i in range(window, len(df)):
        y = df['close'].iloc[i-window:i].values
        x = np.arange(window)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        r_squared.iloc[i] = r_value ** 2

    return r_squared


def calculate_lr_slope_normalized(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Calculate normalized linear regression slope (slope / price for comparability)."""
    lr_slope = pd.Series(index=df.index, dtype=float)

    for i in range(window, len(df)):
        y = df['close'].iloc[i-window:i].values
        x = np.arange(window)
        slope, _, _, _, _ = stats.linregress(x, y)
        lr_slope.iloc[i] = slope / df['close'].iloc[i] * 100  # Normalized to %

    return lr_slope


def calculate_kama(df: pd.DataFrame, period: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """
    Kaufman Adaptive Moving Average (KAMA).
    Adapts smoothing based on Efficiency Ratio (ER).
    """
    close = df['close']
    kama = pd.Series(index=df.index, dtype=float)

    # Efficiency Ratio = Direction / Volatility
    direction = abs(close - close.shift(period))
    volatility = close.diff().abs().rolling(period).sum()
    er = direction / volatility.replace(0, np.nan)

    # Smoothing constants
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    # Initialize KAMA with SMA
    kama.iloc[period-1] = close.iloc[:period].mean()

    for i in range(period, len(close)):
        if pd.notna(sc.iloc[i]) and pd.notna(kama.iloc[i-1]):
            kama.iloc[i] = kama.iloc[i-1] + sc.iloc[i] * (close.iloc[i] - kama.iloc[i-1])
        else:
            kama.iloc[i] = kama.iloc[i-1] if pd.notna(kama.iloc[i-1]) else close.iloc[i]

    return kama


def fit_hmm_regimes(df: pd.DataFrame, n_states: int = 3) -> pd.Series:
    """
    Fit Hidden Markov Model to detect market regimes.
    Returns regime labels (0, 1, 2) corresponding to different market states.

    Note: Requires hmmlearn. Falls back to simple regime detection if not available.
    """
    try:
        from hmmlearn import hmm

        # Features: returns and volatility
        returns = df['close'].pct_change().dropna()
        volatility = returns.rolling(20).std()

        # Prepare features
        features = pd.DataFrame({
            'returns': returns,
            'volatility': volatility
        }).dropna()

        X = features.values.reshape(-1, 2)

        # Fit HMM
        model = hmm.GaussianHMM(n_components=n_states, covariance_type="full",
                                n_iter=100, random_state=42)
        model.fit(X)

        # Predict states
        states = model.predict(X)

        # Create series with proper index
        regime = pd.Series(index=df.index, dtype=float)
        regime.loc[features.index] = states

        # Label regimes by mean return (0=bear, 1=neutral, 2=bull)
        state_returns = {}
        for s in range(n_states):
            mask = states == s
            state_returns[s] = features['returns'].values[mask].mean()

        # Sort states by return
        sorted_states = sorted(state_returns.keys(), key=lambda x: state_returns[x])
        state_map = {sorted_states[i]: i for i in range(n_states)}

        regime = regime.map(state_map)

        return regime

    except ImportError:
        print("hmmlearn not installed. Using simple volatility-based regime detection.")
        return simple_regime_detection(df)


def simple_regime_detection(df: pd.DataFrame) -> pd.Series:
    """
    Simple regime detection based on returns and volatility.
    0 = Bear (negative returns + high vol)
    1 = Neutral (low volatility)
    2 = Bull (positive returns + trend)
    """
    returns_20 = df['close'].pct_change(20)
    vol_20 = df['close'].pct_change().rolling(20).std()
    vol_median = vol_20.rolling(100).median()

    regime = pd.Series(1, index=df.index)  # Default neutral

    # Bull: positive 20-bar return and price > EMA50
    ema_50 = df['close'].ewm(span=50, adjust=False).mean()
    bull_mask = (returns_20 > 0.02) & (df['close'] > ema_50)
    regime[bull_mask] = 2

    # Bear: negative 20-bar return and price < EMA50
    bear_mask = (returns_20 < -0.02) & (df['close'] < ema_50)
    regime[bear_mask] = 0

    return regime


def test_sota_filter_edge(df: pd.DataFrame, filter_name: str, bullish_mask: pd.Series,
                           horizons: list = [1, 2, 4, 8, 12]) -> pd.DataFrame:
    """Test edge of a SOTA filter across multiple horizons."""
    results = []

    for h in horizons:
        fwd_col = f'fwd_ret_{h}'
        df[fwd_col] = (df['close'].shift(-h) / df['close'] - 1) * 100

        valid = df[~df[fwd_col].isna() & bullish_mask.notna()].copy()
        valid_mask = bullish_mask.loc[valid.index]

        bull_returns = valid.loc[valid_mask == True, fwd_col]
        bear_returns = valid.loc[valid_mask == False, fwd_col]

        if len(bull_returns) < 30 or len(bear_returns) < 30:
            continue

        t_stat, p_val = stats.ttest_ind(bull_returns, bear_returns)

        pooled_std = np.sqrt((bull_returns.std()**2 + bear_returns.std()**2) / 2)
        cohens_d = (bull_returns.mean() - bear_returns.mean()) / pooled_std if pooled_std > 0 else 0

        results.append({
            'filter': filter_name,
            'horizon_bars': h,
            'horizon_hours': h * 4,
            'n_bull': len(bull_returns),
            'n_bear': len(bear_returns),
            'bull_mean': bull_returns.mean(),
            'bear_mean': bear_returns.mean(),
            'edge': bull_returns.mean() - bear_returns.mean(),
            't_stat': t_stat,
            'p_value': p_val,
            'cohens_d': cohens_d,
            'significant': p_val < 0.05
        })

    return pd.DataFrame(results)


def main():
    print("=" * 100)
    print("PHASE 2B: SOTA TREND FILTER EDGE ANALYSIS")
    print("=" * 100)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nTesting state-of-the-art trend detection methods:")
    print("1. Hurst Exponent (H > 0.5 = trending)")
    print("2. R-Squared Filter (R² < 0.2 = no trend, good for mean reversion)")
    print("3. KAMA (Kaufman Adaptive MA)")
    print("4. HMM Regime Detection (if hmmlearn available)")
    print("5. Combined R² + Slope filter")

    # Load data
    print("\n" + "=" * 100)
    print("Loading BTC 4H data...")
    df = load_data('btc')
    df = calculate_indicators(df)
    print(f"Loaded {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    # Calculate SOTA indicators
    print("\nCalculating SOTA trend indicators...")

    # 1. Hurst Exponent (rolling)
    print("  - Hurst Exponent (window=100)...")
    df['hurst'] = calculate_rolling_hurst(df, window=100)

    # 2. R-Squared
    print("  - R-Squared (window=20)...")
    df['r_squared_20'] = calculate_rolling_r_squared(df, window=20)
    df['r_squared_50'] = calculate_rolling_r_squared(df, window=50)

    # 3. LR Slope
    print("  - LR Slope normalized...")
    df['lr_slope_20'] = calculate_lr_slope_normalized(df, window=20)
    df['lr_slope_50'] = calculate_lr_slope_normalized(df, window=50)

    # 4. KAMA
    print("  - KAMA(10,2,30)...")
    df['kama'] = calculate_kama(df, period=10, fast=2, slow=30)

    # 5. HMM Regimes
    print("  - HMM Regime Detection...")
    df['hmm_regime'] = fit_hmm_regimes(df, n_states=3)

    # 6. Baseline EMA(200)
    df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()

    print("Done.\n")

    # Define filters to test
    filters = {
        # Baseline
        'EMA(200)': df['close'] > df['ema_200'],

        # SOTA filters
        'Hurst > 0.5 (Trending)': df['hurst'] > 0.5,
        'Hurst < 0.5 (Mean-Rev)': df['hurst'] < 0.5,
        'R² < 0.2 (No Trend)': df['r_squared_20'] < 0.2,
        'R² > 0.4 (Strong Trend)': df['r_squared_20'] > 0.4,
        'R²(50) < 0.1': df['r_squared_50'] < 0.1,
        'LR Slope > 0': df['lr_slope_20'] > 0,
        'Price > KAMA': df['close'] > df['kama'],
        'HMM Bull (2)': df['hmm_regime'] == 2,
        'HMM Bear (0)': df['hmm_regime'] == 0,
        'HMM Neutral (1)': df['hmm_regime'] == 1,

        # Combined filters
        'EMA(200) + R²<0.3': (df['close'] > df['ema_200']) & (df['r_squared_20'] < 0.3),
        'EMA(200) + Hurst<0.5': (df['close'] > df['ema_200']) & (df['hurst'] < 0.5),
        'Uptrend + Low R²': (df['lr_slope_20'] > 0) & (df['r_squared_20'] < 0.3),
    }

    # Test each filter
    print("=" * 100)
    print("TESTING SOTA FILTERS FOR EDGE")
    print("=" * 100)

    all_results = []

    for filter_name, bullish_mask in filters.items():
        results = test_sota_filter_edge(df, filter_name, bullish_mask)
        if not results.empty:
            all_results.append(results)

    if not all_results:
        print("No results generated!")
        return

    combined = pd.concat(all_results, ignore_index=True)

    # Summary table at 16h horizon (4 bars)
    print("\n" + "=" * 100)
    print("COMPARISON TABLE: ALL FILTERS (16-hour horizon)")
    print("=" * 100)

    h4_results = combined[combined['horizon_bars'] == 4].copy()
    h4_results = h4_results.sort_values('edge', ascending=False)

    print(f"\n{'Filter':<30} {'Bull%':>10} {'Bear%':>10} {'Edge%':>10} {'T-stat':>10} {'P-value':>12} {'Sig?':>6}")
    print("-" * 95)

    for _, row in h4_results.iterrows():
        sig = "***" if row['p_value'] < 0.01 else ("**" if row['p_value'] < 0.05 else ("*" if row['p_value'] < 0.1 else ""))
        print(f"{row['filter']:<30} {row['bull_mean']:>+9.4f}% {row['bear_mean']:>+9.4f}% "
              f"{row['edge']:>+9.4f}% {row['t_stat']:>10.2f} {row['p_value']:>12.6f} {sig:>6}")

    # Ranking by average edge across horizons
    print("\n" + "=" * 100)
    print("FILTER RANKING BY AVERAGE EDGE (across all horizons)")
    print("=" * 100)

    ranking = combined.groupby('filter').agg({
        'edge': 'mean',
        'cohens_d': 'mean',
        'p_value': 'mean',
        'significant': 'sum'
    }).sort_values('edge', ascending=False)

    print(f"\n{'Rank':<6} {'Filter':<30} {'Avg Edge%':>12} {'Avg Cohen d':>12} {'Sig Count':>10}")
    print("-" * 75)

    for i, (filter_name, row) in enumerate(ranking.iterrows(), 1):
        print(f"{i:<6} {filter_name:<30} {row['edge']:>+11.4f}% {row['cohens_d']:>+11.4f} {int(row['significant']):>6}/5")

    # Detailed results for top filters
    print("\n" + "=" * 100)
    print("DETAILED RESULTS: TOP 5 FILTERS")
    print("=" * 100)

    top_filters = ranking.head(5).index.tolist()

    for filter_name in top_filters:
        filter_results = combined[combined['filter'] == filter_name]
        print(f"\n--- {filter_name} ---")
        print(f"{'Horizon':<10} {'N Bull':>10} {'N Bear':>10} {'Bull%':>12} {'Bear%':>12} {'Edge%':>10} {'P-value':>12}")
        print("-" * 85)

        for _, row in filter_results.iterrows():
            print(f"{row['horizon_hours']}h{'':<6} {row['n_bull']:>10} {row['n_bear']:>10} "
                  f"{row['bull_mean']:>+11.4f}% {row['bear_mean']:>+11.4f}% "
                  f"{row['edge']:>+9.4f}% {row['p_value']:>12.6f}")

    # Key findings for CRSI integration
    print("\n" + "=" * 100)
    print("KEY FINDINGS FOR CRSI INTEGRATION")
    print("=" * 100)

    # Find best filter for mean reversion (we want LOW trend for CRSI to work)
    mean_rev_filters = ['R² < 0.2 (No Trend)', 'Hurst < 0.5 (Mean-Rev)', 'R²(50) < 0.1',
                        'EMA(200) + R²<0.3', 'EMA(200) + Hurst<0.5']

    print("\n1. BEST FILTERS FOR MEAN REVERSION (CRSI strategy):")
    for f in mean_rev_filters:
        if f in ranking.index:
            row = ranking.loc[f]
            sig_count = int(row['significant'])
            print(f"   - {f}: Avg Edge {row['edge']:+.4f}%, Sig {sig_count}/5")

    print("\n2. COMPARISON: SOTA vs BASELINE EMA(200):")
    if 'EMA(200)' in ranking.index:
        baseline_edge = ranking.loc['EMA(200)', 'edge']
        print(f"   Baseline EMA(200): {baseline_edge:+.4f}%")

        for f in ['EMA(200) + R²<0.3', 'EMA(200) + Hurst<0.5', 'Uptrend + Low R²']:
            if f in ranking.index:
                improvement = ranking.loc[f, 'edge'] - baseline_edge
                print(f"   {f}: {ranking.loc[f, 'edge']:+.4f}% ({improvement:+.4f}% vs baseline)")

    print("\n3. HMM REGIME ANALYSIS:")
    for regime in ['HMM Bull (2)', 'HMM Neutral (1)', 'HMM Bear (0)']:
        if regime in ranking.index:
            row = ranking.loc[regime]
            print(f"   {regime}: Avg Edge {row['edge']:+.4f}%")

    print("\n4. RECOMMENDATION FOR CRSI:")
    print("   Based on the analysis, the optimal trend filter combination for CRSI is:")

    # Find best combined filter
    combined_filters = [f for f in ranking.index if '+' in f or 'Combined' in f]
    if combined_filters:
        best_combined = ranking.loc[combined_filters].sort_values('edge', ascending=False).index[0]
        print(f"   >>> {best_combined}")
        print(f"   >>> Edge: {ranking.loc[best_combined, 'edge']:+.4f}%")

    print("\n" + "=" * 100)
    print("END OF PHASE 2B SOTA TREND FILTER ANALYSIS")
    print("=" * 100)


if __name__ == '__main__':
    main()
