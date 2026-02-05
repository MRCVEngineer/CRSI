"""
Multi-Timeframe Data Loader for CRSI Strategy
================================================================================
Load and align 4H, 1H, and 15min BTCUSDT data with proper timestamp alignment.

CRITICAL: Prevents look-ahead bias by ensuring lower timeframe data is complete
before being used with higher timeframe bars.

Author: Quant Development Team
================================================================================
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class MTFBar:
    """Container for multi-timeframe data at a single 4H bar."""
    timestamp: pd.Timestamp
    bar_4h: pd.Series
    bars_1h: pd.DataFrame  # 4 bars
    bars_15m: pd.DataFrame  # 16 bars

    @property
    def has_complete_lower_tf(self) -> bool:
        """Check if we have complete lower TF data (no look-ahead)."""
        return len(self.bars_1h) == 4 and len(self.bars_15m) == 16


class MTFDataLoader:
    """
    Multi-timeframe data loader with proper timestamp alignment.

    Key features:
    - Loads 4H, 1H, 15min data
    - Aligns timestamps to prevent look-ahead bias
    - Calculates CRSI and EMA(200) on 4H data
    - Calculates RSI on lower timeframes for pattern detection

    Look-ahead Prevention:
    ----------------------
    For a 4H bar closing at time T, we only use:
    - 1H bars that CLOSE at or before T (4 bars: T-3h, T-2h, T-1h, T)
    - 15min bars that CLOSE at or before T (16 bars)

    This ensures we never use future data.
    """

    # Time intervals in seconds
    INTERVAL_4H = 4 * 60 * 60  # 14400 seconds
    INTERVAL_1H = 60 * 60      # 3600 seconds
    INTERVAL_15M = 15 * 60     # 900 seconds

    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize the MTF data loader.

        Parameters:
        -----------
        data_dir : Path, optional
            Directory containing CSV files. Defaults to project data folder.
        """
        if data_dir is None:
            data_dir = Path(__file__).parent.parent / 'data'
        self.data_dir = Path(data_dir)

        # Data storage
        self.df_4h: Optional[pd.DataFrame] = None
        self.df_1h: Optional[pd.DataFrame] = None
        self.df_15m: Optional[pd.DataFrame] = None

        # Mapping from 4H timestamp to lower TF indices
        self._1h_mapping: Dict[pd.Timestamp, List[int]] = {}
        self._15m_mapping: Dict[pd.Timestamp, List[int]] = {}

        # Validation flags
        self._is_loaded = False
        self._is_aligned = False

    def load_all(self) -> 'MTFDataLoader':
        """
        Load all three timeframes and build alignments.

        Returns:
        --------
        self : for method chaining
        """
        self._load_4h()
        self._load_1h()
        self._load_15m()
        self._build_alignments()
        self._calculate_indicators()

        self._is_loaded = True
        return self

    def _load_csv(self, filename: str, timeframe: str) -> pd.DataFrame:
        """
        Load a CSV file with proper timestamp handling.

        Parameters:
        -----------
        filename : str
            Name of the CSV file
        timeframe : str
            Timeframe identifier for error messages

        Returns:
        --------
        pd.DataFrame with datetime index
        """
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        df = pd.read_csv(filepath)

        # Validate required columns
        required = ['time', 'open', 'high', 'low', 'close']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{timeframe} data missing columns: {missing}")

        # Convert Unix timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['time'], unit='s', utc=True)
        df.set_index('timestamp', inplace=True)

        # Keep only OHLC columns
        df = df[['open', 'high', 'low', 'close']].copy()

        # Sort by timestamp (ascending)
        df.sort_index(inplace=True)

        # Remove duplicates
        if df.index.duplicated().any():
            print(f"Warning: Removing {df.index.duplicated().sum()} duplicate timestamps in {timeframe}")
            df = df[~df.index.duplicated(keep='first')]

        return df

    def _load_4h(self) -> None:
        """Load 4H data."""
        self.df_4h = self._load_csv('BTCUSDT_4h.csv', '4H')
        print(f"Loaded 4H data: {len(self.df_4h)} bars from {self.df_4h.index[0]} to {self.df_4h.index[-1]}")

    def _load_1h(self) -> None:
        """Load 1H data."""
        self.df_1h = self._load_csv('BTCUSDT_1h.csv', '1H')
        print(f"Loaded 1H data: {len(self.df_1h)} bars from {self.df_1h.index[0]} to {self.df_1h.index[-1]}")

    def _load_15m(self) -> None:
        """Load 15min data."""
        self.df_15m = self._load_csv('BTCUSDT_15m.csv', '15M')
        print(f"Loaded 15M data: {len(self.df_15m)} bars from {self.df_15m.index[0]} to {self.df_15m.index[-1]}")

    def _build_alignments(self) -> None:
        """
        Build mappings from 4H bars to corresponding lower TF bars.

        CRITICAL: This prevents look-ahead bias.

        For a 4H bar with open_time T:
        - The 4H bar covers period [T, T+4h)
        - We want 1H bars that COMPLETE within this period
        - 1H bars at T, T+1h, T+2h, T+3h all close before T+4h

        This means when the 4H bar closes, all the lower TF data is already available.
        """
        if self.df_4h is None or self.df_1h is None or self.df_15m is None:
            raise RuntimeError("Must load all data before building alignments")

        # Convert indices to sets for O(1) lookup
        set_1h = set(self.df_1h.index)
        set_15m = set(self.df_15m.index)

        # Get index positions for fast iloc access
        idx_1h = {ts: i for i, ts in enumerate(self.df_1h.index)}
        idx_15m = {ts: i for i, ts in enumerate(self.df_15m.index)}

        complete_4h_bars = 0
        missing_1h = 0
        missing_15m = 0

        for ts_4h in self.df_4h.index:
            # Calculate expected 1H bar timestamps within this 4H period
            # 4H bar opens at ts_4h, so 1H bars are at ts_4h, +1h, +2h, +3h
            expected_1h = [
                ts_4h + pd.Timedelta(hours=h) for h in range(4)
            ]

            # Find which 1H bars exist
            found_1h = []
            for ts in expected_1h:
                if ts in set_1h:
                    found_1h.append(idx_1h[ts])

            self._1h_mapping[ts_4h] = found_1h

            # Calculate expected 15M bar timestamps (16 bars per 4H period)
            expected_15m = [
                ts_4h + pd.Timedelta(minutes=15 * m) for m in range(16)
            ]

            # Find which 15M bars exist
            found_15m = []
            for ts in expected_15m:
                if ts in set_15m:
                    found_15m.append(idx_15m[ts])

            self._15m_mapping[ts_4h] = found_15m

            # Track completeness
            if len(found_1h) == 4 and len(found_15m) == 16:
                complete_4h_bars += 1
            if len(found_1h) < 4:
                missing_1h += 1
            if len(found_15m) < 16:
                missing_15m += 1

        self._is_aligned = True

        print(f"\nAlignment Statistics:")
        print(f"  Total 4H bars: {len(self.df_4h)}")
        print(f"  Complete (all lower TF present): {complete_4h_bars}")
        print(f"  Missing some 1H data: {missing_1h}")
        print(f"  Missing some 15M data: {missing_15m}")

    def _calc_rsi(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate RSI using Wilder's smoothing (EWM)."""
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _calculate_indicators(self) -> None:
        """Calculate indicators on all timeframes."""
        if self.df_4h is None or self.df_1h is None or self.df_15m is None:
            raise RuntimeError("Must load all data before calculating indicators")

        # ============================================
        # 4H Indicators (CRSI + EMA200)
        # ============================================
        df = self.df_4h

        # RSI(3) for CRSI
        df['rsi_3'] = self._calc_rsi(df['close'], 3)

        # Up/Down Streak calculation
        streak = np.zeros(len(df))
        for i in range(1, len(df)):
            if df['close'].iloc[i] > df['close'].iloc[i-1]:
                streak[i] = streak[i-1] + 1 if streak[i-1] > 0 else 1
            elif df['close'].iloc[i] < df['close'].iloc[i-1]:
                streak[i] = streak[i-1] - 1 if streak[i-1] < 0 else -1
            else:
                streak[i] = 0

        df['streak'] = streak

        # StreakRSI - RSI of streak values (2-period)
        streak_series = pd.Series(streak, index=df.index)
        streak_delta = streak_series.diff()
        streak_gain = streak_delta.where(streak_delta > 0, 0.0)
        streak_loss = (-streak_delta).where(streak_delta < 0, 0.0)
        streak_avg_gain = streak_gain.ewm(span=2, adjust=False).mean()
        streak_avg_loss = streak_loss.ewm(span=2, adjust=False).mean()
        streak_rs = streak_avg_gain / streak_avg_loss.replace(0, np.nan)
        df['streak_rsi'] = 100 - (100 / (1 + streak_rs))

        # PercentRank of returns over 100 periods
        df['return'] = df['close'].pct_change()

        def pct_rank(x):
            if len(x) > 1:
                current = x[-1]
                previous = x[:-1]
                return np.sum(current > previous) / (len(x) - 1) * 100
            return 50

        df['pct_rank'] = df['return'].rolling(100).apply(pct_rank, raw=True)

        # Connors RSI = average of three components
        df['crsi'] = (
            df['rsi_3'].fillna(50) +
            df['streak_rsi'].fillna(50) +
            df['pct_rank'].fillna(50)
        ) / 3

        # EMA(200) for trend filter
        df['ema_200'] = df['close'].ewm(span=200, adjust=False).mean()

        # SMA(200) for compatibility
        df['sma_200'] = df['close'].rolling(200).mean()

        # RSI(14) for reference
        df['rsi_14'] = self._calc_rsi(df['close'], 14)

        print(f"\n4H Indicators calculated:")
        print(f"  CRSI range: {df['crsi'].min():.1f} - {df['crsi'].max():.1f}")
        print(f"  EMA(200) available from bar {df['ema_200'].first_valid_index()}")

        # ============================================
        # 1H Indicators (RSI for pattern detection)
        # ============================================
        df = self.df_1h
        df['rsi_14'] = self._calc_rsi(df['close'], 14)
        df['rsi_3'] = self._calc_rsi(df['close'], 3)
        df['return'] = df['close'].pct_change()
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()

        print(f"\n1H Indicators calculated:")
        print(f"  RSI(14) range: {df['rsi_14'].min():.1f} - {df['rsi_14'].max():.1f}")

        # ============================================
        # 15M Indicators (RSI for pattern detection)
        # ============================================
        df = self.df_15m
        df['rsi_14'] = self._calc_rsi(df['close'], 14)
        df['rsi_3'] = self._calc_rsi(df['close'], 3)
        df['return'] = df['close'].pct_change()
        df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()

        print(f"\n15M Indicators calculated:")
        print(f"  RSI(14) range: {df['rsi_14'].min():.1f} - {df['rsi_14'].max():.1f}")

    # =========================================================================
    # Public API - Data Access Methods
    # =========================================================================

    def get_1h_bars_for_4h(self, timestamp: pd.Timestamp) -> pd.DataFrame:
        """
        Get the 1H bars that fall within a 4H bar's period.

        Parameters:
        -----------
        timestamp : pd.Timestamp
            The 4H bar timestamp (open time)

        Returns:
        --------
        pd.DataFrame : Up to 4 rows of 1H data
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        if timestamp not in self._1h_mapping:
            raise KeyError(f"4H timestamp not found: {timestamp}")

        indices = self._1h_mapping[timestamp]
        if not indices:
            return pd.DataFrame()

        return self.df_1h.iloc[indices].copy()

    def get_15m_bars_for_4h(self, timestamp: pd.Timestamp) -> pd.DataFrame:
        """
        Get the 15M bars that fall within a 4H bar's period.

        Parameters:
        -----------
        timestamp : pd.Timestamp
            The 4H bar timestamp (open time)

        Returns:
        --------
        pd.DataFrame : Up to 16 rows of 15M data
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        if timestamp not in self._15m_mapping:
            raise KeyError(f"4H timestamp not found: {timestamp}")

        indices = self._15m_mapping[timestamp]
        if not indices:
            return pd.DataFrame()

        return self.df_15m.iloc[indices].copy()

    def get_mtf_bar(self, timestamp: pd.Timestamp) -> MTFBar:
        """
        Get all multi-timeframe data for a single 4H bar.

        Parameters:
        -----------
        timestamp : pd.Timestamp
            The 4H bar timestamp (open time)

        Returns:
        --------
        MTFBar : Container with 4H bar and corresponding lower TF data
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        if timestamp not in self.df_4h.index:
            raise KeyError(f"4H timestamp not found: {timestamp}")

        return MTFBar(
            timestamp=timestamp,
            bar_4h=self.df_4h.loc[timestamp],
            bars_1h=self.get_1h_bars_for_4h(timestamp),
            bars_15m=self.get_15m_bars_for_4h(timestamp)
        )

    def get_4h_with_complete_lower_tf(self) -> pd.DataFrame:
        """
        Get 4H bars that have complete lower TF data.

        Returns:
        --------
        pd.DataFrame : Subset of 4H data with complete lower TF coverage
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        complete_timestamps = [
            ts for ts in self.df_4h.index
            if len(self._1h_mapping.get(ts, [])) == 4
            and len(self._15m_mapping.get(ts, [])) == 16
        ]

        return self.df_4h.loc[complete_timestamps].copy()

    def get_preceding_1h_bars(self, timestamp: pd.Timestamp, n_bars: int = 10) -> pd.DataFrame:
        """
        Get the N 1H bars BEFORE (not including) a 4H bar opens.

        Useful for analyzing momentum leading into a 4H period.

        Parameters:
        -----------
        timestamp : pd.Timestamp
            The 4H bar timestamp (open time)
        n_bars : int
            Number of preceding bars to fetch

        Returns:
        --------
        pd.DataFrame : Up to n_bars of 1H data before the 4H bar
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        # Find 1H bars before this timestamp
        mask = self.df_1h.index < timestamp
        preceding = self.df_1h[mask].tail(n_bars)
        return preceding.copy()

    def get_preceding_15m_bars(self, timestamp: pd.Timestamp, n_bars: int = 20) -> pd.DataFrame:
        """
        Get the N 15M bars BEFORE (not including) a 4H bar opens.

        Parameters:
        -----------
        timestamp : pd.Timestamp
            The 4H bar timestamp (open time)
        n_bars : int
            Number of preceding bars to fetch

        Returns:
        --------
        pd.DataFrame : Up to n_bars of 15M data before the 4H bar
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        mask = self.df_15m.index < timestamp
        preceding = self.df_15m[mask].tail(n_bars)
        return preceding.copy()

    def iterate_mtf(self, start_idx: int = 200) -> Tuple[int, pd.Timestamp, MTFBar]:
        """
        Generator to iterate through 4H bars with their lower TF data.

        Parameters:
        -----------
        start_idx : int
            Starting index (default 200 to allow indicator warmup)

        Yields:
        -------
        Tuple[int, pd.Timestamp, MTFBar] : index, timestamp, multi-timeframe data
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        for i in range(start_idx, len(self.df_4h)):
            ts = self.df_4h.index[i]
            yield i, ts, self.get_mtf_bar(ts)

    # =========================================================================
    # Validation Methods
    # =========================================================================

    def validate_alignment(self, n_samples: int = 5) -> bool:
        """
        Validate timestamp alignment with sample checks.

        Parameters:
        -----------
        n_samples : int
            Number of random samples to check

        Returns:
        --------
        bool : True if all validations pass
        """
        if not self._is_aligned:
            raise RuntimeError("Must call load_all() first")

        print("\n" + "="*60)
        print("ALIGNMENT VALIDATION")
        print("="*60)

        all_valid = True

        # Get timestamps with complete data
        complete = [
            ts for ts in self.df_4h.index
            if len(self._1h_mapping.get(ts, [])) == 4
            and len(self._15m_mapping.get(ts, [])) == 16
        ]

        if len(complete) < n_samples:
            print(f"Warning: Only {len(complete)} bars have complete lower TF data")
            n_samples = min(n_samples, len(complete))

        # Sample evenly across the data
        if n_samples > 0:
            step = len(complete) // n_samples
            sample_indices = [i * step for i in range(n_samples)]
            samples = [complete[i] for i in sample_indices if i < len(complete)]
        else:
            samples = []

        for ts_4h in samples:
            print(f"\n4H Bar: {ts_4h}")

            bars_1h = self.get_1h_bars_for_4h(ts_4h)
            bars_15m = self.get_15m_bars_for_4h(ts_4h)

            print(f"  1H bars ({len(bars_1h)}):")
            for ts in bars_1h.index:
                offset = (ts - ts_4h).total_seconds() / 3600
                print(f"    {ts} (+{offset:.0f}h)")

                # Validate: 1H bar must be within [0, 4) hours
                if offset < 0 or offset >= 4:
                    print(f"      ERROR: Out of range!")
                    all_valid = False

            print(f"  15M bars ({len(bars_15m)}):")
            for i, ts in enumerate(bars_15m.index):
                offset = (ts - ts_4h).total_seconds() / 60
                if i < 3 or i >= len(bars_15m) - 1:  # Show first 3 and last
                    print(f"    {ts} (+{offset:.0f}min)")
                elif i == 3:
                    print(f"    ... ({len(bars_15m) - 4} more)")

                # Validate: 15M bar must be within [0, 240) minutes
                if offset < 0 or offset >= 240:
                    print(f"      ERROR: Out of range!")
                    all_valid = False

            # Validate price consistency
            bar_4h = self.df_4h.loc[ts_4h]
            if len(bars_1h) == 4:
                reconstructed_high = bars_1h['high'].max()
                reconstructed_low = bars_1h['low'].min()

                # Allow small tolerance for floating point
                if abs(bar_4h['high'] - reconstructed_high) > 0.01:
                    print(f"  WARNING: 4H high ({bar_4h['high']}) != 1H max high ({reconstructed_high})")
                if abs(bar_4h['low'] - reconstructed_low) > 0.01:
                    print(f"  WARNING: 4H low ({bar_4h['low']}) != 1H min low ({reconstructed_low})")

        print("\n" + "="*60)
        if all_valid:
            print("ALL VALIDATIONS PASSED")
        else:
            print("VALIDATION FAILED - Check errors above")
        print("="*60)

        return all_valid

    def get_summary(self) -> Dict:
        """Get summary statistics of loaded data."""
        if not self._is_loaded:
            return {"error": "Data not loaded"}

        complete_bars = sum(
            1 for ts in self.df_4h.index
            if len(self._1h_mapping.get(ts, [])) == 4
            and len(self._15m_mapping.get(ts, [])) == 16
        )

        return {
            "4h_bars": len(self.df_4h),
            "1h_bars": len(self.df_1h),
            "15m_bars": len(self.df_15m),
            "4h_date_range": (str(self.df_4h.index[0]), str(self.df_4h.index[-1])),
            "1h_date_range": (str(self.df_1h.index[0]), str(self.df_1h.index[-1])),
            "15m_date_range": (str(self.df_15m.index[0]), str(self.df_15m.index[-1])),
            "complete_4h_bars": complete_bars,
            "crsi_valid_from": str(self.df_4h[self.df_4h['crsi'].notna()].index[0]),
        }


# =============================================================================
# TEST / VERIFICATION
# =============================================================================
if __name__ == "__main__":
    print("="*70)
    print("Multi-Timeframe Data Loader - Verification")
    print("="*70)

    # Initialize and load
    loader = MTFDataLoader()
    loader.load_all()

    # Print summary
    print("\n" + "-"*50)
    print("DATA SUMMARY")
    print("-"*50)
    summary = loader.get_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")

    # Run alignment validation
    loader.validate_alignment(n_samples=5)

    # Test the API
    print("\n" + "-"*50)
    print("API TEST")
    print("-"*50)

    # Get a sample 4H bar with complete data
    complete_bars = loader.get_4h_with_complete_lower_tf()
    print(f"\n4H bars with complete lower TF: {len(complete_bars)}")

    if len(complete_bars) > 200:
        # Test bar ~200 bars in (after indicator warmup)
        test_ts = complete_bars.index[200]
        print(f"\nTest timestamp: {test_ts}")

        # Get MTF bar
        mtf = loader.get_mtf_bar(test_ts)
        print(f"\n4H Bar OHLC: O={mtf.bar_4h['open']:.2f} H={mtf.bar_4h['high']:.2f} "
              f"L={mtf.bar_4h['low']:.2f} C={mtf.bar_4h['close']:.2f}")
        print(f"4H CRSI: {mtf.bar_4h['crsi']:.2f}")
        print(f"4H EMA(200): {mtf.bar_4h['ema_200']:.2f}")

        print(f"\n1H Bars ({len(mtf.bars_1h)}):")
        print(mtf.bars_1h[['open', 'high', 'low', 'close', 'rsi_14']].to_string())

        print(f"\n15M Bars ({len(mtf.bars_15m)}) - First and last 3:")
        if len(mtf.bars_15m) >= 6:
            display_15m = pd.concat([mtf.bars_15m.head(3), mtf.bars_15m.tail(3)])
            print(display_15m[['open', 'high', 'low', 'close', 'rsi_14']].to_string())

        # Test preceding bars
        print("\nPreceding 5 1H bars (before 4H bar opens):")
        preceding = loader.get_preceding_1h_bars(test_ts, n_bars=5)
        print(preceding[['close', 'rsi_14']].to_string())

        # Verify no look-ahead
        print("\n" + "-"*50)
        print("LOOK-AHEAD BIAS CHECK")
        print("-"*50)

        # The last 1H bar in the 4H period should close AT the same time as 4H
        last_1h = mtf.bars_1h.index[-1]
        # 4H bar at ts_4h covers [ts_4h, ts_4h + 4h)
        # Last 1H bar in period is at ts_4h + 3h, which CLOSES at ts_4h + 4h
        expected_last = test_ts + pd.Timedelta(hours=3)

        if last_1h == expected_last:
            print(f"PASS: Last 1H bar ({last_1h}) correctly aligns with 4H bar close")
        else:
            print(f"FAIL: Last 1H bar ({last_1h}) should be {expected_last}")

        # Similar check for 15M
        last_15m = mtf.bars_15m.index[-1]
        expected_last_15m = test_ts + pd.Timedelta(minutes=225)  # 15th bar (0-indexed)

        if last_15m == expected_last_15m:
            print(f"PASS: Last 15M bar ({last_15m}) correctly aligns with 4H bar close")
        else:
            print(f"FAIL: Last 15M bar ({last_15m}) should be {expected_last_15m}")

    print("\n" + "="*70)
    print("Verification Complete")
    print("="*70)
