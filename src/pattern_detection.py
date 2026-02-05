"""
Pattern Detection Library for Lower Timeframe Trading Signals

This module provides pattern detectors for OHLC data that identify high-probability
reversal and continuation setups for entry timing.

CRITICAL: Pattern confirmation bar is where we enter. We only know a pattern is
complete AFTER that bar closes. Entry price = confirmation bar's close price.

Author: Quant Development Team
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass


@dataclass
class PatternSignal:
    """Represents a detected pattern signal."""
    pattern_name: str
    signal_bar_idx: int  # Index where pattern is confirmed (entry bar)
    entry_price: float   # Close of confirmation bar
    direction: str       # 'long' or 'short'
    strength: float = 1.0  # Optional strength metric (0-1)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute RSI indicator.

    Args:
        close: Series of close prices
        period: RSI period (default 14)

    Returns:
        Series of RSI values
    """
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    return rsi


# =============================================================================
# Individual Pattern Detectors
# =============================================================================

def detect_bullish_engulfing(df: pd.DataFrame, idx: int) -> bool:
    """
    Detect Bullish Engulfing pattern.

    Current candle's body completely engulfs previous candle's body.
    Current: close > open (bullish)
    Previous: close < open (bearish)

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check

    Returns:
        True if pattern detected at idx
    """
    if idx < 1:
        return False

    curr_open = df.iloc[idx]['open']
    curr_close = df.iloc[idx]['close']
    prev_open = df.iloc[idx - 1]['open']
    prev_close = df.iloc[idx - 1]['close']

    # Current candle must be bullish
    if curr_close <= curr_open:
        return False

    # Previous candle must be bearish
    if prev_close >= prev_open:
        return False

    # Current body must engulf previous body
    curr_body_low = min(curr_open, curr_close)
    curr_body_high = max(curr_open, curr_close)
    prev_body_low = min(prev_open, prev_close)
    prev_body_high = max(prev_open, prev_close)

    return curr_body_low <= prev_body_low and curr_body_high >= prev_body_high


def detect_bearish_engulfing(df: pd.DataFrame, idx: int) -> bool:
    """
    Detect Bearish Engulfing pattern.

    Current candle's body completely engulfs previous candle's body.
    Current: close < open (bearish)
    Previous: close > open (bullish)

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check

    Returns:
        True if pattern detected at idx
    """
    if idx < 1:
        return False

    curr_open = df.iloc[idx]['open']
    curr_close = df.iloc[idx]['close']
    prev_open = df.iloc[idx - 1]['open']
    prev_close = df.iloc[idx - 1]['close']

    # Current candle must be bearish
    if curr_close >= curr_open:
        return False

    # Previous candle must be bullish
    if prev_close <= prev_open:
        return False

    # Current body must engulf previous body
    curr_body_low = min(curr_open, curr_close)
    curr_body_high = max(curr_open, curr_close)
    prev_body_low = min(prev_open, prev_close)
    prev_body_high = max(prev_open, prev_close)

    return curr_body_low <= prev_body_low and curr_body_high >= prev_body_high


def detect_bullish_pin_bar(df: pd.DataFrame, idx: int,
                           wick_body_ratio: float = 2.0,
                           max_upper_wick_ratio: float = 0.5) -> bool:
    """
    Detect Bullish Pin Bar (hammer) pattern.

    Long lower wick (> 2x body), small upper wick.
    Indicates rejection of lower prices.

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check
        wick_body_ratio: Minimum ratio of lower wick to body (default 2.0)
        max_upper_wick_ratio: Maximum ratio of upper wick to lower wick (default 0.5)

    Returns:
        True if pattern detected at idx
    """
    if idx < 0:
        return False

    o = df.iloc[idx]['open']
    h = df.iloc[idx]['high']
    l = df.iloc[idx]['low']
    c = df.iloc[idx]['close']

    body = abs(c - o)
    body_low = min(o, c)
    body_high = max(o, c)

    lower_wick = body_low - l
    upper_wick = h - body_high

    # Avoid division by zero - require minimum body size
    if body < 1e-10:
        return False

    # Lower wick must be at least wick_body_ratio times the body
    if lower_wick < wick_body_ratio * body:
        return False

    # Upper wick must be small relative to lower wick
    if lower_wick > 0 and upper_wick > max_upper_wick_ratio * lower_wick:
        return False

    return True


def detect_bearish_pin_bar(df: pd.DataFrame, idx: int,
                           wick_body_ratio: float = 2.0,
                           max_lower_wick_ratio: float = 0.5) -> bool:
    """
    Detect Bearish Pin Bar (shooting star) pattern.

    Long upper wick (> 2x body), small lower wick.
    Indicates rejection of higher prices.

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check
        wick_body_ratio: Minimum ratio of upper wick to body (default 2.0)
        max_lower_wick_ratio: Maximum ratio of lower wick to upper wick (default 0.5)

    Returns:
        True if pattern detected at idx
    """
    if idx < 0:
        return False

    o = df.iloc[idx]['open']
    h = df.iloc[idx]['high']
    l = df.iloc[idx]['low']
    c = df.iloc[idx]['close']

    body = abs(c - o)
    body_low = min(o, c)
    body_high = max(o, c)

    lower_wick = body_low - l
    upper_wick = h - body_high

    # Avoid division by zero - require minimum body size
    if body < 1e-10:
        return False

    # Upper wick must be at least wick_body_ratio times the body
    if upper_wick < wick_body_ratio * body:
        return False

    # Lower wick must be small relative to upper wick
    if upper_wick > 0 and lower_wick > max_lower_wick_ratio * upper_wick:
        return False

    return True


def detect_failed_breakout_long(df: pd.DataFrame, idx: int,
                                 lookback: int = 5,
                                 confirmation_bars: int = 3) -> bool:
    """
    Detect Failed Breakout Long (failed breakdown) pattern.

    Price breaks below recent low, then closes back above it within N bars.
    Indicates failed breakdown - bullish signal.

    CRITICAL: We confirm the pattern when price closes back above the broken level.
    Entry is at the confirmation bar's close.

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check
        lookback: Period for recent low calculation (default 5)
        confirmation_bars: Max bars to wait for close back above (default 3)

    Returns:
        True if pattern detected at idx
    """
    if idx < lookback + confirmation_bars:
        return False

    # Look for a breakdown that occurred within the last confirmation_bars
    for breakdown_offset in range(1, confirmation_bars + 1):
        breakdown_idx = idx - breakdown_offset

        if breakdown_idx < lookback:
            continue

        # Calculate recent low BEFORE the breakdown bar
        recent_low = df.iloc[breakdown_idx - lookback:breakdown_idx]['low'].min()

        # Check if breakdown bar broke below the recent low
        breakdown_low = df.iloc[breakdown_idx]['low']

        if breakdown_low >= recent_low:
            continue  # No breakdown at this point

        # Now check if current bar closes back above the recent low
        current_close = df.iloc[idx]['close']

        if current_close > recent_low:
            return True

    return False


def detect_failed_breakout_short(df: pd.DataFrame, idx: int,
                                  lookback: int = 5,
                                  confirmation_bars: int = 3) -> bool:
    """
    Detect Failed Breakout Short (failed breakup) pattern.

    Price breaks above recent high, then closes back below it within N bars.
    Indicates failed breakup - bearish signal.

    CRITICAL: We confirm the pattern when price closes back below the broken level.
    Entry is at the confirmation bar's close.

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check
        lookback: Period for recent high calculation (default 5)
        confirmation_bars: Max bars to wait for close back below (default 3)

    Returns:
        True if pattern detected at idx
    """
    if idx < lookback + confirmation_bars:
        return False

    # Look for a breakup that occurred within the last confirmation_bars
    for breakup_offset in range(1, confirmation_bars + 1):
        breakup_idx = idx - breakup_offset

        if breakup_idx < lookback:
            continue

        # Calculate recent high BEFORE the breakup bar
        recent_high = df.iloc[breakup_idx - lookback:breakup_idx]['high'].max()

        # Check if breakup bar broke above the recent high
        breakup_high = df.iloc[breakup_idx]['high']

        if breakup_high <= recent_high:
            continue  # No breakup at this point

        # Now check if current bar closes back below the recent high
        current_close = df.iloc[idx]['close']

        if current_close < recent_high:
            return True

    return False


def detect_rsi_bullish_divergence(df: pd.DataFrame, idx: int,
                                   rsi: Optional[pd.Series] = None,
                                   lookback: int = 14,
                                   rsi_period: int = 14) -> bool:
    """
    Detect RSI Bullish Divergence.

    Price makes lower low but RSI makes higher low within lookback window.
    Indicates weakening downward momentum - bullish signal.

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check
        rsi: Pre-computed RSI series (optional, computed if not provided)
        lookback: Window to search for divergence (default 14)
        rsi_period: RSI calculation period (default 14)

    Returns:
        True if pattern detected at idx
    """
    if idx < lookback + rsi_period:
        return False

    # Compute RSI if not provided
    if rsi is None:
        rsi = compute_rsi(df['close'], rsi_period)

    current_low = df.iloc[idx]['low']
    current_rsi = rsi.iloc[idx]

    if pd.isna(current_rsi):
        return False

    # Search for a previous low in the lookback window
    for prev_idx in range(idx - lookback, idx):
        if prev_idx < rsi_period:
            continue

        prev_low = df.iloc[prev_idx]['low']
        prev_rsi = rsi.iloc[prev_idx]

        if pd.isna(prev_rsi):
            continue

        # Check for divergence: price lower low, RSI higher low
        if current_low < prev_low and current_rsi > prev_rsi:
            # Additional check: make sure we're near a local low
            # (current bar should be a local minimum in the window)
            window_lows = df.iloc[max(0, idx - 2):idx + 1]['low']
            if current_low <= window_lows.min():
                return True

    return False


def detect_rsi_bearish_divergence(df: pd.DataFrame, idx: int,
                                   rsi: Optional[pd.Series] = None,
                                   lookback: int = 14,
                                   rsi_period: int = 14) -> bool:
    """
    Detect RSI Bearish Divergence.

    Price makes higher high but RSI makes lower high within lookback window.
    Indicates weakening upward momentum - bearish signal.

    Args:
        df: DataFrame with OHLC columns
        idx: Current bar index to check
        rsi: Pre-computed RSI series (optional, computed if not provided)
        lookback: Window to search for divergence (default 14)
        rsi_period: RSI calculation period (default 14)

    Returns:
        True if pattern detected at idx
    """
    if idx < lookback + rsi_period:
        return False

    # Compute RSI if not provided
    if rsi is None:
        rsi = compute_rsi(df['close'], rsi_period)

    current_high = df.iloc[idx]['high']
    current_rsi = rsi.iloc[idx]

    if pd.isna(current_rsi):
        return False

    # Search for a previous high in the lookback window
    for prev_idx in range(idx - lookback, idx):
        if prev_idx < rsi_period:
            continue

        prev_high = df.iloc[prev_idx]['high']
        prev_rsi = rsi.iloc[prev_idx]

        if pd.isna(prev_rsi):
            continue

        # Check for divergence: price higher high, RSI lower high
        if current_high > prev_high and current_rsi < prev_rsi:
            # Additional check: make sure we're near a local high
            window_highs = df.iloc[max(0, idx - 2):idx + 1]['high']
            if current_high >= window_highs.max():
                return True

    return False


def detect_volume_spike_reversal(df: pd.DataFrame, idx: int,
                                  volume_multiplier: float = 2.0,
                                  volume_lookback: int = 20) -> Tuple[bool, str]:
    """
    Detect Volume Spike Reversal pattern.

    Abnormally high volume (> 2x average) with a reversal candle.

    Args:
        df: DataFrame with OHLC columns and optional 'volume' column
        idx: Current bar index to check
        volume_multiplier: Threshold for volume spike (default 2.0x average)
        volume_lookback: Lookback for average volume calculation (default 20)

    Returns:
        Tuple of (pattern_detected: bool, direction: str)
        direction is 'long', 'short', or '' if no pattern
    """
    if 'volume' not in df.columns:
        return False, ''

    if idx < volume_lookback:
        return False, ''

    current_volume = df.iloc[idx]['volume']
    avg_volume = df.iloc[idx - volume_lookback:idx]['volume'].mean()

    if avg_volume == 0 or pd.isna(avg_volume):
        return False, ''

    # Check for volume spike
    if current_volume < volume_multiplier * avg_volume:
        return False, ''

    # Check for reversal candle characteristics
    o = df.iloc[idx]['open']
    h = df.iloc[idx]['high']
    l = df.iloc[idx]['low']
    c = df.iloc[idx]['close']

    body = abs(c - o)
    total_range = h - l

    if total_range == 0:
        return False, ''

    body_ratio = body / total_range

    # Bullish reversal: closes in upper half of range with volume spike
    if c > (h + l) / 2 and c > o:
        return True, 'long'

    # Bearish reversal: closes in lower half of range with volume spike
    if c < (h + l) / 2 and c < o:
        return True, 'short'

    return False, ''


# =============================================================================
# Vectorized Pattern Detection (for speed)
# =============================================================================

def vectorized_bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    """
    Vectorized detection of Bullish Engulfing patterns.

    Args:
        df: DataFrame with OHLC columns

    Returns:
        Boolean Series indicating pattern presence at each bar
    """
    curr_open = df['open']
    curr_close = df['close']
    prev_open = df['open'].shift(1)
    prev_close = df['close'].shift(1)

    # Current candle bullish
    curr_bullish = curr_close > curr_open

    # Previous candle bearish
    prev_bearish = prev_close < prev_open

    # Body calculations
    curr_body_low = np.minimum(curr_open, curr_close)
    curr_body_high = np.maximum(curr_open, curr_close)
    prev_body_low = np.minimum(prev_open, prev_close)
    prev_body_high = np.maximum(prev_open, prev_close)

    # Engulfing condition
    engulfs = (curr_body_low <= prev_body_low) & (curr_body_high >= prev_body_high)

    return curr_bullish & prev_bearish & engulfs


def vectorized_bearish_engulfing(df: pd.DataFrame) -> pd.Series:
    """
    Vectorized detection of Bearish Engulfing patterns.

    Args:
        df: DataFrame with OHLC columns

    Returns:
        Boolean Series indicating pattern presence at each bar
    """
    curr_open = df['open']
    curr_close = df['close']
    prev_open = df['open'].shift(1)
    prev_close = df['close'].shift(1)

    # Current candle bearish
    curr_bearish = curr_close < curr_open

    # Previous candle bullish
    prev_bullish = prev_close > prev_open

    # Body calculations
    curr_body_low = np.minimum(curr_open, curr_close)
    curr_body_high = np.maximum(curr_open, curr_close)
    prev_body_low = np.minimum(prev_open, prev_close)
    prev_body_high = np.maximum(prev_open, prev_close)

    # Engulfing condition
    engulfs = (curr_body_low <= prev_body_low) & (curr_body_high >= prev_body_high)

    return curr_bearish & prev_bullish & engulfs


def vectorized_bullish_pin_bar(df: pd.DataFrame,
                                wick_body_ratio: float = 2.0,
                                max_upper_wick_ratio: float = 0.5) -> pd.Series:
    """
    Vectorized detection of Bullish Pin Bar patterns.

    Args:
        df: DataFrame with OHLC columns
        wick_body_ratio: Minimum ratio of lower wick to body
        max_upper_wick_ratio: Maximum ratio of upper wick to lower wick

    Returns:
        Boolean Series indicating pattern presence at each bar
    """
    o = df['open']
    h = df['high']
    l = df['low']
    c = df['close']

    body = np.abs(c - o)
    body_low = np.minimum(o, c)
    body_high = np.maximum(o, c)

    lower_wick = body_low - l
    upper_wick = h - body_high

    # Minimum body size
    min_body = body > 1e-10

    # Lower wick condition
    lower_wick_ok = lower_wick >= wick_body_ratio * body

    # Upper wick condition (avoid division by zero)
    upper_wick_ok = (lower_wick == 0) | (upper_wick <= max_upper_wick_ratio * lower_wick)

    return min_body & lower_wick_ok & upper_wick_ok


def vectorized_bearish_pin_bar(df: pd.DataFrame,
                                wick_body_ratio: float = 2.0,
                                max_lower_wick_ratio: float = 0.5) -> pd.Series:
    """
    Vectorized detection of Bearish Pin Bar patterns.

    Args:
        df: DataFrame with OHLC columns
        wick_body_ratio: Minimum ratio of upper wick to body
        max_lower_wick_ratio: Maximum ratio of lower wick to upper wick

    Returns:
        Boolean Series indicating pattern presence at each bar
    """
    o = df['open']
    h = df['high']
    l = df['low']
    c = df['close']

    body = np.abs(c - o)
    body_low = np.minimum(o, c)
    body_high = np.maximum(o, c)

    lower_wick = body_low - l
    upper_wick = h - body_high

    # Minimum body size
    min_body = body > 1e-10

    # Upper wick condition
    upper_wick_ok = upper_wick >= wick_body_ratio * body

    # Lower wick condition (avoid division by zero)
    lower_wick_ok = (upper_wick == 0) | (lower_wick <= max_lower_wick_ratio * upper_wick)

    return min_body & upper_wick_ok & lower_wick_ok


# =============================================================================
# Pattern Scanner Class
# =============================================================================

class PatternScanner:
    """
    Scans OHLC data for multiple pattern types and returns a consolidated
    DataFrame of detected signals.

    CRITICAL: All patterns are confirmed on bar close. Entry price is the
    close of the confirmation bar.
    """

    def __init__(self,
                 use_vectorized: bool = True,
                 rsi_period: int = 14,
                 failed_breakout_lookback: int = 5,
                 failed_breakout_confirmation: int = 3,
                 divergence_lookback: int = 14,
                 volume_multiplier: float = 2.0,
                 volume_lookback: int = 20):
        """
        Initialize the PatternScanner.

        Args:
            use_vectorized: Use vectorized detection where available (faster)
            rsi_period: Period for RSI calculation
            failed_breakout_lookback: Lookback for recent high/low in failed breakouts
            failed_breakout_confirmation: Bars to wait for failed breakout confirmation
            divergence_lookback: Window for divergence detection
            volume_multiplier: Volume spike threshold multiplier
            volume_lookback: Lookback for average volume calculation
        """
        self.use_vectorized = use_vectorized
        self.rsi_period = rsi_period
        self.failed_breakout_lookback = failed_breakout_lookback
        self.failed_breakout_confirmation = failed_breakout_confirmation
        self.divergence_lookback = divergence_lookback
        self.volume_multiplier = volume_multiplier
        self.volume_lookback = volume_lookback

    def scan(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Scan DataFrame for all patterns.

        Args:
            df: DataFrame with columns: open, high, low, close (and optionally volume)

        Returns:
            DataFrame with pattern signal columns:
            - bullish_engulfing: bool
            - bearish_engulfing: bool
            - bullish_pin_bar: bool
            - bearish_pin_bar: bool
            - failed_breakout_long: bool
            - failed_breakout_short: bool
            - rsi_bullish_divergence: bool
            - rsi_bearish_divergence: bool
            - volume_spike_bullish: bool
            - volume_spike_bearish: bool
            - any_bullish: bool (composite)
            - any_bearish: bool (composite)
        """
        result = df.copy()
        n = len(df)

        # Pre-compute RSI for divergence patterns
        rsi = compute_rsi(df['close'], self.rsi_period)

        # Vectorized patterns (fast)
        if self.use_vectorized:
            result['bullish_engulfing'] = vectorized_bullish_engulfing(df)
            result['bearish_engulfing'] = vectorized_bearish_engulfing(df)
            result['bullish_pin_bar'] = vectorized_bullish_pin_bar(df)
            result['bearish_pin_bar'] = vectorized_bearish_pin_bar(df)
        else:
            result['bullish_engulfing'] = [detect_bullish_engulfing(df, i) for i in range(n)]
            result['bearish_engulfing'] = [detect_bearish_engulfing(df, i) for i in range(n)]
            result['bullish_pin_bar'] = [detect_bullish_pin_bar(df, i) for i in range(n)]
            result['bearish_pin_bar'] = [detect_bearish_pin_bar(df, i) for i in range(n)]

        # Non-vectorized patterns (require lookback logic)
        result['failed_breakout_long'] = [
            detect_failed_breakout_long(df, i, self.failed_breakout_lookback,
                                        self.failed_breakout_confirmation)
            for i in range(n)
        ]
        result['failed_breakout_short'] = [
            detect_failed_breakout_short(df, i, self.failed_breakout_lookback,
                                         self.failed_breakout_confirmation)
            for i in range(n)
        ]

        # RSI Divergence patterns
        result['rsi_bullish_divergence'] = [
            detect_rsi_bullish_divergence(df, i, rsi, self.divergence_lookback, self.rsi_period)
            for i in range(n)
        ]
        result['rsi_bearish_divergence'] = [
            detect_rsi_bearish_divergence(df, i, rsi, self.divergence_lookback, self.rsi_period)
            for i in range(n)
        ]

        # Volume spike patterns
        if 'volume' in df.columns:
            volume_results = [
                detect_volume_spike_reversal(df, i, self.volume_multiplier, self.volume_lookback)
                for i in range(n)
            ]
            result['volume_spike_bullish'] = [r[0] and r[1] == 'long' for r in volume_results]
            result['volume_spike_bearish'] = [r[0] and r[1] == 'short' for r in volume_results]
        else:
            result['volume_spike_bullish'] = False
            result['volume_spike_bearish'] = False

        # Composite signals
        result['any_bullish'] = (
            result['bullish_engulfing'] |
            result['bullish_pin_bar'] |
            result['failed_breakout_long'] |
            result['rsi_bullish_divergence'] |
            result['volume_spike_bullish']
        )

        result['any_bearish'] = (
            result['bearish_engulfing'] |
            result['bearish_pin_bar'] |
            result['failed_breakout_short'] |
            result['rsi_bearish_divergence'] |
            result['volume_spike_bearish']
        )

        # Add RSI for reference
        result['rsi'] = rsi

        return result

    def get_signals(self, df: pd.DataFrame) -> List[PatternSignal]:
        """
        Get list of PatternSignal objects for all detected patterns.

        Args:
            df: DataFrame with OHLC columns

        Returns:
            List of PatternSignal objects with entry information
        """
        scanned = self.scan(df)
        signals = []

        pattern_columns = {
            'bullish_engulfing': ('long', 1.0),
            'bearish_engulfing': ('short', 1.0),
            'bullish_pin_bar': ('long', 0.9),
            'bearish_pin_bar': ('short', 0.9),
            'failed_breakout_long': ('long', 1.1),
            'failed_breakout_short': ('short', 1.1),
            'rsi_bullish_divergence': ('long', 0.8),
            'rsi_bearish_divergence': ('short', 0.8),
            'volume_spike_bullish': ('long', 1.2),
            'volume_spike_bearish': ('short', 1.2),
        }

        for idx in range(len(scanned)):
            for pattern_name, (direction, strength) in pattern_columns.items():
                if scanned.iloc[idx][pattern_name]:
                    signal = PatternSignal(
                        pattern_name=pattern_name,
                        signal_bar_idx=idx,
                        entry_price=df.iloc[idx]['close'],
                        direction=direction,
                        strength=strength
                    )
                    signals.append(signal)

        return signals

    def detect(self, df: pd.DataFrame, pattern_name: str) -> Optional[Dict[str, Any]]:
        """
        Detect a specific pattern in the DataFrame.
        Returns info about the LAST occurrence of the pattern.

        Args:
            df: DataFrame with OHLC columns
            pattern_name: Name of the pattern to detect (e.g., 'bullish_engulfing')

        Returns:
            Dict with 'confirmation_idx', 'entry_price' if found, None otherwise
        """
        if len(df) < 2:
            return None

        scanned = self.scan(df)

        # Check if the pattern column exists
        if pattern_name not in scanned.columns:
            return None

        # Find the last occurrence of the pattern
        pattern_signals = scanned[scanned[pattern_name] == True]

        if pattern_signals.empty:
            return None

        # Return the last occurrence (most recent signal)
        last_idx = pattern_signals.index[-1]
        # Get the integer position
        confirmation_idx = scanned.index.get_loc(last_idx)

        return {
            'confirmation_idx': confirmation_idx,
            'entry_price': df.iloc[confirmation_idx]['close'],
            'pattern': pattern_name,
            'time': df.index[confirmation_idx] if hasattr(df.index, '__getitem__') else confirmation_idx
        }


# =============================================================================
# Testing with Sample Data
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Pattern Detection Library - Test Suite")
    print("=" * 80)

    # Create sample OHLC data with various patterns embedded
    np.random.seed(42)
    n_bars = 100

    # Generate base price series with trend and noise
    base_price = 100 + np.cumsum(np.random.randn(n_bars) * 0.5)

    # Generate OHLC from base price
    data = {
        'open': [],
        'high': [],
        'low': [],
        'close': [],
        'volume': []
    }

    for i in range(n_bars):
        if i == 0:
            o = base_price[i]
        else:
            o = data['close'][-1]  # Open at previous close

        # Random intrabar movement
        c = base_price[i]
        h = max(o, c) + abs(np.random.randn()) * 0.3
        l = min(o, c) - abs(np.random.randn()) * 0.3

        data['open'].append(o)
        data['high'].append(h)
        data['low'].append(l)
        data['close'].append(c)
        data['volume'].append(1000 + np.random.randint(0, 500))

    # Inject specific patterns for testing

    # 1. Bullish Engulfing at index 20
    data['open'][19] = 101
    data['close'][19] = 100  # Bearish candle
    data['high'][19] = 101.2
    data['low'][19] = 99.8

    data['open'][20] = 99.5
    data['close'][20] = 102  # Bullish candle engulfing previous
    data['high'][20] = 102.5
    data['low'][20] = 99.3

    # 2. Bearish Engulfing at index 30
    data['open'][29] = 104
    data['close'][29] = 105  # Bullish candle
    data['high'][29] = 105.2
    data['low'][29] = 103.8

    data['open'][30] = 105.5
    data['close'][30] = 103  # Bearish candle engulfing previous
    data['high'][30] = 105.7
    data['low'][30] = 102.8

    # 3. Bullish Pin Bar at index 40
    data['open'][40] = 100
    data['close'][40] = 100.2  # Small body
    data['high'][40] = 100.3  # Small upper wick
    data['low'][40] = 99  # Long lower wick (1.0 vs 0.2 body = 5x)

    # 4. Bearish Pin Bar at index 50
    data['open'][50] = 102
    data['close'][50] = 101.8  # Small body
    data['low'][50] = 101.7  # Small lower wick
    data['high'][50] = 103  # Long upper wick (1.0 vs 0.2 body = 5x)

    # 5. Volume spike at index 60
    data['volume'][60] = 5000  # 5x normal volume
    data['open'][60] = 100
    data['close'][60] = 101.5  # Bullish close in upper half
    data['high'][60] = 102
    data['low'][60] = 99.5

    # Create DataFrame
    df = pd.DataFrame(data)

    print(f"\nGenerated {len(df)} bars of sample OHLC data")
    print(f"Price range: {df['close'].min():.2f} - {df['close'].max():.2f}")
    print(f"Volume range: {df['volume'].min()} - {df['volume'].max()}")

    # Run pattern scanner
    print("\n" + "-" * 40)
    print("Running Pattern Scanner...")
    print("-" * 40)

    scanner = PatternScanner()
    result = scanner.scan(df)

    # Print results
    pattern_cols = [
        'bullish_engulfing', 'bearish_engulfing',
        'bullish_pin_bar', 'bearish_pin_bar',
        'failed_breakout_long', 'failed_breakout_short',
        'rsi_bullish_divergence', 'rsi_bearish_divergence',
        'volume_spike_bullish', 'volume_spike_bearish'
    ]

    print("\nPattern Detection Summary:")
    for col in pattern_cols:
        count = result[col].sum()
        if count > 0:
            indices = result.index[result[col]].tolist()
            print(f"  {col}: {count} signals at indices {indices[:10]}{'...' if len(indices) > 10 else ''}")

    print(f"\n  Total bullish signals: {result['any_bullish'].sum()}")
    print(f"  Total bearish signals: {result['any_bearish'].sum()}")

    # Test individual detectors
    print("\n" + "-" * 40)
    print("Individual Pattern Detector Tests:")
    print("-" * 40)

    # Test bullish engulfing at injected location
    be_result = detect_bullish_engulfing(df, 20)
    print(f"  Bullish Engulfing at idx 20: {be_result} (expected: True)")

    # Test bearish engulfing at injected location
    se_result = detect_bearish_engulfing(df, 30)
    print(f"  Bearish Engulfing at idx 30: {se_result} (expected: True)")

    # Test bullish pin bar at injected location
    bpb_result = detect_bullish_pin_bar(df, 40)
    print(f"  Bullish Pin Bar at idx 40: {bpb_result} (expected: True)")

    # Test bearish pin bar at injected location
    spb_result = detect_bearish_pin_bar(df, 50)
    print(f"  Bearish Pin Bar at idx 50: {spb_result} (expected: True)")

    # Test volume spike
    vs_result = detect_volume_spike_reversal(df, 60)
    print(f"  Volume Spike at idx 60: {vs_result} (expected: (True, 'long'))")

    # Test vectorized vs non-vectorized consistency
    print("\n" + "-" * 40)
    print("Vectorized vs Non-Vectorized Consistency Check:")
    print("-" * 40)

    vec_be = vectorized_bullish_engulfing(df)
    nonvec_be = pd.Series([detect_bullish_engulfing(df, i) for i in range(len(df))])
    be_match = (vec_be == nonvec_be).all()
    print(f"  Bullish Engulfing consistency: {be_match}")

    vec_se = vectorized_bearish_engulfing(df)
    nonvec_se = pd.Series([detect_bearish_engulfing(df, i) for i in range(len(df))])
    se_match = (vec_se == nonvec_se).all()
    print(f"  Bearish Engulfing consistency: {se_match}")

    vec_bpb = vectorized_bullish_pin_bar(df)
    nonvec_bpb = pd.Series([detect_bullish_pin_bar(df, i) for i in range(len(df))])
    bpb_match = (vec_bpb == nonvec_bpb).all()
    print(f"  Bullish Pin Bar consistency: {bpb_match}")

    vec_spb = vectorized_bearish_pin_bar(df)
    nonvec_spb = pd.Series([detect_bearish_pin_bar(df, i) for i in range(len(df))])
    spb_match = (vec_spb == nonvec_spb).all()
    print(f"  Bearish Pin Bar consistency: {spb_match}")

    # Get signal objects
    print("\n" + "-" * 40)
    print("PatternSignal Objects (first 10):")
    print("-" * 40)

    signals = scanner.get_signals(df)
    for sig in signals[:10]:
        print(f"  {sig.pattern_name} at idx {sig.signal_bar_idx}: "
              f"entry={sig.entry_price:.2f}, dir={sig.direction}, strength={sig.strength}")

    if len(signals) > 10:
        print(f"  ... and {len(signals) - 10} more signals")

    print("\n" + "=" * 80)
    print("Test Suite Complete")
    print("=" * 80)
