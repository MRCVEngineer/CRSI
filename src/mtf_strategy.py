"""
Multi-Timeframe CRSI Strategy Engine
================================================================================
Enhances the baseline 4H CRSI strategy by using lower timeframe (15min/1H)
patterns for improved entry timing.

Baseline 4H Strategy Logic:
- Long Entry: Price > EMA(200) AND CRSI < 35
- Short Entry: Price < EMA(200) AND CRSI > 85
- Long Exit: CRSI > 65 OR 3 bars held
- Short Exit: CRSI < 50 OR 3 bars held

Multi-Timeframe Enhancement:
When 4H signals a trade zone, instead of entering immediately:
1. Wait for confirmation pattern on lower TF (15min or 1H)
2. Enter at the pattern confirmation candle's close price
3. Exit rules remain on 4H timeframe

CRITICAL LIVE TRADING CONSTRAINT:
- Entry price MUST be the confirmation candle's close
- This is achievable in live trading (we enter after candle closes)
- We do NOT assume perfect fills at pattern start

Author: Senior Quant Developer
================================================================================
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Literal, Dict, Any
from datetime import datetime, timedelta

# Import pattern detection and data loader (assume they exist)
try:
    from pattern_detection import PatternScanner
except ImportError:
    PatternScanner = None

try:
    from mtf_data_loader import MTFDataLoader
except ImportError:
    MTFDataLoader = None


@dataclass
class MTFTrade:
    """
    Represents a single multi-timeframe trade.

    Tracks both the higher timeframe signal and lower timeframe entry details.
    """
    direction: Literal['long', 'short']
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None

    # Multi-timeframe specific fields
    entry_timeframe: Literal['4h', '1h', '15m'] = '4h'
    pattern_used: Optional[str] = None

    # Performance tracking
    pnl_pct: float = 0.0
    bars_held: int = 0
    exit_reason: Optional[str] = None

    # Context at entry
    crsi_at_entry: float = 0.0
    htf_signal_time: Optional[datetime] = None  # When 4H zone was triggered


@dataclass
class MTFStrategyConfig:
    """Configuration for the MTF Strategy."""
    # Lower timeframe settings
    ltf_timeframe: Literal['15m', '1h'] = '1h'
    patterns_required: List[str] = field(default_factory=lambda: ['bullish_engulfing', 'hammer'])
    max_wait_bars: int = 1  # How many 4H bars to wait for pattern (1 = within same 4H bar)

    # CRSI thresholds (from baseline)
    crsi_long_entry: float = 35.0
    crsi_long_exit: float = 65.0
    crsi_short_entry: float = 85.0
    crsi_short_exit: float = 50.0

    # Trade management
    max_hold: int = 3  # Maximum 4H bars to hold

    # Trend filter
    use_ema_filter: bool = True
    ema_period: int = 200


class MTFStrategy:
    """
    Multi-Timeframe CRSI Strategy Engine.

    Uses 4H timeframe for zone identification and trade management,
    with lower timeframe (15m/1H) patterns for entry timing.
    """

    def __init__(self, config: Optional[MTFStrategyConfig] = None):
        """
        Initialize the MTF Strategy.

        Parameters:
        -----------
        config : MTFStrategyConfig, optional
            Strategy configuration. Uses defaults if not provided.
        """
        self.config = config or MTFStrategyConfig()
        self.pattern_scanner = PatternScanner() if PatternScanner else None
        self.data_loader = MTFDataLoader() if MTFDataLoader else None

        # Validate configuration
        self._validate_config()

    def _validate_config(self):
        """Validate strategy configuration."""
        if self.config.ltf_timeframe is not None and self.config.ltf_timeframe not in ['15m', '1h']:
            raise ValueError(f"ltf_timeframe must be None, '15m' or '1h', got {self.config.ltf_timeframe}")

        if self.config.max_wait_bars < 1:
            raise ValueError("max_wait_bars must be at least 1")

        if self.config.crsi_long_entry >= self.config.crsi_long_exit:
            raise ValueError("crsi_long_entry must be less than crsi_long_exit")

        if self.config.crsi_short_entry <= self.config.crsi_short_exit:
            raise ValueError("crsi_short_entry must be greater than crsi_short_exit")

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all indicators needed for CRSI strategy on 4H data.

        Parameters:
        -----------
        df : pd.DataFrame
            4H OHLC data

        Returns:
        --------
        pd.DataFrame : Data with indicators added
        """
        df = df.copy()

        # Basic calculations
        df['return'] = df['close'].pct_change()

        # RSI calculation helper
        def calc_rsi(series: pd.Series, period: int) -> pd.Series:
            delta = series.diff()
            gain = delta.where(delta > 0, 0)
            loss = (-delta).where(delta < 0, 0)
            avg_gain = gain.ewm(span=period, adjust=False).mean()
            avg_loss = loss.ewm(span=period, adjust=False).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            return 100 - (100 / (1 + rs))

        # RSI(3) for CRSI
        df['rsi_3'] = calc_rsi(df['close'], 3)

        # EMA(200) for trend filter
        df['ema_200'] = df['close'].ewm(span=self.config.ema_period, adjust=False).mean()

        # Calculate up/down streak
        up_streak = np.zeros(len(df))
        down_streak = np.zeros(len(df))

        for i in range(1, len(df)):
            if df['close'].iloc[i] > df['close'].iloc[i-1]:
                up_streak[i] = up_streak[i-1] + 1
                down_streak[i] = 0
            elif df['close'].iloc[i] < df['close'].iloc[i-1]:
                down_streak[i] = down_streak[i-1] + 1
                up_streak[i] = 0
            else:
                up_streak[i] = 0
                down_streak[i] = 0

        streak = up_streak - down_streak
        df['streak'] = streak

        # StreakRSI - RSI of the streak values (2-period)
        streak_series = pd.Series(streak, index=df.index)
        streak_delta = streak_series.diff()
        streak_gain = streak_delta.where(streak_delta > 0, 0)
        streak_loss = (-streak_delta).where(streak_delta < 0, 0)
        streak_avg_gain = streak_gain.ewm(span=2, adjust=False).mean()
        streak_avg_loss = streak_loss.ewm(span=2, adjust=False).mean()
        streak_rs = streak_avg_gain / streak_avg_loss.replace(0, np.nan)
        df['streak_rsi'] = 100 - (100 / (1 + streak_rs))

        # PercentRank of returns over 100 periods
        def pct_rank_raw(x):
            if len(x) > 1:
                current = x[-1]
                previous = x[:-1]
                return np.sum(current > previous) / (len(x) - 1) * 100
            return 50

        df['pct_rank'] = df['return'].rolling(100).apply(pct_rank_raw, raw=True)

        # Connors RSI = average of three components
        df['crsi'] = (
            df['rsi_3'].fillna(50) +
            df['streak_rsi'].fillna(50) +
            df['pct_rank'].fillna(50)
        ) / 3

        # Fill EMA backwards for initial bars
        df['ema_200'] = df['ema_200'].bfill()

        return df

    def _get_ltf_bars_for_htf_bar(self, htf_bar_time: datetime,
                                   ltf_df: pd.DataFrame) -> pd.DataFrame:
        """
        Get lower timeframe bars that fall within a specific 4H bar.

        Parameters:
        -----------
        htf_bar_time : datetime
            Start time of the 4H bar
        ltf_df : pd.DataFrame
            Lower timeframe data

        Returns:
        --------
        pd.DataFrame : LTF bars within the HTF bar period
        """
        htf_bar_end = htf_bar_time + timedelta(hours=4)

        mask = (ltf_df.index >= htf_bar_time) & (ltf_df.index < htf_bar_end)
        return ltf_df[mask]

    def _check_long_zone(self, row: pd.Series) -> bool:
        """
        Check if current 4H bar is in a long entry zone.

        Long Zone: Price > EMA(200) AND CRSI < crsi_long_entry
        """
        if pd.isna(row['crsi']) or pd.isna(row['ema_200']):
            return False

        price = row['close']
        crsi = row['crsi']
        ema_200 = row['ema_200']

        trend_ok = price > ema_200 if self.config.use_ema_filter else True
        crsi_ok = crsi < self.config.crsi_long_entry

        return trend_ok and crsi_ok

    def _check_short_zone(self, row: pd.Series) -> bool:
        """
        Check if current 4H bar is in a short entry zone.

        Short Zone: Price < EMA(200) AND CRSI > crsi_short_entry
        """
        if pd.isna(row['crsi']) or pd.isna(row['ema_200']):
            return False

        price = row['close']
        crsi = row['crsi']
        ema_200 = row['ema_200']

        trend_ok = price < ema_200 if self.config.use_ema_filter else True
        crsi_ok = crsi > self.config.crsi_short_entry

        return trend_ok and crsi_ok

    def _find_pattern_in_ltf(self, ltf_bars: pd.DataFrame,
                              direction: Literal['long', 'short']) -> Optional[Dict[str, Any]]:
        """
        Scan lower timeframe bars for confirmation patterns.

        Parameters:
        -----------
        ltf_bars : pd.DataFrame
            Lower timeframe OHLC data
        direction : str
            'long' or 'short'

        Returns:
        --------
        Optional[Dict] : Pattern details if found, None otherwise
            - 'pattern': pattern name
            - 'time': confirmation candle time
            - 'price': confirmation candle close (entry price)
        """
        if ltf_bars.empty or self.pattern_scanner is None:
            return None

        # Get relevant patterns based on direction
        if direction == 'long':
            patterns_to_check = [p for p in self.config.patterns_required
                               if 'bullish' in p.lower() or 'hammer' in p.lower()
                               or 'morning' in p.lower()]
        else:
            patterns_to_check = [p for p in self.config.patterns_required
                               if 'bearish' in p.lower() or 'shooting' in p.lower()
                               or 'evening' in p.lower()]

        # Fallback: if no direction-specific patterns, use all
        if not patterns_to_check:
            patterns_to_check = self.config.patterns_required

        # Scan for patterns using the PatternScanner
        for pattern_name in patterns_to_check:
            detected = self.pattern_scanner.detect(ltf_bars, pattern_name)
            if detected:
                # Return first detected pattern
                # Entry price is the CLOSE of the confirmation candle
                confirmation_idx = detected['confirmation_idx']
                confirmation_bar = ltf_bars.iloc[confirmation_idx]

                return {
                    'pattern': pattern_name,
                    'time': confirmation_bar.name,
                    'price': confirmation_bar['close']  # CRITICAL: Enter at close, not open
                }

        return None

    def _simulate_pattern_detection(self, ltf_bars: pd.DataFrame,
                                     direction: Literal['long', 'short']) -> Optional[Dict[str, Any]]:
        """
        Simulate pattern detection when PatternScanner is not available.

        Uses simple heuristics for testing purposes:
        - Long: Look for lower low followed by higher close (simplified hammer)
        - Short: Look for higher high followed by lower close (simplified shooting star)

        IMPORTANT: This is a SIMULATION for testing only.
        In production, use actual PatternScanner.
        """
        if len(ltf_bars) < 2:
            return None

        for i in range(1, len(ltf_bars)):
            prev_bar = ltf_bars.iloc[i-1]
            curr_bar = ltf_bars.iloc[i]

            if direction == 'long':
                # Simplified bullish reversal: price drops then closes higher
                lower_low = curr_bar['low'] < prev_bar['low']
                higher_close = curr_bar['close'] > prev_bar['close']
                bullish_candle = curr_bar['close'] > curr_bar['open']

                if lower_low and higher_close and bullish_candle:
                    return {
                        'pattern': 'simulated_bullish_reversal',
                        'time': curr_bar.name,
                        'price': curr_bar['close']  # CRITICAL: Enter at confirmation close
                    }
            else:
                # Simplified bearish reversal: price rises then closes lower
                higher_high = curr_bar['high'] > prev_bar['high']
                lower_close = curr_bar['close'] < prev_bar['close']
                bearish_candle = curr_bar['close'] < curr_bar['open']

                if higher_high and lower_close and bearish_candle:
                    return {
                        'pattern': 'simulated_bearish_reversal',
                        'time': curr_bar.name,
                        'price': curr_bar['close']  # CRITICAL: Enter at confirmation close
                    }

        return None

    def _check_exit_conditions(self, trade: MTFTrade,
                                current_bar: pd.Series) -> Optional[str]:
        """
        Check if exit conditions are met on 4H bar.

        Exit conditions:
        - Long: CRSI > crsi_long_exit OR bars_held >= max_hold
        - Short: CRSI < crsi_short_exit OR bars_held >= max_hold

        Returns:
        --------
        Optional[str] : Exit reason if should exit, None otherwise
        """
        crsi = current_bar['crsi']

        # Check max hold first
        if trade.bars_held >= self.config.max_hold:
            return 'max_hold'

        # Check CRSI signal
        if trade.direction == 'long':
            if crsi > self.config.crsi_long_exit:
                return 'crsi_signal'
        else:  # short
            if crsi < self.config.crsi_short_exit:
                return 'crsi_signal'

        return None

    def run_backtest(self,
                      htf_df: pd.DataFrame,
                      ltf_df: Optional[pd.DataFrame] = None) -> List[MTFTrade]:
        """
        Run backtest of the multi-timeframe strategy.

        Parameters:
        -----------
        htf_df : pd.DataFrame
            4H OHLC data (will calculate indicators if not present)
        ltf_df : pd.DataFrame, optional
            Lower timeframe OHLC data. If None, falls back to HTF-only mode
            or uses MTFDataLoader if available.

        Returns:
        --------
        List[MTFTrade] : List of completed trades
        """
        trades: List[MTFTrade] = []
        current_trade: Optional[MTFTrade] = None
        pending_zone: Optional[Dict[str, Any]] = None
        bars_waiting: int = 0

        # Calculate indicators if not present
        if 'crsi' not in htf_df.columns:
            htf_df = self.calculate_indicators(htf_df)

        # Determine if we're in MTF mode or fallback mode
        mtf_mode = ltf_df is not None and not ltf_df.empty

        for i in range(len(htf_df)):
            row = htf_df.iloc[i]
            ts = row.name

            if pd.isna(row['crsi']) or pd.isna(row['ema_200']):
                continue

            price = row['close']
            crsi = row['crsi']

            # ========================================
            # MANAGE EXISTING TRADE
            # ========================================
            if current_trade is not None:
                current_trade.bars_held += 1

                exit_reason = self._check_exit_conditions(current_trade, row)

                if exit_reason:
                    current_trade.exit_time = ts
                    current_trade.exit_price = price
                    current_trade.exit_reason = exit_reason

                    # Calculate PnL
                    if current_trade.direction == 'long':
                        current_trade.pnl_pct = (
                            (price - current_trade.entry_price) /
                            current_trade.entry_price * 100
                        )
                    else:
                        current_trade.pnl_pct = (
                            (current_trade.entry_price - price) /
                            current_trade.entry_price * 100
                        )

                    # Validate exit price is achievable (sanity check)
                    bar_high = row['high']
                    bar_low = row['low']
                    assert current_trade.exit_price <= bar_high, \
                        f"Exit price {current_trade.exit_price} > bar high {bar_high}"
                    assert current_trade.exit_price >= bar_low, \
                        f"Exit price {current_trade.exit_price} < bar low {bar_low}"

                    trades.append(current_trade)
                    current_trade = None

                continue  # Don't look for new entries while in trade

            # ========================================
            # CHECK FOR ZONE ENTRY
            # ========================================
            if pending_zone is not None:
                bars_waiting += 1

                # Check if we should still wait for pattern
                if bars_waiting > self.config.max_wait_bars:
                    # Timeout - cancel pending zone
                    pending_zone = None
                    bars_waiting = 0
                else:
                    # Look for pattern in LTF data
                    if mtf_mode:
                        ltf_bars = self._get_ltf_bars_for_htf_bar(ts, ltf_df)

                        if self.pattern_scanner:
                            pattern_result = self._find_pattern_in_ltf(
                                ltf_bars, pending_zone['direction']
                            )
                        else:
                            pattern_result = self._simulate_pattern_detection(
                                ltf_bars, pending_zone['direction']
                            )

                        if pattern_result:
                            # ENTER TRADE at pattern confirmation close
                            current_trade = MTFTrade(
                                direction=pending_zone['direction'],
                                entry_time=pattern_result['time'],
                                entry_price=pattern_result['price'],
                                entry_timeframe=self.config.ltf_timeframe,
                                pattern_used=pattern_result['pattern'],
                                crsi_at_entry=pending_zone['crsi'],
                                htf_signal_time=pending_zone['time']
                            )
                            pending_zone = None
                            bars_waiting = 0
                    else:
                        # Fallback: Enter at 4H bar close (original behavior)
                        current_trade = MTFTrade(
                            direction=pending_zone['direction'],
                            entry_time=ts,
                            entry_price=price,
                            entry_timeframe='4h',
                            pattern_used='htf_fallback',
                            crsi_at_entry=pending_zone['crsi'],
                            htf_signal_time=pending_zone['time']
                        )
                        pending_zone = None
                        bars_waiting = 0

                continue

            # ========================================
            # NEW ZONE DETECTION
            # ========================================
            if self._check_long_zone(row):
                pending_zone = {
                    'direction': 'long',
                    'time': ts,
                    'crsi': crsi
                }
                bars_waiting = 0

                # If not in MTF mode, enter immediately
                if not mtf_mode:
                    current_trade = MTFTrade(
                        direction='long',
                        entry_time=ts,
                        entry_price=price,
                        entry_timeframe='4h',
                        pattern_used='htf_only',
                        crsi_at_entry=crsi,
                        htf_signal_time=ts
                    )
                    pending_zone = None

            elif self._check_short_zone(row):
                pending_zone = {
                    'direction': 'short',
                    'time': ts,
                    'crsi': crsi
                }
                bars_waiting = 0

                # If not in MTF mode, enter immediately
                if not mtf_mode:
                    current_trade = MTFTrade(
                        direction='short',
                        entry_time=ts,
                        entry_price=price,
                        entry_timeframe='4h',
                        pattern_used='htf_only',
                        crsi_at_entry=crsi,
                        htf_signal_time=ts
                    )
                    pending_zone = None

        # ========================================
        # CLOSE OPEN TRADE AT END OF DATA
        # ========================================
        if current_trade is not None:
            last_row = htf_df.iloc[-1]
            current_trade.exit_time = last_row.name
            current_trade.exit_price = last_row['close']
            current_trade.exit_reason = 'end_of_data'

            if current_trade.direction == 'long':
                current_trade.pnl_pct = (
                    (last_row['close'] - current_trade.entry_price) /
                    current_trade.entry_price * 100
                )
            else:
                current_trade.pnl_pct = (
                    (current_trade.entry_price - last_row['close']) /
                    current_trade.entry_price * 100
                )

            trades.append(current_trade)

        return trades

    def calculate_stats(self, trades: List[MTFTrade]) -> Dict[str, Any]:
        """
        Calculate performance statistics from trades.

        Parameters:
        -----------
        trades : List[MTFTrade]
            List of completed trades

        Returns:
        --------
        Dict : Performance statistics
        """
        if not trades:
            return {
                'total_trades': 0,
                'win_rate': 0.0,
                'total_pnl_pct': 0.0,
                'avg_pnl_pct': 0.0,
                'max_win': 0.0,
                'max_loss': 0.0,
                'long_trades': 0,
                'short_trades': 0,
                'avg_bars_held': 0.0,
                'patterns_used': {},
                'entry_timeframes': {}
            }

        wins = [t for t in trades if t.pnl_pct > 0]
        losses = [t for t in trades if t.pnl_pct <= 0]

        pnls = [t.pnl_pct for t in trades]

        # Pattern distribution
        patterns = {}
        for t in trades:
            p = t.pattern_used or 'unknown'
            patterns[p] = patterns.get(p, 0) + 1

        # Entry timeframe distribution
        tfs = {}
        for t in trades:
            tf = t.entry_timeframe
            tfs[tf] = tfs.get(tf, 0) + 1

        return {
            'total_trades': len(trades),
            'win_rate': len(wins) / len(trades) * 100,
            'total_pnl_pct': sum(pnls),
            'avg_pnl_pct': np.mean(pnls),
            'max_win': max(pnls),
            'max_loss': min(pnls),
            'long_trades': len([t for t in trades if t.direction == 'long']),
            'short_trades': len([t for t in trades if t.direction == 'short']),
            'avg_bars_held': np.mean([t.bars_held for t in trades]),
            'patterns_used': patterns,
            'entry_timeframes': tfs
        }


def run_simple_test():
    """
    Run a simple test of the MTF Strategy with synthetic data.
    """
    print("=" * 80)
    print("MTF CRSI STRATEGY - SIMPLE TEST")
    print("=" * 80)

    # Create synthetic 4H data
    np.random.seed(42)
    n_bars = 500

    dates = pd.date_range(start='2023-01-01', periods=n_bars, freq='4h')

    # Generate price with trend and mean-reversion
    base_price = 30000
    returns = np.random.randn(n_bars) * 0.02  # 2% volatility

    # Add some trending behavior
    trend = np.cumsum(returns) * 0.3
    prices_close = base_price * (1 + trend + returns * 0.5)

    # Generate OHLC
    prices_high = prices_close * (1 + np.abs(np.random.randn(n_bars) * 0.01))
    prices_low = prices_close * (1 - np.abs(np.random.randn(n_bars) * 0.01))
    prices_open = prices_close * (1 + np.random.randn(n_bars) * 0.005)

    htf_df = pd.DataFrame({
        'open': prices_open,
        'high': prices_high,
        'low': prices_low,
        'close': prices_close
    }, index=dates)

    # Initialize strategy with default config
    config = MTFStrategyConfig(
        ltf_timeframe='1h',
        crsi_long_entry=35.0,
        crsi_long_exit=65.0,
        crsi_short_entry=85.0,
        crsi_short_exit=50.0,
        max_hold=3,
        max_wait_bars=1
    )

    strategy = MTFStrategy(config)

    print(f"\nConfiguration:")
    print(f"  LTF Timeframe:     {config.ltf_timeframe}")
    print(f"  CRSI Long Entry:   < {config.crsi_long_entry}")
    print(f"  CRSI Long Exit:    > {config.crsi_long_exit}")
    print(f"  CRSI Short Entry:  > {config.crsi_short_entry}")
    print(f"  CRSI Short Exit:   < {config.crsi_short_exit}")
    print(f"  Max Hold:          {config.max_hold} bars")
    print(f"  Max Wait:          {config.max_wait_bars} bars")

    # Run backtest (HTF-only mode since no LTF data provided)
    print(f"\nRunning backtest on {len(htf_df)} bars...")
    print("Note: Running in HTF-only mode (no LTF data provided)")

    trades = strategy.run_backtest(htf_df)

    # Calculate and print stats
    stats = strategy.calculate_stats(trades)

    print(f"\n--- Results ---")
    print(f"Total Trades:      {stats['total_trades']}")
    print(f"Win Rate:          {stats['win_rate']:.1f}%")
    print(f"Total PnL:         {stats['total_pnl_pct']:.2f}%")
    print(f"Avg PnL/Trade:     {stats['avg_pnl_pct']:.2f}%")
    print(f"Max Win:           {stats['max_win']:.2f}%")
    print(f"Max Loss:          {stats['max_loss']:.2f}%")
    print(f"Long/Short:        {stats['long_trades']}/{stats['short_trades']}")
    print(f"Avg Bars Held:     {stats['avg_bars_held']:.1f}")

    print(f"\n--- Entry Timeframes ---")
    for tf, count in stats['entry_timeframes'].items():
        print(f"  {tf}: {count}")

    print(f"\n--- Patterns Used ---")
    for pattern, count in stats['patterns_used'].items():
        print(f"  {pattern}: {count}")

    # Print sample trades
    if trades:
        print(f"\n--- Sample Trades (first 5) ---")
        for i, t in enumerate(trades[:5]):
            print(f"  {i+1}. {t.direction.upper()} | "
                  f"Entry: {t.entry_price:.2f} @ {t.entry_time} | "
                  f"Exit: {t.exit_price:.2f} ({t.exit_reason}) | "
                  f"PnL: {t.pnl_pct:+.2f}%")

    # Sanity checks
    print(f"\n--- Sanity Checks ---")

    # Check for impossible results
    if stats['win_rate'] > 80:
        print("WARNING: Win rate > 80% - verify logic!")
    else:
        print("OK: Win rate is reasonable")

    # Check all exits are valid
    all_exits_valid = True
    for t in trades:
        if t.pnl_pct > 50:  # Flag unusually large wins
            print(f"WARNING: Large win {t.pnl_pct:.2f}% - verify calculation")
            all_exits_valid = False

    if all_exits_valid:
        print("OK: All trade PnLs appear reasonable")

    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)

    return trades, stats


if __name__ == '__main__':
    run_simple_test()
