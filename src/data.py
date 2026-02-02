"""
Data Loading Utilities
================================================================================
Load and prepare OHLC data for backtesting.
================================================================================
"""
import pandas as pd
from pathlib import Path


def load_data(asset: str, data_dir: Path = None) -> pd.DataFrame:
    """
    Load OHLC data for an asset.

    Parameters:
    -----------
    asset : str
        Asset name ('btc' or 'eth')
    data_dir : Path
        Data directory (default: project_root/data)

    Returns:
    --------
    pd.DataFrame : OHLC data with datetime index
    """
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / 'data'

    if asset.lower() == 'btc':
        path = data_dir / 'BTCUSDT_4h.csv'
        df = pd.read_csv(path)
        df['timestamp'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('timestamp', inplace=True)
        df = df[['open', 'high', 'low', 'close']].copy()
    elif asset.lower() == 'eth':
        path = data_dir / 'ETHUSDT_4h.parquet'
        df = pd.read_parquet(path)
        if 'timestamp' in df.columns:
            df.set_index('timestamp', inplace=True)
        df = df[['open', 'high', 'low', 'close']].copy()
    else:
        raise ValueError(f"Unknown asset: {asset}. Supported: 'btc', 'eth'")

    return df


def load_all_assets(data_dir: Path = None) -> dict:
    """
    Load all available assets.

    Returns:
    --------
    dict : {asset_name: pd.DataFrame}
    """
    assets = {}
    for asset in ['btc', 'eth']:
        try:
            assets[asset] = load_data(asset, data_dir)
        except FileNotFoundError:
            print(f"Warning: Data for {asset} not found")
    return assets
