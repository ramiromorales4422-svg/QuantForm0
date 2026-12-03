"""MetaTrader 5 adapter using the official `MetaTrader5` Python SDK (Windows, terminal must be running).

    pip install MetaTrader5
"""
from __future__ import annotations
import pandas as pd
from .base import Broker

try:
    import MetaTrader5 as mt5
except ImportError:  # SDK only exists on Windows
    mt5 = None

TF = {"M1": "TIMEFRAME_M1", "H1": "TIMEFRAME_H1", "H4": "TIMEFRAME_H4", "D1": "TIMEFRAME_D1"}


class MT5Broker(Broker):
    def __init__(self, login: int | None = None, password: str | None = None, server: str | None = None):
        if mt5 is None:
            raise RuntimeError("MetaTrader5 SDK not installed (Windows only): pip install MetaTrader5")
        kw = {k: v for k, v in dict(login=login, password=password, server=server).items() if v}
        if not mt5.initialize(**kw):
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    def rates(self, symbol, timeframe, count):
        arr = mt5.copy_rates_from_pos(symbol, getattr(mt5, TF[timeframe]), 0, count)
        df = pd.DataFrame(arr)
        df.index = pd.to_datetime(df.pop("time"), unit="s", utc=True)
        return df.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c"})[["o", "h", "l", "c"]]

    def positions(self):
        p = mt5.positions_get()
        return pd.DataFrame([x._asdict() for x in p]) if p else pd.DataFrame()

    def place_limit(self, symbol, side, volume, price, sl, tp, comment=""):
        req = {
            "action": mt5.TRADE_ACTION_PENDING, "symbol": symbol, "volume": float(volume),
            "type": mt5.ORDER_TYPE_BUY_LIMIT if side > 0 else mt5.ORDER_TYPE_SELL_LIMIT,
            "price": price, "sl": sl, "tp": tp, "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_RETURN,
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            raise RuntimeError(f"order failed: {res}")
        return res.order

    def close(self):
        mt5.shutdown()
