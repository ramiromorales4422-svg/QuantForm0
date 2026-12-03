"""Broker interface. Research code never talks to a broker directly; it goes through this."""
from __future__ import annotations
from abc import ABC, abstractmethod
import pandas as pd


class Broker(ABC):
    @abstractmethod
    def rates(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Most recent `count` bars with columns o, h, l, c (index = bar open time, UTC)."""

    @abstractmethod
    def positions(self) -> pd.DataFrame:
        """Open positions."""

    @abstractmethod
    def place_limit(self, symbol: str, side: int, volume: float, price: float, sl: float, tp: float, comment: str = "") -> int:
        """Place a limit order; returns the order ticket."""
