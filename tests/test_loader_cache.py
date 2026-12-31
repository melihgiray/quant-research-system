"""The price cache must answer a repeated request without a new download."""

import pandas as pd
import pytest

from quant_system.data import loader


@pytest.fixture
def downloads(monkeypatch):
    calls = []

    def fake(tickers, start, end):
        calls.append(list(tickers))
        # Like yfinance: trading days only, and the end date is exclusive.
        days = pd.bdate_range(start, end, inclusive="left")
        days = days[~((days.month == 1) & (days.day == 1))]
        return {t: pd.DataFrame({"close": 100.0, "volume": 1e6, "open": 100.0}, index=days)
                for t in tickers}

    monkeypatch.setattr(loader, "_yf_download", fake)
    return calls


def _load(tmp_path, start, end):
    return loader.load_price_data(["AAA", "BBB"], start, end, cache_dir=str(tmp_path),
                                  allow_synthetic_fallback=False, verbose=False)


def test_same_range_is_downloaded_once(tmp_path, downloads):
    # 2015-01-01 is a holiday and the end is exclusive, so the file never
    # contains either requested date.
    first = _load(tmp_path, "2015-01-01", "2024-12-31")
    second = _load(tmp_path, "2015-01-01", "2024-12-31")
    assert len(downloads) == 1
    pd.testing.assert_frame_equal(first.close, second.close, check_freq=False)


def test_narrower_range_uses_the_cache_and_wider_does_not(tmp_path, downloads):
    _load(tmp_path, "2015-01-01", "2020-12-31")
    _load(tmp_path, "2016-01-01", "2019-12-31")
    assert len(downloads) == 1
    _load(tmp_path, "2015-01-01", "2024-12-31")
    assert len(downloads) == 2


def test_a_range_past_today_is_refreshed_the_next_day(tmp_path, downloads, monkeypatch):
    monkeypatch.setattr(loader, "_today", lambda: pd.Timestamp("2024-06-03"))
    _load(tmp_path, "2020-01-01", "2030-01-01")
    _load(tmp_path, "2020-01-01", "2030-01-01")
    assert len(downloads) == 1
    monkeypatch.setattr(loader, "_today", lambda: pd.Timestamp("2024-06-04"))
    _load(tmp_path, "2020-01-01", "2030-01-01")
    assert len(downloads) == 2
