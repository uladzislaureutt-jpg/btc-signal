"""Regression coverage for extended countertrend recovery and delivery isolation."""
import pandas as pd
import requests

from btc_signal.strategy import Decision
from btc_signal.telegram import send, send_lifecycle_event
from btc_signal.trend_live import _countertrend_watch, _countertrend_long_entry
from conftest import candles, config


def recovery_frame():
    frame = candles(260, "4h", trend=0)
    frame["close"] = 48000.0
    frame["open"] = 48000.0
    frame["high"] = 48500.0
    frame["low"] = 47500.0
    frame["ema"] = 56000.0
    frame["atr"] = 1500.0
    # Pre-swing resistance: 8 ATR above the reversal low.
    frame.loc[frame.index[-13], "high"] = 57000.0
    closes = [54000, 51500, 48000, 46000, 46300, 46600, 47000, 50550]
    for idx, close in zip(frame.index[-len(closes):], closes):
        frame.loc[idx, ["open", "close"]] = [close - 250, close]
        frame.loc[idx, "high"] = close + 250
        frame.loc[idx, "low"] = close - 500
    # Keep the rebound low stable across 4th and 5th rising closes.
    frame.loc[frame.index[-5], "low"] = 45500.0
    return frame


def test_watch_waits_for_sufficient_momentum_even_on_fourth_recovery_close():
    frame = recovery_frame()
    # Three rising closes, but momentum not yet confirmed.
    early = _countertrend_watch(
        frame.iloc[:-1], config(), {
            "early_long": {"momentum_atr": 0.60, "close_breakout_atr": 0.20},
        },
    )
    assert early is None
    factors = {"early_long": {"momentum_atr": 1.97, "close_breakout_atr": 1.25}}
    later = _countertrend_watch(frame, config(), factors)
    assert later is not None
    assert later["side"] == "long"
    assert later["directional_closes"] == 4
    assert later["confirmation_after_bar_three"]
    assert later["recovery_atr"] >= 1.5


def test_watch_retains_pivot_identity_across_continued_rise():
    frame = recovery_frame()
    factors = {"early_long": {"momentum_atr": 1.97, "close_breakout_atr": 1.25}}
    first = _countertrend_watch(frame, config(), factors)
    assert first is not None
    next_index = frame.index[-1] + pd.Timedelta(hours=4)
    future = frame.iloc[-1].copy()
    future["close"] = 51300.0
    future["high"] = 51600.0
    future["low"] = 49900.0
    future["close_time"] = next_index + pd.Timedelta(hours=4) - pd.Timedelta(milliseconds=1)
    frame.loc[next_index] = future
    second = _countertrend_watch(frame, config(), factors)
    assert second is not None
    assert second["pivot_candle_time"] == first["pivot_candle_time"]
    from btc_signal.strategy import Decision
    def key(watch):
        return Decision(
            timestamp="2026-12-09T15:59:59+00:00", state="watch",
            side=None, score=0, price=50550, entry_low=None, entry_high=None,
            stop=None, target_1=None, target_2=None, rr=None,
            regime="countertrend_watch", level=None,
            factors={"countertrend_watch": watch}, vetoes=[],
            strategy_version="0.4.7",
        ).dedup_key
    assert key(first) == key(second)


def _countertrend_context(ema200=56000.0, resistance=57000.0):
    frame = recovery_frame()
    frame["ema"] = ema200
    frame.loc[frame.index[-13], "high"] = resistance
    # Strong final close, green candle body, and elevated local recovery.
    frame.loc[frame.index[-1], "open"] = 48800.0
    frame.loc[frame.index[-1], "low"] = 48700.0
    frame.loc[frame.index[-1], "high"] = 51200.0
    frame.loc[frame.index[-1], "close"] = 51000.0
    watch = {
        "side": "long", "pivot_price": 45500.0, "pivot_candle_time": frame.index[-5].isoformat(),
        "directional_closes": 4, "prior_swing_atr": 5.0, "recovery_atr": 3.65,
    }
    factors = {
        "early_long": {"momentum_atr": 2.0, "close_breakout_atr": 1.2},
        "volatility": {"atr": 1500.0, "period": 14},
        "trend": {"close": 51000.0, "ema": ema200, "period": 200},
    }
    return frame, watch, factors


def test_separate_countertrend_long_has_entry_stop_targets():
    frame, watch, factors = _countertrend_context()
    signal_time = frame["close_time"].iloc[-1]
    trade, diagnostic = _countertrend_long_entry(
        frame, config(), 51020.0, watch, factors,
        pd.Timestamp(signal_time), "okx_swap",
    )
    assert trade is not None, diagnostic
    assert trade.state == "signal" and trade.side == "long"
    assert trade.factors["signal_type"]["value"] == "countertrend_reversal_long"
    assert trade.stop < trade.price < trade.target_1 < trade.target_2
    assert trade.target_2 < diagnostic["resistance_ceiling"]
    assert trade.factors["exit_plan"]["activation_price"] > trade.price


def test_countertrend_long_does_not_buy_immediately_below_resistance():
    frame, watch, factors = _countertrend_context(ema200=53200.0, resistance=57000.0)
    trade, diag = _countertrend_long_entry(
        frame, config(), 51020.0, watch, factors,
        pd.Timestamp(frame["close_time"].iloc[-1]), "okx_swap",
    )
    assert trade is None
    assert "insufficient_resistance_room" in diag["reasons"]


def test_countertrend_long_blocks_weak_rebound_without_recent_breakout():
    frame, watch, factors = _countertrend_context()
    factors["early_long"]["momentum_atr"] = 0.2
    trade, diag = _countertrend_long_entry(
        frame, config(), 51020.0, watch, factors,
        pd.Timestamp(frame["close_time"].iloc[-1]), "okx_swap",
    )
    assert trade is None
    assert "insufficient_momentum" in diag["reasons"]


def test_countertrend_long_does_not_chase_high_slippage():
    frame, watch, factors = _countertrend_context()
    trade, diag = _countertrend_long_entry(
        frame, config(), 52200.0, watch, factors,
        pd.Timestamp(frame["close_time"].iloc[-1]), "okx_swap",
    )
    assert trade is None
    assert "breakout_reclaimed_or_stale" in diag["reasons"]


def test_bounded_telegram_retries_connection_reset_then_success(monkeypatch):
    from btc_signal import telegram
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "unit-test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat")
    delays = []
    monkeypatch.setattr(telegram.time, "sleep", delays.append)
    calls = []
    class Success:
        def raise_for_status(self):
            return None
    def fake_post(*args, **kwargs):
        calls.append(kwargs["json"])
        if len(calls) < 3:
            raise requests.exceptions.ConnectionError("connection reset")
        return Success()
    monkeypatch.setattr(telegram.requests, "post", fake_post)
    telegram._post_message("TEST", 1)
    assert len(calls) == 3
    assert delays == [0.6, 1.2]


def test_telegram_does_not_retry_permanent_4xx(monkeypatch):
    from btc_signal import telegram
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "unit-test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat")
    times = []
    class Rejected:
        status_code = 400
        def raise_for_status(self):
            response = requests.Response()
            response.status_code = 400
            raise requests.HTTPError("bad request", response=response)
    monkeypatch.setattr(telegram.requests, "post", lambda *args, **kwargs: times.append(1) or Rejected())
    import pytest
    with pytest.raises(requests.HTTPError):
        telegram._post_message("TEST", 1)
    assert len(times) == 1


def test_failed_lifecycle_message_does_not_prevent_new_trade(monkeypatch):
    from btc_signal import runner
    frame = candles(260, "4h", trend=0)
    closed = frame["close_time"].iloc[-1].isoformat()
    prior = frame["close_time"].iloc[-24].isoformat()
    decision = Decision(
        timestamp=closed, state="signal", side="long", score=90,
        price=51000, entry_low=51000, entry_high=51000,
        stop=49000, target_1=53500, target_2=56000, rr=2.5,
        regime="countertrend_reversal_below_ema200",
        level={"type": "countertrend_reversal", "bars": 6, "price": 50500},
        factors={"volatility": {"atr": 1200}, "signal_type": {"value": "countertrend_reversal_long"}},
        vetoes=[], strategy_version="0.4.7",
    )
    class Market:
        last_provider = "okx_swap"
        def snapshot(self, **kwargs):
            return {"4h": frame}, 51000
    class Store:
        saved = None
        def last_notified_trade(self, t, h):
            return {"side": "short", "candle_time": prior, "dedup_key": "prev"}
        def most_recent_notified_signal(self, t, h):
            return {"side": "short", "candle_time": prior}
        def most_recent_candle_before(self, t):
            return None
        def seen(self, key):
            return False
        def cooldown_active(self, t, h):
            return False
        def save(self, decision, notified):
            self.saved = (decision, notified)
    store = Store()
    sent = []
    monkeypatch.setattr(runner, "build_market_data", lambda cfg: Market())
    monkeypatch.setattr(runner, "load_config", config)
    monkeypatch.setattr(runner, "build_store", lambda: store)
    monkeypatch.setattr(runner, "evaluate_trend_signal", lambda *args: decision)
    monkeypatch.setattr(runner, "process_lifecycle", lambda *args: (_ for _ in ()).throw(requests.ConnectionError()))
    monkeypatch.setattr(runner, "send", sent.append)
    result = runner.run_once()
    assert result.notified
    assert len(sent) == 1
    assert store.saved[1] is True
    assert result.decision.factors["lifecycle_monitor"]["reason"] == "lifecycle_delivery_failed"
