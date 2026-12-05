import pandas as pd

from btc_signal.lifecycle import process_lifecycle, replay_lifecycle
from btc_signal.storage import SQLiteStore, SupabaseStore
from btc_signal.telegram import format_lifecycle_event
from btc_signal.trend_live import _countertrend_watch
from conftest import candles, config


def prepared():
    frame = candles(260, "4h", trend=0)
    frame["open"] = 100.0
    frame["high"] = 104.0
    frame["low"] = 96.0
    frame["close"] = 100.0
    # The originating signal is the close of bar -5.
    frame.loc[frame.index[-4], ["open", "high", "low", "close"]] = [100, 103, 88, 92]
    frame.loc[frame.index[-3], ["open", "high", "low", "close"]] = [92, 96, 79, 84]
    frame.loc[frame.index[-2], ["open", "high", "low", "close"]] = [84, 105, 81, 104]
    frame.loc[frame.index[-1], ["open", "high", "low", "close"]] = [104, 106, 100, 102]
    trade = {
        "dedup_key": "original", "candle_time": frame["close_time"].iloc[-5].isoformat(),
        "side": "short", "price": 100.0, "stop": 110.0,
        "target_1": 90.0, "target_2": 80.0,
        "provider": "okx_swap",
        "payload": {"factors": {
            "volatility": {"atr": 5.0},
            "exit_plan": {"activation_price": 95.0, "trailing_distance_atr": 2.0},
        }},
    }
    return frame, trade


def test_replay_tracks_tp_levels_and_trailing_without_claiming_fills():
    frame, trade = prepared()
    events, state = replay_lifecycle(trade, frame, config())
    kinds = [e["event_type"] for e in events]
    assert kinds == ["tp1", "trailing_activated", "tp2", "trailing_stop"]
    assert state["closed"]
    assert state["terminal_event"] == "trailing_stop"
    message = format_lifecycle_event(events[0])
    assert "исполнения" in message
    assert "SHORT" in message


def test_collision_does_not_count_target_as_filled():
    frame, trade = prepared()
    frame.loc[frame.index[-4], ["high", "low", "close"]] = [111, 78, 88]
    events, state = replay_lifecycle(trade, frame, config())
    assert [e["event_type"] for e in events] == ["ambiguous_stop"]
    assert state["closed"]
    assert "Порядок касания" in format_lifecycle_event(events[0])


def test_history_gap_prevents_false_terminal_event():
    frame, trade = prepared()
    frame = frame.drop(frame.index[-4])
    events, state = replay_lifecycle(trade, frame, config())
    assert events == []
    assert not state["complete"]


def test_bootstrap_does_not_send_historical_events_and_new_milestones_are_once(tmp_path, monkeypatch):
    import btc_signal.lifecycle as lifecycle
    frame, trade = prepared()
    store = SQLiteStore(tmp_path / "btc.db")
    observed = []
    monkeypatch.setattr(lifecycle, "fresh_event", lambda *args, **kwargs: True)
    # Initial deployment: no closed candle after signal; only checkpoint.
    first = process_lifecycle(store, trade, frame.iloc[:-4], config(),
                              frame["close_time"].iloc[-5].isoformat(), observed.append)
    assert first["bootstrapped"]
    assert observed == []
    # One new completed candle: TP1 and activation become eligible.
    current = frame.iloc[:-3]
    process_lifecycle(store, trade, current, config(),
                      current["close_time"].iloc[-1].isoformat(), observed.append)
    assert {e["event_type"] for e in observed} == {"tp1", "trailing_activated"}
    process_lifecycle(store, trade, current, config(),
                      current["close_time"].iloc[-1].isoformat(), observed.append)
    assert len(observed) == 2
    assert store.lifecycle_events("original")
    assert sum(bool(e["notified"]) for e in store.lifecycle_events("original")) == 2


def test_first_deployment_silently_indexes_old_tp_and_terminal(tmp_path, monkeypatch):
    import btc_signal.lifecycle as lifecycle
    frame, trade = prepared()
    store = SQLiteStore(tmp_path / "btc.db")
    seen = []
    monkeypatch.setattr(lifecycle, "fresh_event", lambda *args, **kwargs: True)
    state = process_lifecycle(store, trade, frame, config(),
                              frame["close_time"].iloc[-1].isoformat(), seen.append)
    assert state["closed"] and state["bootstrapped"]
    assert seen == []
    assert {"tp1", "tp2", "trailing_stop", "tracking_started"} <= {
        e["event_type"] for e in store.lifecycle_events("original")
    }


def test_runner_accepts_new_same_side_trade_after_prior_stop_and_not_before(monkeypatch, tmp_path):
    from btc_signal import runner
    from btc_signal.strategy import Decision
    frame = candles(260, "4h", trend=0)
    frame["high"] = frame["close"] + 200
    frame["low"] = frame["close"] - 200
    original_time = frame["close_time"].iloc[-5].isoformat()
    original = Decision(
        timestamp=original_time, state="signal", side="short", score=90,
        price=50000, entry_low=50000, entry_high=50000, stop=51000,
        target_1=48000, target_2=47000, rr=2.0,
        regime="below_ema200", level={"price": 50000}, factors={},
        vetoes=[], provider="okx_swap", strategy_version="0.4.5",
    )
    frame.loc[frame.index[-4], "high"] = 52000
    live = Decision(
        timestamp=frame["close_time"].iloc[-1].isoformat(),
        state="signal", side="short", score=95,
        price=48000, entry_low=48000, entry_high=48000, stop=50000,
        target_1=44000, target_2=42000, rr=2,
        regime="below_ema200", level={"price": 48000},
        factors={"volatility": {"atr": 1000}, "signal_type": {"value": "trend_breakout"}},
        vetoes=[], provider="okx_swap", strategy_version="0.4.6",
    )
    store = SQLiteStore(tmp_path / "btc.db")
    store.save(original, True)
    class Market:
        last_provider = "okx_swap"
        def snapshot(self, **kwargs):
            return {"4h": frame}, 48000.0
    sent = []
    monkeypatch.setattr(runner, "build_market_data", lambda cfg: Market())
    monkeypatch.setattr(runner, "load_config", config)
    monkeypatch.setattr(runner, "build_store", lambda: store)
    monkeypatch.setattr(runner, "evaluate_trend_signal", lambda *args: live)
    monkeypatch.setattr(runner, "send", lambda d: sent.append(d))
    monkeypatch.setattr(runner, "send_lifecycle_event", lambda e: sent.append(e))
    result = runner.run_once()
    assert result.notified and result.decision.state == "signal"
    assert result.decision.factors["lifecycle_monitor"]["closed"]
    assert len(sent) == 1  # bootstrap sends no historical milestone


def test_countertrend_watch_triggers_on_two_confirmed_recovery_closes():
    frame = candles(40, "4h", trend=0)
    frame["ema"] = 60000.0
    frame["atr"] = 1000.0
    closes = [47000, 46000, 44500, 46300, 48300]
    for idx, close in zip(frame.index[-5:], closes):
        frame.loc[idx, "open"] = close
        frame.loc[idx, "close"] = close
        frame.loc[idx, "high"] = close + 500
        frame.loc[idx, "low"] = close - 500
    frame.loc[frame.index[-3], "low"] = 44000
    setup = {"early_long": {"momentum_atr": 1.1, "close_breakout_atr": 0.3}}
    watch = _countertrend_watch(frame, config(), setup)
    assert watch is not None
    assert watch["side"] == "long"
    assert watch["directional_closes"] == 2
    assert watch["pivot_candle_time"] == frame.index[-3].isoformat()
