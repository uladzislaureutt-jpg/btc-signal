"""Causal, informational lifecycle of a notified 4H signal; never an order fill."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from .indicators import atr as calculate_atr


TERMINAL = frozenset({"initial_stop", "trailing_stop", "ambiguous_stop"})
MILESTONES = TERMINAL | frozenset({"tp1", "tp2", "trailing_activated"})


def utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def make_event(key: str, kind: str, candle: str, payload: dict) -> dict:
    return {"signal_key": key, "event_type": kind, "candle_time": utc(candle).isoformat(),
            "payload": payload, "notified": False}


def replay_lifecycle(trade: dict, frame: pd.DataFrame, config: dict) -> tuple[list[dict], dict]:
    """Only closed candles AFTER initial signal, with prior-bar trailing stops."""
    start = utc(trade["candle_time"])
    frame = frame.sort_index().copy()
    if frame.empty:
        return [], {"complete": False, "reason": "no_ohlc"}
    if "close_time" in frame:
        closes = pd.to_datetime(frame["close_time"], utc=True)
    else:
        closes = pd.Series(pd.to_datetime(frame.index, utc=True) + pd.Timedelta(hours=4)
                           - pd.Timedelta(milliseconds=1), index=frame.index)
    observed = frame.loc[closes > start]
    times = closes.loc[closes > start]
    if observed.empty:
        return [], {"complete": True, "closed": False, "reason": "no_new_candles"}
    if abs((times.iloc[0] - start).total_seconds() - 14400) > 1:
        return [], {"complete": False, "reason": "missing_start_history"}
    if not times.diff().iloc[1:].eq(pd.Timedelta(hours=4)).all():
        return [], {"complete": False, "reason": "history_gap"}
    side = trade["side"]
    if side not in ("long", "short"):
        return [], {"complete": False, "reason": "invalid_side"}
    direction = 1 if side == "long" else -1
    entry, stop, tp1, tp2 = (float(trade[k]) for k in ("price", "stop", "target_1", "target_2"))
    fields = (trade.get("payload") or {}).get("factors") or {}
    initial_atr = float((fields.get("volatility") or {}).get("atr") or abs(entry-stop)/2)
    plan = fields.get("exit_plan") or {}
    activation = float(plan.get("activation_price") or entry + direction*initial_atr)
    distance = float(plan.get("trailing_distance_atr") or config["trend_bidirectional"]["trailing_atr"])
    if not all(math.isfinite(x) and x > 0 for x in (entry, stop, tp1, tp2, initial_atr, activation, distance)):
        return [], {"complete": False, "reason": "invalid_levels"}
    atr_values = calculate_atr(frame, int(config["trend_bidirectional"]["atr_period"]))
    active = False
    trailing = stop
    best = entry
    seen = set()
    events = []
    key = trade["dedup_key"]

    def emit(kind, when, **fields):
        if kind in seen:
            return
        seen.add(kind)
        events.append(make_event(key, kind, when, {
            "signal_time": start.isoformat(), "side": side, "entry": entry,
            "provider": trade.get("provider"), **fields,
        }))

    for (idx, bar), end in zip(observed.iterrows(), times):
        when = utc(end).isoformat()
        low, high, close = (float(bar[k]) for k in ("low", "high", "close"))
        if not all(math.isfinite(x) for x in (low, high, close)):
            return [], {"complete": False, "reason": "invalid_bar"}
        active_stop = trailing if active else stop
        stopped = low <= active_stop if side == "long" else high >= active_stop
        hit1 = high >= tp1 if side == "long" else low <= tp1
        hit2 = high >= tp2 if side == "long" else low <= tp2
        if stopped:
            ambiguous = (hit1 and "tp1" not in seen) or (hit2 and "tp2" not in seen)
            kind = "ambiguous_stop" if ambiguous else ("trailing_stop" if active else "initial_stop")
            emit(kind, when, level=active_stop, bar_high=high, bar_low=low,
                 tp1_touched=hit1, tp2_touched=hit2)
            break
        if hit1:
            emit("tp1", when, level=tp1)
        if hit2:
            emit("tp2", when, level=tp2)
        best = max(best, close) if side == "long" else min(best, close)
        if not active and direction * (close - activation) >= 0:
            active = True
            emit("trailing_activated", when, level=activation, closing_price=close)
        if active:
            current_atr = float(atr_values.loc[idx])
            if math.isfinite(current_atr) and current_atr > 0:
                candidate = best - direction * distance * current_atr
                trailing = max(trailing, candidate) if side == "long" else min(trailing, candidate)

    terminal = next((event for event in events if event["event_type"] in TERMINAL), None)
    return events, {
        "complete": True, "closed": terminal is not None,
        "terminal_event_time": terminal["candle_time"] if terminal else None,
        "terminal_event": terminal["event_type"] if terminal else None,
        "trailing_active": active,
        "trailing_stop": trailing if active else None,
        "events": [event["event_type"] for event in events],
    }


def fresh_event(event: dict, current_close: str, max_minutes: int) -> bool:
    now = utc(datetime.now(timezone.utc))
    when = utc(event["candle_time"])
    return when == utc(current_close) and pd.Timedelta(0) <= now - when <= pd.Timedelta(minutes=max_minutes)


def process_lifecycle(store, trade: dict, frame: pd.DataFrame, config: dict,
                      latest_close: str, notify) -> dict:
    """Bootstrap past milestones without Telegram; notify each new milestone once."""
    calculated, result = replay_lifecycle(trade, frame, config)
    if not result.get("complete"):
        return result
    key = trade["dedup_key"]
    existing = {item["event_type"]: item for item in store.lifecycle_events(key)}
    initialized = "tracking_started" in existing
    for event in calculated:
        kind = event["event_type"]
        if kind not in existing:
            store.record_lifecycle_event(event)
            existing[kind] = event
        if (initialized and kind in MILESTONES and not existing[kind].get("notified")
                and fresh_event(event, latest_close, int(config.get("lifecycle", {}).get("max_event_age_minutes", 75)))):
            notify(event)
            store.mark_lifecycle_notified(key, kind)
            existing[kind]["notified"] = True
    if not initialized:
        store.record_lifecycle_event(make_event(key, "tracking_started", latest_close, {
            "bootstrap_only": True, "note": "Previously closed candles recorded silently",
        }))
        result["bootstrapped"] = True
    return result
