from __future__ import annotations

import os
import time

import requests

from .strategy import Decision


def _money(value: float | None) -> str:
    return "—" if value is None else f"${value:,.0f}".replace(",", " ")


def format_decision(decision: Decision) -> str:
    watch = decision.factors.get("countertrend_watch")
    if decision.state == "watch" and watch:
        title = "Отскок после падения" if watch["side"] == "long" else "Откат после роста"
        trend = "ниже" if watch["side"] == "long" else "выше"
        return (
            f"<b>BTCUSDT PERPETUAL · WATCH</b>\n\n"
            f"{title} · {watch['recovery_atr']:.1f} ATR(4H)\n"
            f"Экстремум: {_money(watch['pivot_price'])}\n"
            f"Закрытие 4H: {_money(decision.factors['trend']['close'])}\n"
            f"Цена остаётся {trend} EMA200. Торгового входа нет.\n\n"
            f"Источник: {decision.provider or '—'}\n"
            f"Свеча закрыта: {decision.timestamp}"
        )
    side = (decision.side or "—").upper()
    breakout = decision.level or {}
    exit_plan = decision.factors.get("exit_plan", {})
    entry = decision.entry_low
    return (
        f"📈 <b>BTCUSDT PERPETUAL · {side}</b>\n\n"
        f"Вход: <b>{_money(entry)}</b>\n"
        f"Стоп-лосс: <b>{_money(decision.stop)}</b>\n"
        f"TP1: {_money(decision.target_1)}\n"
        f"TP2: {_money(decision.target_2)}\n\n"
        f"Пробой 4H: {_money(breakout.get('price'))}\n"
        f"Трейлинг включить от: {_money(exit_plan.get('activation_price'))}\n"
        f"Дистанция трейлинга: {exit_plan.get('trailing_distance_atr', '—')} ATR(4H)\n"
        f"Источник: {decision.provider or '—'}\n"
        f"Свеча закрыта: {decision.timestamp}\n\n"
        f"<i>Основной выход — трейлинг; TP1/TP2 учитывают ближайшую рыночную структуру. "
        f"Сигнал не исполняет ордер автоматически.</i>"
    )


def _post_message(text: str, timeout: int) -> None:
    """Retry transient Telegram failures; never mark an unsuccessful send delivered.

    A reset after Telegram accepts a message may still create a duplicate,
    because sendMessage has no idempotency key. Attempts stay bounded.
    """
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are required")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = {"chat_id": chat_id, "text": text,
            "parse_mode": "HTML", "disable_web_page_preview": True}
    for attempt in range(3):
        try:
            response = requests.post(url, json=body, timeout=timeout)
            response.raise_for_status()
            return
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout, requests.exceptions.HTTPError) as exc:
            retryable = isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout))
            if isinstance(exc, requests.exceptions.HTTPError):
                status = getattr(exc.response, "status_code", 0)
                retryable = (status == 429 or 500 <= status <= 599)
            if not retryable or attempt == 2:
                raise
            retry_after = 0.0
            response = getattr(exc, "response", None)
            if response is not None and getattr(response, "status_code", 0) == 429:
                try:
                    retry_after = min(5.0, max(0.0, float(response.headers.get("Retry-After", 0))))
                except (TypeError, ValueError):
                    pass
            time.sleep(max(0.6 * (2 ** attempt), retry_after))


def send(decision: Decision, timeout: int = 20) -> None:
    _post_message(format_decision(decision), timeout)



def format_lifecycle_event(event: dict) -> str:
    """Events are observed 4H price touches, never confirmed exchange fills."""
    kind = event["event_type"]
    data = event["payload"]
    titles = {
        "tp1": "TP1 — цена достигла ориентира",
        "tp2": "TP2 — цена достигла ориентира",
        "trailing_activated": "Трейлинг: условие активации подтверждено",
        "initial_stop": "Касание уровня первоначального стопа",
        "trailing_stop": "Касание уровня расчётного трейлинг-стопа",
        "ambiguous_stop": "Стоп и цель внутри одной 4H-свечи",
    }
    title = titles.get(kind, kind)
    level = data.get("level")
    extra = (
        "Порядок касания стопа и TP внутри свечи неизвестен."
        if kind == "ambiguous_stop" else
        "Это контроль ценовых уровней, а не подтверждение исполнения ордера."
    )
    return (
        f"<b>BTCUSDT PERPETUAL · СОПРОВОЖДЕНИЕ</b>\n\n"
        f"{title}\n"
        f"Исходный сигнал: {data['side'].upper()} · {_money(data['entry'])}\n"
        f"Контрольный уровень: {_money(level)}\n"
        f"Свеча 4H: {event['candle_time']}\n"
        f"Исходный сигнал от: {data['signal_time']}\n\n"
        f"<i>{extra}</i>"
    )


def send_lifecycle_event(event: dict, timeout: int = 20) -> None:
    _post_message(format_lifecycle_event(event), timeout)
