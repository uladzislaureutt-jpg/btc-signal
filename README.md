# BTC Signal Core 0.4.9

Сервис формирует редкие торговые сигналы по `BTCUSDT perpetual`:

- направление: `LONG` или `SHORT`;
- цена входа по текущему рынку после подтверждения;
- первоначальный стоп-лосс;
- два ценовых ориентира TP1/TP2;
- момент включения и дистанция ATR-трейлинга.

Сервис не рассчитывает долю капитала и не исполняет ордера автоматически.

## Рабочая логика

Сигнал строится только по завершённой 4H-свече:

- `LONG`: закрытие выше максимума предыдущих 20 свечей и два закрытия подряд выше EMA200;
- `SHORT`: закрытие ниже минимума предыдущих 20 свечей и ниже EMA200;
- `EARLY LONG`: пробой максимума закрытий последних 6 свечей минимум на 0,25 ATR **и одновременно** рост минимум на 1 ATR за 3 свечи, минимум 2 повышающихся закрытия, 2 закрытия подряд выше EMA200 и расстояние от EMA200 не менее 0,25 ATR;
- `EARLY SHORT`: зеркально — пробой минимума закрытий последних 6 свечей минимум на 0,25 ATR **и одновременно** падение минимум на 1 ATR за 3 свечи, минимум 2 понижающихся закрытия, 2 закрытия подряд ниже EMA200 и расстояние от EMA200 не менее 0,25 ATR;
- `FAST TREND`: для сильного импульса не ждёт второго EMA-close — требуется пробой close-level минимум на 0,5 ATR, движение минимум на 1,5 ATR за 3 свечи, 3 последовательных закрытия по направлению и расстояние от EMA200 минимум 0,25 ATR;
- вход: текущая цена perpetual после подтверждённого пробоя;
- стоп: 2 ATR(4H) от входа;
- TP1/TP2: структурные ориентиры по Fibonacci доминирующего 30-дневного 4H swing; слишком близкие уровни пропускаются, TP1 должен давать не менее 1R, TP2 — не менее 1.5R;
- новый вход не выдаётся поздно в коррекции, если после прохождения 50% swing до следующего Fibonacci-уровня остаётся меньше 1,5 ATR;
- если структура не даёт минимум 1R для TP1 и 1.5R для TP2 относительно ATR-стопа, обычный/ EARLY сигнал отклоняется; FAST TREND не блокируется промежуточным Fibonacci-уровнем — структура только корректирует цели;
- повторный сигнал того же направления требует завершения предыдущего торгового эпизода;
- смена направления через EARLY-сигнал требует directional reset: 2 закрытия по другую сторону EMA200, подтверждённый momentum и расстояние от EMA200 минимум 0,5 ATR; обычный 20-bar breakout может сменить направление без этого ограничения;
- основной выход: trailing stop 3 ATR после движения на 1 ATR в прибыль;
- сигнал отменяется, если риск до стопа меньше чем в 4 раза превышает принятые round-trip издержки;
- устаревший пробой не отправляется.

TP1 и TP2 — структурные ориентиры: они учитывают Fibonacci-уровни, но не заменяют основной ATR trailing stop. Диагностика перед сохранением очищается от `NaN/Infinity`, поэтому отсутствие следующего Fibonacci-уровня не может уронить production-run. `EARLY LONG` и `EARLY SHORT` являются строго подтверждёнными оперативными overlay и не изменяет замороженный исследовательский движок 0.3.0.

Основной источник — Binance USD-M Futures; резервные perpetual-источники — Bybit Linear и OKX Swap. Последний технический fallback — официальный market-data endpoint Binance Spot: он используется только если derivatives API недоступны. Свечи и текущая цена одного расчёта всегда берутся с одной площадки, а фактический источник указан в сигнале.

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.lock
pip install --no-deps -e .
pytest -q
btc-signal live --dry-run
```

Без `--dry-run` новый сигнал сохраняется в Supabase/SQLite и отправляется в Telegram. Нейтральные состояния не отправляются.

`WATCH` сообщает о сильном движении против EMA200, подтверждённом на закрытии 4H. Уведомление не содержит цены входа, стопа или целей. Флаг `--no-watch` отключает эти уведомления.

## GitHub Actions

Workflow **BTC trend signal** запускается:

- через внешний диспетчер спустя 7 минут после закрытия каждой 4H-свечи UTC;
- через резервное расписание GitHub Actions с целевым смещением 17 минут;
- вручную через `Actions → BTC trend signal → Run workflow`.

Для рабочего запуска нужны secrets:

- `TELEGRAM_BOT_TOKEN`;
- `TELEGRAM_CHAT_ID`;
- `SUPABASE_URL`;
- `SUPABASE_SECRET_KEY`.

SQL-схема находится в `supabase/migrations/0001_btc_signal.sql`.

## Формат сообщения

```text
BTCUSDT PERPETUAL · LONG/SHORT
Вход
Стоп-лосс
TP1 (2R)
TP2 (3R)
Уровень пробоя 4H
Цена включения трейлинга
Дистанция трейлинга
Источник и время подтверждения
```

## Исследовательские команды

Предыдущие backtest-модули сохранены для воспроизводимости:

```bash
btc-signal trend-v030-backtest
btc-signal trend-backtest
btc-signal short-backtest
btc-signal backtest --days 240
```

Рабочий `live` больше не использует прежний контртрендовый движок отскока от уровня. Он оставлен только как исторический исследовательский код.

Это программный генератор сигналов, а не персональная финансовая рекомендация.


### Operational entry-stage gates (0.4.2)

EARLY LONG/SHORT are suppressed when the completed 4H close is more than 3 ATR from EMA200, or the live entry is less than 1 ATR from the prior 20-bar / 180-bar high or low in the trade direction. The limits are applied **only to EARLY entries**, leaving frozen 20-bar breakouts and FAST TREND detection unchanged. Near-extreme checks use the latest completed 4H candle and prior highs/lows, never future bars.

Repeated same-side alerts are no longer released simply because 24 hours elapsed. The system examines the last **notified** entry within 30 days and requires a subsequent close-based countertrend pullback of at least 1.25 ATR with two consecutive countertrend closes before another alert in that direction. Opposite-side EARLY/FAST reversal confirmation is retained. The prior 24-hour time-based same-side suppression is replaced, not stacked. This entry-stage protection is an operational hypothesis and **has not been proven profitable by the frozen research backtests**.


### Exceptional 4H moves (operational release 0.4.3)

Two **additional**, symmetric live entry routes prevent one-candle crashes and
post-consolidation breakouts from falling through the old 3-consecutive-closes
and absolute 3-ATR EMA gates:

- `crash_impulse_long/short`: one closed 4H close-to-close move >= 2.0 ATR,
  real candle body >= 1.25 ATR, close in the extreme 30% of the candle, EMA
  separation >= 0.25 ATR. The *previous* candle must not already have been
  stretched > 3 ATR from its EMA. No three-bar streak is necessary.
- `base_breakout_long/short`: six previous closes inside a 1.25 ATR range,
  fresh 6-bar close-level breakout >= 0.8 ATR, >= 1.25 ATR 3-bar momentum,
  at least two directional closes and two bars on the appropriate EMA side.
  The current distance to EMA may exceed 3 ATR only on this confirmed new base.
- **Both routes** refuse a new entry closer than 1 ATR to an old 20/180-bar
  extreme in the trade direction, more than 0.75 ATR beyond the prior
  20-bar wick extreme, or more than 0.6 ATR away from the last closed price.
  Fibonacci is still used to construct targets and the ATR stop is unchanged.
- Frozen research 20-bar Donchian signals, ordinary EARLY stage checks, and
  the original multi-candle FAST rules remain intact. These new live filters
  are **not** supported by an independently validated historical return study.

### Renewed breakouts and countertrend alerts (0.4.4)

A confirmed 20-bar breakout can start a new same-direction episode from a
fresh six-candle consolidation formed after the last notified entry. It must
meet the base momentum and range thresholds, close in the directional 30% of
the candle, and pass the live-price drift and prior-extreme checks. The fresh
entry must be beyond the 20-bar level by at most 1.75 ATR. Elapsed time alone
does not release a same-direction episode.

`WATCH` is emitted on the first three consecutive directional closes after a
local swing of at least 3 ATR, with at least 2.5 ATR recovered from the
extreme, 1.5 ATR momentum and a 0.25 ATR close-level breakout against EMA200.
It is informational and does not reset the history of notified entries.

### Missed scheduler slot diagnostics

The external dispatcher at four-hour candle close + 7 minutes stays primary.
The existing GitHub native fallback is now offset to close + 17 minutes
(`17 */4 * * *`), **without an additional schedule**. On the next successful
live execution, if a previous 4H record is missing in Supabase/SQLite, the
runner emits a GitHub Actions warning and includes a `coverage` diagnostic
in the stored decision. It never sends retroactive entry signals. GitHub's
native scheduler is best-effort and cannot guarantee recovery from a missed
external dispatch; availability must still be monitored.

### Сопровождение и контртрендовый WATCH (0.4.6)

Система сохраняет каждый первоначально отправленный торговый сигнал без изменений.
Для **последнего отправленного сигнала** она проверяет завершённые 4H-свечи после
момента уведомления и ведёт отдельную таблицу `btc_signal_events` (миграция 0002):

- TP1 и TP2: разовое уведомление о **касании ценового ориентира**, не об исполнении.
- Трейлинг активируется по закрытию свечи, прошедшему 1 ATR в пользу направления.
  Трейлинг-уровень рассчитывается по лучшему закрытию и 3 ATR и действует
  с **следующей** свечи; назад уровень не передвигается.
- Касание первоначального/трейлинг-стопа завершает *расчётный сценарий*.
  Если стоп и цель были в диапазоне одной свечи, порядок неизвестен:
  фиксируется неоднозначное завершение, а не прибыль.
- Закрытый сценарий больше не блокирует **новый независимый сигнал** того же
  направления. Повторный вход всё равно должен пройти текущие проверки
  Donchian/FAST/BASE, качества входа и cooldown.
- При первом включении сопровождения прошлые TP/стопы индексируются
  **без отправки задним числом**. Новые события дедуплицируются по
  исходному сигналу и виду события. Нет ни автоторговли, ни данных об исполнении
  ордера/фактическом результате сделки.
- Более ранний WATCH теперь проверяет первые два последовательных 4H-закрытия
  против EMA200 при движении от локального экстремума не менее 1,5 ATR,
  наличии предыдущего swing не менее 2,5 ATR и пробоя close-уровня от 0,2 ATR.
  Он информационный, не содержит цены входа/SL/TP и не является LONG/SHORT.


### Контртрендовый отскок и надёжность уведомлений (0.4.7)

- WATCH теперь проверяется на протяжении всей непрерывной серии восходящих или
  нисходящих 4H-закрытий (до 12 свечей), а не только на второй или третьей.
  Экстремум определяется из свечей перед началом отскока; на продолжении
  одной волны дедупликация остаётся привязанной к одному экстремуму.
- Отдельный контртрендовый LONG возможен ниже EMA200 только при сильном
  подтверждении: не менее 3 растущих закрытий, swing перед разворотом не менее
  3 ATR, восстановление от дна не менее 2 ATR, пробой 6-bar close high не
  менее 0,8 ATR, импульс за три свечи не менее 1,5 ATR, закрепление выше EMA20
  и близость фактической цены входа к закрытию. Торговый риск рассчитывается
  как 1,5 ATR, TP1 = 1,25R и TP2 = 2R, причем TP2 должен помещаться
  **ниже** более близкого из EMA200 и предыдущего 20-свечного максимума.
  Невыполнение условий означает WATCH (если он подтверждён), но **не сделку**.
- Существующие LONG/SHORT, исходные ATR-стопы и их ранние/FAST/BASE фильтры
  не смягчались. Исследовательский движок не изменён.
- Telegram делает до 3 попыток только для временных сетевых ошибок, HTTP 429
  и HTTP 5xx. Постоянные 4xx не повторяются. Если сообщение сопровождения
  не доставлено, ошибка не отменяет независимый расчёт LONG/SHORT; событие
  остаётся неподтверждённым в базе. Поздние уведомления не рассылаются.
- Telegram sendMessage не имеет полноценного ключа идемпотентности: повтор
  после потери сетевого подтверждения *может* породить двойное сообщение.
  События сопровождения по-прежнему отмечаются доставленными только после
  успешного ответа Telegram.
- Это **операционная гипотеза**: улучшение обнаружения и доставляемости
  проверяется регрессионными тестами, а доходность контртрендового входа
  не доказана независимым бэктестом.


### Core 0.4.8: weak close on a shallow Donchian break

For live 20-bar Donchian LONG/SHORT entries, if the closed candle has broken the prior channel by less than 0.50 ATR, the close must fall within the final 30% of the candle **in the breakout direction**. This veto catches the 28 Dec 2026 4H SHORT entry on the supplied OKX snapshot (0.218 ATR break and 35.2% close-distance from its low). The original channel and entry price checks still apply; FAST / EARLY / BASE / countertrend routes, ATR stops and target logic remain unchanged. The filter is an operational quality hypothesis and must be independently backtested before treating it as a profitability improvement. No historical Telegram messages are replayed.

### Core 0.4.9

Для обычного LONG по каналу Дончиана применяется то же подтверждение EMA200, что и для EARLY LONG (`early_long.ema_confirm_bars`, по умолчанию 2). При первом пересечении система записывает `long_breakout_ema_unconfirmed`. На следующей свече нужен самостоятельный сигнал. Пропущенный вход автоматически не переносится. Это исключает вход 31 декабря 2026 года, но может пропустить быстрый рост. Влияние на доходность не проверено.
