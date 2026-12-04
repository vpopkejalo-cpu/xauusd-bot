"""
Модуль индивидуального риск-менеджмента (Risk Management) и микроструктурных фильтров рынка.
Реализует специализированную логику под каждый из 6 активов:
- XAU/USD (Золото)
- XAG/USD (Серебро)
- GBP/USD (Британский фунт)
- TECH100 (Nasdaq 100)
- BRENT (Сырая нефть)
- NATGAS (Природный газ)

Включает:
1. Индивидуальные торговые сессии (активные часы по GMT).
2. Пороги ADX для отсечения флэта / боковика.
3. Индивидуальные параметры TP/SL по ATR с учетом специфики инструмента.
4. Аварийный Kill Switch для защиты депозита от серийных стопов и дневной просадки.
"""

from datetime import datetime, timezone
import logging
import math
import time
from typing import Tuple, Dict, Any, Optional, List
import pandas as pd

from config import (
    MAX_PYRAMID_POSITIONS,
    ALLOW_HIGH_CONFIDENCE_AVERAGING,
    AVERAGING_MIN_PROBABILITY,
    MAX_AVERAGING_POSITIONS,
    FILTER_ASIAN_SESSION,
    ASIAN_SESSION_START_HOUR,
    ASIAN_SESSION_END_HOUR,
    KILL_SWITCH_MAX_CONSECUTIVE_LOSSES,
    KILL_SWITCH_MAX_DAILY_SIGNALS,
    KILL_SWITCH_MAX_DAILY_LOSS,
    DEMO_MODE,
)

logger = logging.getLogger(__name__)


# -------------------------------------------------------------
# ИНДИВИДУАЛЬНЫЕ ПРОФИЛИ ТОРГОВЫХ АКТИВОВ
# -------------------------------------------------------------
ASSET_PROFILES: Dict[str, Dict[str, Any]] = {
    "XAU/USD": {
        "name": "Gold",
        "category": "Precious Metals",
        "active_hours_gmt": (7, 21),       # Лондон + Нью-Йорк
        "min_adx": 20.0,                   # Требуется развитие направленного движения
        "min_probability": 0.64,
        "sl_atr_mult": 1.8,
        "tp_atr_mult": 2.4,                # R:R = 1:1.33
        "min_sl_dist": 5.0,
        "min_tp_dist": 6.5,
        "max_signals_per_day": 3,
        "cooldown_minutes": 45,
        "strict_ema200": True,
        "notes": "Высокая ликвидность на Лондоне/Нью-Йорке. Ночные азиатские шпильки блокируются."
    },
    "XAG/USD": {
        "name": "Silver",
        "category": "Precious Metals (High Beta)",
        "active_hours_gmt": (7, 21),
        "min_adx": 22.0,                   # Серебро требует более явного тренда
        "min_probability": 0.65,
        "sl_atr_mult": 2.0,                # Более широкий стоп из-за агрессивных теней свечей
        "tp_atr_mult": 2.6,                # R:R = 1:1.30
        "min_sl_dist": 0.28,
        "min_tp_dist": 0.40,
        "max_signals_per_day": 3,
        "cooldown_minutes": 50,
        "strict_ema200": True,
        "notes": "Высокая волатильность (бета выше золота в 2 раза). Защищен от ложного сбития стопа."
    },
    "GBP/USD": {
        "name": "GBP/USD",
        "category": "Forex Major",
        "active_hours_gmt": (7, 17),       # Строго европейская и начало американской сессии
        "min_adx": 18.0,                   # Форекс развивает устойчивые тренды при среднем ADX
        "min_probability": 0.62,
        "sl_atr_mult": 1.6,
        "tp_atr_mult": 2.2,                # R:R = 1:1.37
        "min_sl_dist": 0.0020,
        "min_tp_dist": 0.0028,
        "max_signals_per_day": 2,
        "cooldown_minutes": 60,
        "strict_ema200": True,
        "notes": "Торгуется строго во время работы Лондона. В Азии и поздним вечером — глухой боковик."
    },
    "EUR/USD": {
        "name": "EUR/USD", "category": "Forex Major", "active_hours_gmt": (7, 17),
        "min_adx": 18.0, "min_probability": 0.62, "sl_atr_mult": 1.6, "tp_atr_mult": 2.2,
        "min_sl_dist": 0.0015, "min_tp_dist": 0.0022, "pip_size": 0.0001,
        "max_signals_per_day": 2, "cooldown_minutes": 60, "strict_ema200": True,
        "notes": "Начальный профиль основной валютной пары; параметры не оптимизированы на будущих результатах."
    },
    "AUD/USD": {
        "name": "AUD/USD", "category": "Forex Major", "active_hours_gmt": (22, 12),
        "min_adx": 18.0, "min_probability": 0.62, "sl_atr_mult": 1.6, "tp_atr_mult": 2.2,
        "min_sl_dist": 0.0015, "min_tp_dist": 0.0022, "pip_size": 0.0001,
        "max_signals_per_day": 2, "cooldown_minutes": 60, "strict_ema200": True,
        "notes": "Начальный профиль с азиатско-тихоокеанскими часами; параметры не оптимизированы."
    },
    "USD/JPY": {
        "name": "USD/JPY", "category": "Forex Major", "active_hours_gmt": (0, 12),
        "min_adx": 18.0, "min_probability": 0.62, "sl_atr_mult": 1.6, "tp_atr_mult": 2.2,
        "min_sl_dist": 0.20, "min_tp_dist": 0.28, "pip_size": 0.01,
        "max_signals_per_day": 2, "cooldown_minutes": 60, "strict_ema200": True,
        "notes": "JPY котируется с шагом 0.01; оценка лота предполагает стандартный FX-контракт."
    },
    "TECH100": {
        "name": "USA Tech 100 (Nasdaq)",
        "category": "Equity Index",
        "active_hours_gmt": (13, 21),      # Премаркет США и регулярная сессия Wall Street
        "min_adx": 22.0,
        "min_probability": 0.65,
        "sl_atr_mult": 1.8,
        "tp_atr_mult": 2.5,                # R:R = 1:1.38
        "min_sl_dist": 45.0,
        "min_tp_dist": 65.0,
        "max_signals_per_day": 3,
        "cooldown_minutes": 45,
        "strict_ema200": True,
        "notes": "Американский индекс. Торговля ночью или утром бесполезна — ждем открытия США."
    },
    "BRENT": {
        "name": "Brent Crude Oil",
        "category": "Energy Commodity",
        "active_hours_gmt": (7, 20),
        "min_adx": 22.0,
        "min_probability": 0.65,
        "sl_atr_mult": 1.8,
        "tp_atr_mult": 2.4,                # R:R = 1:1.33
        "min_sl_dist": 0.80,
        "min_tp_dist": 1.20,
        "max_signals_per_day": 2,
        "cooldown_minutes": 60,
        "strict_ema200": True,
        "notes": "Сырая нефть. Трендовый актив с чувствительностью к геополитике и запасам EIA."
    },
    "NATGAS": {
        "name": "Natural Gas",
        "category": "Volatile Commodity",
        "active_hours_gmt": (13, 19),      # Пиковые ликвидные часы американского газового хаба
        "min_adx": 25.0,                   # СТРОГИЙ фильтр: никаких сделок без мощного импульса!
        "min_probability": 0.70,           # СТРОГИЙ фильтр: уверенность модели не менее 70%
        "sl_atr_mult": 2.2,                # Широкий запас под спред CFD и гэпы
        "tp_atr_mult": 3.0,                # R:R = 1:1.36
        "min_sl_dist": 0.08,
        "min_tp_dist": 0.12,
        "max_signals_per_day": 2,
        "cooldown_minutes": 75,
        "strict_ema200": True,
        "notes": "Экстремально волатильный актив (widow-maker). Вход только при безупречном сетапе."
    }
}


def get_asset_profile(symbol: str) -> Dict[str, Any]:
    """
    Возвращает профиль настроек для указанного актива с поддержкой алиасов.
    Неизвестный символ вызывает ошибку, чтобы случайно не применить настройки другого рынка.
    """
    sym = symbol.strip().upper()

    # Алиасы
    if sym in ("XAU/USD", "GOLD", "XAU"):
        key = "XAU/USD"
    elif sym in ("XAG/USD", "SILVER", "SLV", "XAG"):
        key = "XAG/USD"
    elif sym in ("GBP/USD", "GBPUSD", "CABLE"):
        key = "GBP/USD"
    elif sym in ("EUR/USD", "EURUSD"):
        key = "EUR/USD"
    elif sym in ("AUD/USD", "AUDUSD"):
        key = "AUD/USD"
    elif sym in ("USD/JPY", "USDJPY", "USD/GPY"):
        key = "USD/JPY"
    elif sym in ("TECH100", "QQQ", "NAS100", "US100", "NDX"):
        key = "TECH100"
    elif sym in ("BRENT", "XBR/USD", "BNO", "OIL", "CRUDE"):
        key = "BRENT"
    elif sym in ("NATGAS", "NG=F", "GAS", "UNG"):
        key = "NATGAS"
    else:
        key = sym

    if key not in ASSET_PROFILES:
        raise ValueError(f"Неизвестный торговый инструмент: {symbol}")
    return ASSET_PROFILES[key]


def is_market_open(check_time: Optional[datetime] = None) -> Tuple[bool, str]:
    """
    Проверяет, открыт ли глобальный рынок металлов/сырья/форекс.
    Закрывается в пятницу в 21:00 GMT и открывается в воскресенье в 22:00 GMT.
    """
    if check_time is None:
        check_time = datetime.now(timezone.utc)

    weekday = check_time.weekday()
    hour = check_time.hour

    if weekday == 5:  # Суббота
        return False, "Рынок закрыт на выходные (Суббота)"
    if weekday == 4 and hour >= 21:  # Пятница вечер
        return False, "Рынок закрыт на выходные (Пятница вечер)"
    if weekday == 6 and hour < 22:  # Воскресенье до открытия
        return False, "Рынок закрыт на выходные (Воскресенье до открытия)"

    return True, "Рынок открыт"


def is_asian_session(check_time: Optional[datetime] = None) -> bool:
    """Проверяет интервал Азиатской сессии (23:00 - 08:00 GMT)."""
    if not FILTER_ASIAN_SESSION:
        return False

    if check_time is None:
        check_time = datetime.now(timezone.utc)

    hour = check_time.hour
    if ASIAN_SESSION_START_HOUR > ASIAN_SESSION_END_HOUR:
        if hour >= ASIAN_SESSION_START_HOUR or hour < ASIAN_SESSION_END_HOUR:
            return True
    else:
        if ASIAN_SESSION_START_HOUR <= hour < ASIAN_SESSION_END_HOUR:
            return True
    return False


def get_current_trading_session_name(check_time: Optional[datetime] = None) -> str:
    """Возвращает название текущей торговой сессии по GMT."""
    if check_time is None:
        check_time = datetime.now(timezone.utc)
    hour = check_time.hour

    if 7 <= hour < 12:
        return "Европейская (Лондон) 🇪🇺"
    elif 12 <= hour < 17:
        return "Лондон + Нью-Йорк (Максимальная активность) 🇪🇺🇺🇸"
    elif 17 <= hour < 21:
        return "Американская (Нью-Йорк) 🇺🇸"
    elif 21 <= hour < 23:
        return "Тихоокеанская / Закрытие 🌙"
    else:
        return "Азиатская (Низкая ликвидность) ⛩️"


def check_asset_trading_allowed(
    symbol: str,
    candle: Optional[pd.Series] = None,
    check_time: Optional[datetime] = None
) -> Tuple[bool, str]:
    """
    Индивидуальная проверка готовности актива к генерации сигналов:
    1. Глобальные выходные.
    2. Разрешенные часы торговой сессии по GMT именно для этого инструмента.
    3. Фильтр трендовой активности ADX (защита от распила во флэте).
    """
    if check_time is None:
        check_time = datetime.now(timezone.utc)

    profile = get_asset_profile(symbol)

    # 1. Выходные дни
    market_open, reason = is_market_open(check_time)
    if not market_open:
        return False, f"[{symbol}] {reason}"

    # 2. Индивидуальные часы сессии
    start_h, end_h = profile["active_hours_gmt"]
    hour = check_time.hour
    in_session = start_h <= hour < end_h if start_h < end_h else (hour >= start_h or hour < end_h)
    if not in_session:
        return False, f"[{symbol}] Вне торговой сессии актива ({start_h:02d}:00–{end_h:02d}:00 GMT). Защита от ночного шума."

    # 3. Фильтр флэта по ADX (если данные свечи переданы)
    if candle is not None and "adx" in candle:
        adx_val = float(candle.get("adx", 20.0))
        min_adx = profile["min_adx"]
        if adx_val < min_adx:
            return False, f"[{symbol}] ADX={adx_val:.1f} < {min_adx:.0f} — рынок в боковике (флэт). Вход заблокирован."

    return True, "OK"


def _fx_position_pnl_usd(trade: Dict[str, Any], current_prices: Dict[str, float]) -> float:
    symbol = str(trade.get("symbol") or "").upper().replace("_", "/")
    entry = float(trade.get("actual_entry_price") or trade.get("entry_price") or 0)
    quantity = float(trade.get("position_quantity") or 0)
    price = float((current_prices or {}).get(trade.get("symbol")) or 0)
    if entry <= 0 or quantity <= 0 or price <= 0 or not all(map(math.isfinite, (entry, quantity, price))):
        raise ValueError("missing or invalid entry, quantity or quote")
    move = price - entry
    if str(trade.get("direction", "BUY")).upper() == "SELL":
        move = -move
    quote_pnl = move * quantity
    pair = symbol.replace("/", "")
    if pair.endswith("USD"):
        return quote_pnl
    if pair == "USDJPY":
        return quote_pnl / price
    raise ValueError(f"unsupported quote currency for {symbol}")


def capture_opening_position_pnl(open_signals: List[Dict[str, Any]], current_prices: Dict[str, float],
                                 current_price_times: Dict[str, float]) -> Dict[str, float]:
    """Capture starting floating P/L per currently entered position for today's equity baseline."""
    opening = {}
    for trade in open_signals or []:
        if not trade.get("entered_at"):
            continue
        quote_time = (current_price_times or {}).get(trade.get("symbol"))
        if not quote_time or time.time() - float(quote_time) > 900:
            raise ValueError(f"Для сделки #{trade.get('id')} нужна свежая котировка (не старше 15 минут)")
        try:
            opening[str(int(trade["id"]))] = _fx_position_pnl_usd(trade, current_prices or {})
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Для сделки #{trade.get('id')} проверьте фактический Entry и размер quantity") from exc
    return opening


def evaluate_kill_switch(daily_stats: Dict[str, Any], daily_risk: Optional[Dict[str, Any]] = None,
                         open_signals: Optional[List[Dict[str, Any]]] = None,
                         current_prices: Optional[Dict[str, float]] = None,
                         current_price_times: Optional[Dict[str, float]] = None) -> Tuple[bool, str]:
    """
    Проверяет дневные показатели. Включение ограничителя решает вызывающая сторона,
    чтобы демо-режим мог блокировать сигналы, продолжая записывать анализ рынка.
    """
    consecutive_losses = daily_stats.get("consecutive_losses", 0)
    total_signals = daily_stats.get("total_signals", 0)
    pnl_by_currency = daily_stats.get("actual_pnl_by_currency") or {}
    net_pnl_usd = pnl_by_currency.get("USD")

    # 1. Серия стоп-лоссов подряд
    if consecutive_losses >= KILL_SWITCH_MAX_CONSECUTIVE_LOSSES:
        return True, f"Зафиксировано {consecutive_losses} стоп-лосса подряд за день. Рыночный режим агрессивен к стратегии."

    # 2. Дневной лимит выданных сигналов (ограничиваем спам и овертрейдинг)
    if total_signals >= KILL_SWITCH_MAX_DAILY_SIGNALS:
        return True, f"Достигнут дневной лимит качественных сигналов ({total_signals}/{KILL_SWITCH_MAX_DAILY_SIGNALS}). Торговля завершена до завтра."

    # 3. Percentage-based daily loss limit. FX floating P/L is estimated from
    # recorded entry/size and the bot's latest quote; unknown exposure fails closed.
    if daily_risk:
        start_balance = float(daily_risk["starting_balance"])
        loss_limit = start_balance * float(daily_risk["max_loss_pct"]) / 100.0
        other_currencies = [currency for currency, count in
                            (daily_stats.get("actual_pnl_count_by_currency") or {}).items()
                            if currency != "USD" and int(count) > 0]
        if other_currencies:
            return True, ("RISK_DATA_MISSING: дневной лимит задан в USD, а закрытые сделки записаны в другой валюте "
                          f"({', '.join(sorted(other_currencies))}). Новые сигналы заблокированы до сверки.")
        closed_missing = int(daily_stats.get("entered_closed_missing_pnl", 0) or 0)
        if closed_missing:
            return True, (f"RISK_DATA_MISSING: у {closed_missing} закрытых сделок нет фактического денежного P/L. "
                          "Заполните P/L в карточках; новые сигналы заблокированы.")

        opening_positions = daily_risk.get("opening_positions_pnl_usd") or {}
        closed_opening_baseline = sum(
            float(opening_positions.get(str(signal_id), 0.0))
            for signal_id in (daily_stats.get("closed_entered_ids") or [])
        )
        floating_change_usd = 0.0
        for trade in (open_signals or []):
            if not trade.get("entered_at"):
                continue
            symbol = str(trade.get("symbol") or "").upper().replace("_", "/")
            entry = trade.get("actual_entry_price") or trade.get("entry_price")
            quantity = trade.get("position_quantity")
            price = (current_prices or {}).get(trade.get("symbol"))
            quote_time = (current_price_times or {}).get(trade.get("symbol"))
            if not entry or not quantity or not price or not quote_time or time.time() - float(quote_time) > 900:
                return True, (f"RISK_DATA_MISSING: у открытой сделки #{trade.get('id')} нет фактического входа, "
                              "размера позиции или свежей котировки (не старше 15 минут). Исправьте данные; новые сигналы заблокированы.")
            try:
                live_pnl = _fx_position_pnl_usd(trade, current_prices or {})
                floating_change_usd += live_pnl - float(opening_positions.get(str(int(trade["id"])), 0.0))
            except (TypeError, ValueError, OverflowError):
                return True, f"RISK_DATA_MISSING: некорректные данные открытой сделки #{trade.get('id')}; новые сигналы заблокированы."

        realized_usd = float(net_pnl_usd or 0.0)
        if not math.isfinite(realized_usd):
            return True, "RISK_DATA_MISSING: не удалось рассчитать дневной денежный результат; новые сигналы заблокированы."
        net_equity_change = realized_usd - closed_opening_baseline + floating_change_usd
        if net_equity_change <= -loss_limit:
            return True, (f"DAILY_LOSS_LIMIT: P/L закрытых и открытых FX-позиций {net_equity_change:.2f} USD; "
                          f"лимит −{loss_limit:.2f} USD ({daily_risk['max_loss_pct']}% от старта).")
    elif not DEMO_MODE:
        return True, "RISK_SETUP_MISSING: перед запуском введите баланс начала дня и допустимый процент потерь."

    return False, ""


def detect_market_regime(candle: pd.Series) -> Dict[str, Any]:
    """
    Market Regime Engine: определяет текущий режим рынка (тренд vs флэт).
    - BULL_TREND: ADX > 25 и +DI > -DI (строго запрещены продажи)
    - BEAR_TREND: ADX > 25 и -DI > +DI (строго запрещены покупки!)
    - RANGE_FLAT: ADX <= 25 (боковой рынок / флэт)
    """
    adx = float(candle.get("adx", 20.0))
    plus_di = float(candle.get("plus_di", 20.0))
    minus_di = float(candle.get("minus_di", 20.0))

    if adx > 25.0:
        if plus_di > minus_di + 2.0:
            return {
                "regime": "BULL_TREND",
                "trend_dir": "BUY",
                "adx": adx,
                "description": f"Сильный восходящий тренд (ADX={adx:.1f}, +DI={plus_di:.1f} > -DI={minus_di:.1f})",
                "allow_buy": True,
                "allow_sell": False
            }
        elif minus_di > plus_di + 2.0:
            return {
                "regime": "BEAR_TREND",
                "trend_dir": "SELL",
                "adx": adx,
                "description": f"Сильный нисходящий тренд (ADX={adx:.1f}, -DI={minus_di:.1f} > +DI={plus_di:.1f})",
                "allow_buy": False,
                "allow_sell": True
            }

    return {
        "regime": "RANGE_FLAT",
        "trend_dir": "NEUTRAL",
        "adx": adx,
        "description": f"Умеренная волатильность / боковик (ADX={adx:.1f})",
        "allow_buy": True,
        "allow_sell": True
    }


def check_pyramiding_allowed(
    symbol: str,
    action: str,
    current_price: float,
    atr_val: float,
    max_positions: int = MAX_PYRAMID_POSITIONS,
    probability: float = 0.0,
    allow_averaging: bool = ALLOW_HIGH_CONFIDENCE_AVERAGING,
    min_averaging_prob: float = AVERAGING_MIN_PROBABILITY,
    max_averaging_positions: int = MAX_AVERAGING_POSITIONS
) -> Tuple[bool, str]:
    """
    Движок масштабирования позиций (Pyramiding & Controlled Pullback Averaging):
    1. Пирамидинг (доливка в прибыль): Разрешен до max_positions, если предыдущая позиция в прибыли.
    2. Контролируемый добор на откате (усреднение):
       Если прошлая позиция в минусе, разрешено НЕ БОЛЕЕ ОДНОЙ (max_averaging_positions=1)
       усредняющей сделки по активу, и ТОЛЬКО при выполнении всех условий:
       - Уверенность ML модели >= min_averaging_prob (>= 90%)
       - Цена находится в реальном откате (дистанция от входа >= 0.4 ATR)
       - Цена не зашла в зону выбивания Stop Loss (< 70% пути до SL прошлой позиции)
    """
    from database import get_open_signals
    active_sigs = [s for s in get_open_signals() if s.get("symbol") == symbol]

    if not active_sigs:
        return True, "Первая позиция по активу"

    # Проверяем нет ли позиции в обратную сторону
    opp_sigs = [s for s in active_sigs if s.get("direction") != action]
    if opp_sigs:
        return False, f"Запрет: есть открытая противоположная сделка #{opp_sigs[0]['id']} ({opp_sigs[0]['direction']})"

    # Проверяем общий лимит позиций по активу (пирамидинг + добор)
    same_dir_sigs = [s for s in active_sigs if s.get("direction") == action]
    if len(same_dir_sigs) >= max_positions:
        return False, f"Достигнут максимальный лимит позиций ({len(same_dir_sigs)}/{max_positions})"

    # Проверяем статус последней открытой сделки того же направления
    last_sig = same_dir_sigs[-1]
    entry = float(last_sig["entry_price"])
    pip_size = float(get_asset_profile(symbol).get("pip_size", 0.0001))
    min_profit_dist = max(0.2 * atr_val, pip_size)

    if action == "BUY":
        in_profit = (current_price >= entry + min_profit_dist)
        profit_pts = current_price - entry
    elif action == "SELL":
        in_profit = (current_price <= entry - min_profit_dist)
        profit_pts = entry - current_price
    else:
        return False, "Неизвестное направление"

    # СЦЕНАРИЙ 1: Доливка в прибыль по тренду (Пирамидинг)
    if in_profit:
        return True, f"🚀 Доливка в прибыль (Pyramiding #{len(same_dir_sigs)+1}): прошлая позиция #{last_sig['id']} в плюсе (+{profit_pts:.2f} п.)"

    # СЦЕНАРИЙ 2: Позиция в просадке / откате -> проверка условий контролируемого усреднения
    dir_name = "покупка" if action == "BUY" else "продажа"
    if not allow_averaging:
        return False, f"⏳ Усреднение в убыток отключено: прошлая {dir_name} #{last_sig['id']} по {entry:.2f} в минусе или без профита (тек: {current_price:.2f})"

    # Подсчитываем количество уже открытых усредняющих сделок в текущей связке.
    # Сделка считается усредняющей, если вошла по худшей цене по отношению к своей предшественнице:
    # BUY: entry_price < prev_entry_price
    # SELL: entry_price > prev_entry_price
    averaging_count = 0
    for i in range(1, len(same_dir_sigs)):
        prev_p = float(same_dir_sigs[i - 1]["entry_price"])
        curr_p = float(same_dir_sigs[i]["entry_price"])
        if action == "BUY" and curr_p < prev_p:
            averaging_count += 1
        elif action == "SELL" and curr_p > prev_p:
            averaging_count += 1

    if averaging_count >= max_averaging_positions:
        return False, (
            f"⏳ Лимит усреднений исчерпан ({averaging_count}/{max_averaging_positions}): "
            f"по активу уже открыт 1 добор на откате (#{last_sig['id']}). Дополнительные усреднения запрещены."
        )

    # 1. Жесткий порог уверенности ML модели (по умолчанию >= 90%)
    if probability < min_averaging_prob:
        return False, (
            f"⏳ Усреднение отклонено: оценка направления ML {probability:.1%} ниже строгого порога {min_averaging_prob:.0%}. "
            f"Вход в просадку разрешен только при сверхуверенности."
        )

    # 2. Проверка дистанции отката (отсечение флэтового шума на одном уровне со сделкой)
    min_pullback_dist = max(0.4 * atr_val, 0.0001)
    pullback_pts = abs(entry - current_price)
    if pullback_pts < min_pullback_dist:
        return False, (
            f"⏳ Пауза отката: цена слишком близко к прошлому входу #{last_sig['id']} "
            f"(смещение {pullback_pts:.2f} п. < мин. отката {min_pullback_dist:.2f} п.)"
        )

    # 3. Защита от входа перед Stop Loss (Near-SL Protection):
    # Если цена прошла >= 70% пути от точки входа до стоп-лосса прошлой позиции — запрещаем добор.
    sl_val = float(last_sig.get("stop_loss", 0.0))
    if sl_val > 0:
        if action == "BUY":
            total_sl_dist = entry - sl_val
            loss_dist = entry - current_price
        else:
            total_sl_dist = sl_val - entry
            loss_dist = current_price - entry

        if total_sl_dist > 0:
            sl_ratio = loss_dist / total_sl_dist
            if sl_ratio >= 0.70:
                return False, (
                    f"⏳ Опасная зона: цена прошла {sl_ratio:.0%} пути до Stop Loss сделки #{last_sig['id']}. "
                    f"Усреднение перед стопом заблокировано."
                )

    # Все фильтры пройдены: санкционируем ровно 1 добор на откате с высокой вероятностью
    return True, (
        f"⚡ Добор на откате (Averaging #{averaging_count+1}/{max_averaging_positions}): "
        f"оценка направления ML {probability:.1%} >= {min_averaging_prob:.0%}, "
        f"прошлая позиция #{last_sig['id']} в откате (-{pullback_pts:.2f} п.)"
    )


def check_symbol_consecutive_losses(symbol: str, cooldown_minutes: int = 90) -> Tuple[bool, str]:
    """
    Защита от серийных стоп-лоссов по конкретному активу.
    Если инструмент получил 2 стопа подряд за последние 90 минут — даем рынку остыть.
    """
    from database import get_signals_for_report
    recent = [s for s in get_signals_for_report(days=1, limit=50) if s.get("symbol") == symbol and s.get("status") in ("TP_HIT", "SL_HIT")]

    if len(recent) >= 2:
        last_two = recent[-2:]
        if all(s.get("status") == "SL_HIT" for s in last_two):
            last_sl_time_str = last_two[-1].get("closed_at") or last_two[-1].get("created_at")
            if last_sl_time_str:
                try:
                    last_sl_dt = datetime.fromisoformat(last_sl_time_str)
                    if last_sl_dt.tzinfo is None:
                        last_sl_dt = last_sl_dt.replace(tzinfo=timezone.utc)
                    elapsed = (datetime.now(timezone.utc) - last_sl_dt).total_seconds() / 60.0
                    if elapsed < cooldown_minutes:
                        return False, f"[{symbol}] Активирован защитный тайм-аут после 2 стопов подряд (прошло {elapsed:.0f}/{cooldown_minutes} мин). Остывание рынка."
                except Exception:
                    pass

    return True, "OK"


def calculate_risk_levels(
    direction: str,
    entry_price: float,
    atr: float,
    symbol: str = "XAU/USD"
) -> Dict[str, Any]:
    """
    Рассчитывает динамические уровни Take Profit и Stop Loss с учетом индивидуального профиля актива.
    """
    profile = get_asset_profile(symbol)

    # Точность знаков после запятой
    sym_upper = symbol.upper().replace(" ", "")
    if "/JPY" in sym_upper or "JPY" in sym_upper:
        decimals = 3
    elif any(pair in sym_upper for pair in ("GBP/USD", "EUR/USD", "AUD/USD", "GBPUSD", "EURUSD", "AUDUSD")):
        decimals = 5
    elif "XAG" in sym_upper or "SILVER" in sym_upper:
        decimals = 4
    elif "NATGAS" in sym_upper or "GAS" in sym_upper or "NG" in sym_upper:
        decimals = 3
    else:
        decimals = 2

    # Для FX нижняя граница задана в пипсах; для legacy-активов сохранён ценовой порог.
    pip_size = float(profile.get("pip_size", 0.0))
    safe_atr = max(atr, pip_size * 2 if pip_size else entry_price * 0.0015)

    # Индивидуальные множители ATR из профиля актива
    sl_mult = profile["sl_atr_mult"]
    tp_mult = profile["tp_atr_mult"]
    min_sl = profile["min_sl_dist"]
    min_tp = profile["min_tp_dist"]

    raw_sl = safe_atr * sl_mult
    raw_tp = safe_atr * tp_mult

    sl_distance = max(raw_sl, min_sl)
    tp_distance = max(raw_tp, min_tp)

    # Гарантируем привлекательное соотношение Risk/Reward
    if tp_distance < sl_distance * 1.15:
        tp_distance = round(sl_distance * 1.25, decimals)

    if direction == "BUY":
        stop_loss = round(entry_price - sl_distance, decimals)
        take_profit = round(entry_price + tp_distance, decimals)
    elif direction == "SELL":
        stop_loss = round(entry_price + sl_distance, decimals)
        take_profit = round(entry_price - tp_distance, decimals)
    else:
        raise ValueError(f"Неизвестное направление сделки: {direction}")

    # Расчет рекомендуемого объема для риска $10 на Trading 212
    recommended_lot = 0.01
    if "XAU" in sym_upper or "GOLD" in sym_upper:
        recommended_lot = max(0.01, round(10.0 / max(sl_distance * 100.0, 1.0), 2))
    elif "XAG" in sym_upper or "SILVER" in sym_upper:
        recommended_lot = max(0.01, round(10.0 / max(sl_distance * 50.0, 1.0), 2))
    elif profile.get("category") == "Forex Major":
        risk_budget = 10.0
        if "/USD" in sym_upper:
            raw_lot = risk_budget / max(sl_distance * 100000.0, 1e-9)
        else:  # USD/JPY: pip risk is denominated in JPY, converted to USD at entry rate.
            raw_lot = risk_budget * entry_price / max(sl_distance * 100000.0, 1e-9)
        recommended_lot = max(0.01, round(raw_lot, 2))
    elif "GBP" in sym_upper:
        recommended_lot = max(0.01, round(10.0 / max(sl_distance * 100000.0, 1.0), 2))
    elif "TECH" in sym_upper or "NAS" in sym_upper or "100" in sym_upper:
        recommended_lot = max(0.01, round(10.0 / max(sl_distance, 1.0), 2))
    elif "BRENT" in sym_upper or "XBR" in sym_upper or "BNO" in sym_upper:
        recommended_lot = max(0.01, round(10.0 / max(sl_distance * 10.0, 1.0), 2))
    elif "NATGAS" in sym_upper or "GAS" in sym_upper or "NG" in sym_upper:
        recommended_lot = max(0.01, round(10.0 / max(sl_distance * 100.0, 1.0), 2))
    else:
        recommended_lot = max(0.01, round(10.0 / max(sl_distance, 1.0), 2))

    risk_reward_ratio = round(tp_distance / sl_distance, 2)

    return {
        "entry_price": round(entry_price, decimals),
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "atr": round(safe_atr, decimals),
        "sl_distance": round(sl_distance, decimals),
        "tp_distance": round(tp_distance, decimals),
        "risk_reward_ratio": f"1:{risk_reward_ratio}",
        "recommended_lot": recommended_lot,
        "asset_profile": profile
    }
