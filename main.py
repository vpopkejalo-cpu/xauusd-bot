"""
Главный модуль автономного Telegram-ассистента трейдера (Индивидуальная логика под 6 активов).
Работает в непрерывном цикле 24/7.
Анализирует 6 ключевых инструментов:
- XAU/USD (Золото)
- XAG/USD (Серебро)
- GBP/USD (Британский фунт)
- TECH100 (Nasdaq 100)
- BRENT (Сырая нефть)
- NATGAS (Природный газ)

Ключевые механизмы защиты:
1. Индивидуальные модели ML под каждый инструмент (разметка Triple Barrier).
2. Аварийный Kill Switch (автоматическая заморозка новых сигналов по дневной просадке).
3. Индивидуальные торговые сессии (защита от ночного азиатского распила по Nasdaq, Фунту и Газу).
4. Фильтр трендовой активности ADX (запрет входа во флэте).
5. Фильтр старшего тренда (EMA 200).
6. Новостной щит (Economic Calendar Shield).
"""

import sys
import time
import signal
import logging
import threading
import os
import math
from http.server import ThreadingHTTPServer
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from typing import Optional

from config import (
    validate_config,
    SYMBOL,
    SYMBOLS,
    SYMBOL_NAMES,
    TIMEFRAME,
    MODEL_DOMAIN,
    POLL_INTERVAL_SECONDS,
    MIN_PROBABILITY,
    TRAINING_CANDLES_COUNT,
    RETRAIN_INTERVAL_HOURS,
    ATR_PERIOD,
    NEWS_FILTER_ENABLED,
    DEMO_MODE,
    DEMO_SIGNAL_GUARD_ENABLED,
    KILL_SWITCH_ENABLED,
    KILL_SWITCH_MAX_DAILY_SIGNALS,
    TELEGRAM_BOT_TOKEN,
    TWELVE_DATA_API_KEY,
    DATABASE_URL,
    FINNHUB_API_KEY,
    NEWS_API_KEY,
    GROQ_API_KEY,
    OPENROUTER_API_KEY,
    GEMINI_API_KEY,
)
from database import (
    init_db,
    save_candles,
    load_candles_from_db,
    save_signal,
    get_open_signals,
    log_candle_analysis,
    is_bot_paused,
    consume_retrain_request,
    set_signal_message_id,
    get_today_signal_stats,
    get_today_closed_trade_risk_stats,
    get_daily_risk_setup,
    get_daily_risk_setup,
    get_today_symbol_signal_count,
    is_kill_switch_active,
    trigger_kill_switch,
    reset_kill_switch,
    save_runtime_log,
    log_operational_event,
)
from data_fetcher import DataFetcher, RateLimitError
from indicators import calculate_indicators
from ml_model import TradingMLModel
from news_filter import fetch_news_sentiment, check_economic_calendar_shield
from risk_manager import (
    is_market_open,
    get_current_trading_session_name,
    calculate_risk_levels,
    check_asset_trading_allowed,
    evaluate_kill_switch,
    get_asset_profile,
    detect_market_regime,
    check_pyramiding_allowed,
    check_symbol_consecutive_losses
)
from telegram_notifier import TelegramNotifier
from mini_app import MiniAppRequestHandler

# Настройка логирования в файл и консоль
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("trading_bot.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("MainBot")


def _finite_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


class DatabaseRuntimeLogHandler(logging.Handler):
    """Persist warnings/errors for diagnostics, redacting configured secrets first."""
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.secrets = [secret for secret in (
            TELEGRAM_BOT_TOKEN, TWELVE_DATA_API_KEY, DATABASE_URL,
            FINNHUB_API_KEY, NEWS_API_KEY, GROQ_API_KEY,
            OPENROUTER_API_KEY, GEMINI_API_KEY,
        ) if secret]

    def emit(self, record):
        try:
            message = record.getMessage()
            exception_text = logging.Formatter().formatException(record.exc_info) if record.exc_info else ""
            for secret in self.secrets:
                message = message.replace(secret, "[REDACTED]")
                exception_text = exception_text.replace(secret, "[REDACTED]")
            save_runtime_log(record.levelname, record.name, message, exception_text)
        except Exception:
            # Logging must never be able to stop trading or recursively log its own failure.
            pass


def start_health_server():
    """Запускает HTTP сервер в фоновом потоке для проверки работоспособности облаком."""
    port = int(os.getenv("PORT", "8080"))
    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), MiniAppRequestHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info(f"Встроенный веб-сервер проверки здоровья запущен на порту {port}")
    except Exception as e:
        logger.warning(f"Не удалось запустить веб-сервер проверки здоровья: {e}")


# Флаг для корректной остановки процесса
running = True


def handle_shutdown_signal(signum, frame):
    """Обработчик сигналов завершения от ОС (SIGINT, SIGTERM)."""
    global running
    logger.info(f"Получен сигнал завершения ({signum}). Завершаем работу бота...")
    running = False


signal.signal(signal.SIGINT, handle_shutdown_signal)
signal.signal(signal.SIGTERM, handle_shutdown_signal)


def main():
    logger.info("==================================================")
    logger.info("Запуск мульти-активного торгового помощника (Специализированная логика)")
    logger.info(f"Отслеживаемые активы ({len(SYMBOLS)}): {', '.join(SYMBOLS)}")
    logger.info("==================================================")

    # 1. Проверка конфигурации .env
    errors = validate_config()
    if errors:
        for err in errors:
            logger.error(f"Ошибка настройки: {err}")
        logger.error("Пожалуйста, заполните параметры в файле .env и перезапустите бота.")
        sys.exit(1)

    # 2. Инициализация базы данных SQLite
    init_db()
    logging.getLogger().addHandler(DatabaseRuntimeLogHandler())
    log_operational_event("process_started", "main", {"symbols": list(SYMBOLS), "timeframe": TIMEFRAME,
                                                        "demo_mode": DEMO_MODE, "kill_switch_enabled": KILL_SWITCH_ENABLED,
                                                        "demo_signal_guard_enabled": DEMO_SIGNAL_GUARD_ENABLED,
                                                        "consecutive_loss_stop_enabled": False,
                                                        "daily_signal_cap": KILL_SWITCH_MAX_DAILY_SIGNALS,
                                                        "daily_drawdown_guard": "user_configured_percent",
                                                        "news_filter_enabled": NEWS_FILTER_ENABLED,
                                                        "economic_calendar_source": "BLS official calendar feed"})

    # 3. Запуск веб-сервера для удержания облака
    start_health_server()

    # 4. Инициализация ключевых компонентов
    fetcher = DataFetcher()
    ml_model = TradingMLModel()
    notifier = TelegramNotifier()
    MiniAppRequestHandler.notifier = notifier

    # Запуск фонового слушателя кнопок и команд в Telegram
    notifier.start_polling()

    # 5. Стартовое уведомление в Telegram
    try:
        notifier.send_startup_notification(interval=TIMEFRAME, min_prob=MIN_PROBABILITY, symbols=SYMBOLS)
    except Exception as e:
        logger.error(f"Не удалось отправить приветственное сообщение в Telegram: {e}")

    # 6. Загружаем историю; обновляем модель при смене домена или таймфрейма.
    logger.info(f"Начальная загрузка истории (до {TRAINING_CANDLES_COUNT} свечей на актив)...")
    trained_assets = []
    for sym in SYMBOLS:
        try:
            logger.info(f"[{sym}] Загрузка исторических свечей...")
            candles_df = fetcher.fetch_time_series(symbol=sym, outputsize=TRAINING_CANDLES_COUNT)
            if not candles_df.empty:
                save_candles(candles_df, symbol=sym)
                candles_with_ind = calculate_indicators(candles_df, atr_period=ATR_PERIOD)
                existing_meta = ml_model.model_metadata.get(sym, {})
                model_is_current = (
                    existing_meta.get("model_domain") == MODEL_DOMAIN
                    and existing_meta.get("timeframe") == TIMEFRAME
                )
                if sym in ml_model.models and model_is_current:
                    model_ref = ml_model.get_model_snapshot_reference(sym)
                    logger.info(
                        "[%s] Используется сохранённая модель snapshot=%s; стартовое переобучение пропущено",
                        sym, model_ref.get("snapshot_id"),
                    )
                else:
                    logger.info("[%s] Модель отсутствует или относится к другому рынку/таймфрейму; обучаем текущую конфигурацию", sym)
                    success = ml_model.train(candles_with_ind, symbol=sym)
                    if success:
                        trained_assets.append(sym)
            time.sleep(1)  # Защитная пауза для уважения rate limits Twelve Data
        except Exception as e:
            logger.error(f"[{sym}] Ошибка начальной загрузки/обучения: {e}")

    if trained_assets:
        try:
            notifier.send_retrain_notification(len(trained_assets), ml_model.last_accuracy,
                                               activated=True, activated_symbols=len(trained_assets))
        except Exception:
            pass

    last_retrain_time = time.time()
    last_processed_timestamps = {s: None for s in SYMBOLS}
    last_market_state = None
    symbols_without_fresh_data = set()
    last_kill_switch_alert_sent = False
    risk_prompt_date_sent = None
    news_exposure_alerted = set()
    signal_guard_enabled = DEMO_SIGNAL_GUARD_ENABLED if DEMO_MODE else KILL_SWITCH_ENABLED
    logger.info(
        "Signal guard: %s (mode=%s, demo_guard=%s, live_kill_switch=%s); candle diagnostics remain enabled",
        "enabled" if signal_guard_enabled else "disabled",
        "DEMO" if DEMO_MODE else "LIVE",
        DEMO_SIGNAL_GUARD_ENABLED,
        KILL_SWITCH_ENABLED,
    )
    logger.info("Авто-остановка после серии стопов отключена; дневной процентный лимит просадки и лимит сигналов остаются активны.")

    logger.info(f"Основной цикл запущен. Мониторинг каждые {POLL_INTERVAL_SECONDS} сек. 24/7.")

    # 7. Главный бесконечный цикл
    while running:
        try:
            risk_setup_now = get_daily_risk_setup()
            risk_today = datetime.now(ZoneInfo("Europe/Chisinau")).date().isoformat()
            if not DEMO_MODE and risk_setup_now is None and risk_prompt_date_sent != risk_today:
                try:
                    notifier.send_raw_message(
                        "🛡 <b>Нужна настройка риска на сегодня.</b>\n"
                        "Новые сигналы заблокированы. Нажмите «Запустить бота», укажите баланс начала дня и лимит потерь. "
                        "Котировки обновляются для контроля открытых позиций.",
                        reply_markup=notifier.get_main_keyboard(is_paused=True),
                    )
                    risk_prompt_date_sent = risk_today
                except Exception:
                    logger.exception("Не удалось отправить запрос дневной настройки риска")

            # 0. Проверка ручной паузы пользователем
            if is_bot_paused():
                logger.info("Бот на паузе (остановлен пользователем). Запросы к API приостановлены.")
                for _ in range(15):
                    if not running or not is_bot_paused():
                        break
                    time.sleep(1)
                continue

            now_utc = datetime.now(timezone.utc)

            # Warn once when an open FX position will remain exposed through a
            # scheduled high-impact release. The bot does not close positions automatically.
            open_for_news = [trade for trade in get_open_signals() if trade.get("entered_at")]
            active_news_reasons = {}
            for event_symbol in SYMBOLS:
                event_active, event_reason = check_economic_calendar_shield(event_symbol, now_utc)
                if event_active:
                    active_news_reasons[event_reason] = True
            for event_reason in active_news_reasons:
                if not open_for_news:
                    continue
                event_day = now_utc.astimezone(ZoneInfo("America/New_York")).date().isoformat()
                alert_key = (event_day, event_reason)
                if alert_key in news_exposure_alerted:
                    continue
                positions_text = ", ".join(
                    f"#{trade.get('id')} {str(trade.get('symbol') or '').replace('_', '/')}"
                    for trade in open_for_news
                )
                alert_id = notifier.send_raw_message(
                    "⚠️ <b>Активно окно важной публикации.</b>\n"
                    f"{event_reason}\n"
                    f"Открытые позиции: {positions_text}.\n"
                    "Новостной фильтр блокирует новые входы, но не закрывает открытые сделки. "
                    "Оцените риск открытых позиций вручную."
                )
                if alert_id is not None:
                    news_exposure_alerted.add(alert_key)
                    log_operational_event("scheduled_news_open_positions_alerted", "main", {
                        "event": event_reason,
                        "positions": [{"id": trade.get("id"), "symbol": trade.get("symbol")} for trade in open_for_news],
                        "alerted_at_utc": now_utc.isoformat(),
                    })

            # 1. ПРОВЕРКА АВАРИЙНОГО KILL SWITCH
            daily_stats = get_today_signal_stats()
            risk_stats = dict(daily_stats)
            risk_stats.update(get_today_closed_trade_risk_stats())
            ks_active, ks_reason = is_kill_switch_active()

            # Re-evaluate every cycle so drawdown protection can recover when open FX
            # positions rebound. Only dynamic loss/data/setup blocks auto-clear.
            daily_risk = get_daily_risk_setup()
            should_trigger, trigger_reason = evaluate_kill_switch(
                risk_stats, daily_risk=daily_risk, open_signals=get_open_signals(),
                current_prices=dict(getattr(notifier, "latest_prices", {}) or {}),
                current_price_times=dict(getattr(notifier, "latest_price_times", {}) or {}),
            ) if signal_guard_enabled else (False, "")
            recoverable_block = ks_reason.startswith(("DAILY_LOSS_LIMIT:", "RISK_DATA_MISSING:", "RISK_SETUP_MISSING:"))
            if ks_active and recoverable_block and not should_trigger:
                reset_kill_switch(source="risk_recovered")
                ks_active, ks_reason = is_kill_switch_active()
                log_operational_event("risk_guard_auto_recovered", "main", {
                    "date": daily_risk.get("date") if daily_risk else None,
                    "reason": "loss_recovered_or_risk_data_completed",
                })
            elif should_trigger and (not ks_active or trigger_reason != ks_reason):
                trigger_kill_switch(trigger_reason, force=True)
                ks_active, ks_reason = is_kill_switch_active()
                if ks_active:
                    try:
                        notifier.send_kill_switch_alert(trigger_reason, risk_stats)
                        last_kill_switch_alert_sent = True
                    except Exception as ex:
                        logger.error(f"Не удалось отправить уведомление о Kill Switch: {ex}")

            if ks_active and signal_guard_enabled:
                logger.info(f"🛑 Ограничитель сигналов активен: {ks_reason}. Новые сигналы заблокированы; анализ свечей продолжается.")
            else:
                last_kill_switch_alert_sent = False

            # Проверка открытия мирового рынка (выходные)
            market_open, market_reason = is_market_open(now_utc)
            market_state = (bool(market_open), str(market_reason))
            if market_state != last_market_state:
                log_operational_event("market_state_changed", "main", {
                    "market_open": bool(market_open), "reason": str(market_reason),
                    "observed_at_utc": now_utc.isoformat(),
                })
                last_market_state = market_state

            # 2. ПОСЛЕДОВАТЕЛЬНЫЙ АНАЛИЗ ВСЕХ АКТИВОВ
            for sym in SYMBOLS:
                if not running or is_bot_paused():
                    break

                # Пропускаем закрытые на выходные рынки
                if not market_open:
                    continue

                try:
                    profile = get_asset_profile(sym)

                    # 1. Получаем свежие свечи с защитой от rate limits
                    df = fetcher.fetch_time_series(symbol=sym, outputsize=70)
                    if df.empty:
                        if sym not in symbols_without_fresh_data:
                            log_operational_event("market_data_empty", "main", {"symbol": sym})
                            symbols_without_fresh_data.add(sym)
                        continue
                    symbols_without_fresh_data.discard(sym)

                    save_candles(df, symbol=sym)
                    df_with_ind = calculate_indicators(df, atr_period=ATR_PERIOD)
                    latest_candle = df_with_ind.iloc[-1]
                    latest_timestamp = df_with_ind.index[-1]
                    close_p = float(latest_candle["close"])
                    atr_val = float(latest_candle.get("atr", close_p * 0.002))
                    adx_val = float(latest_candle.get("adx", 20.0))
                    model_snapshot_id = ml_model.model_snapshot_ids.get(sym)
                    candle_diagnostics = {
                        "candle_timestamp": str(latest_timestamp),
                        "ohlcv": {
                            key: _finite_number(latest_candle.get(key))
                            for key in ("open", "high", "low", "close", "volume")
                        },
                        "features": {
                            key: _finite_number(latest_candle.get(key))
                            for key in (
                                "rsi", "dist_ema_21", "dist_ema_50", "dist_ema_200", "ema_trend",
                                "atr_pct", "adx", "plus_di", "minus_di", "macd", "macd_hist",
                                "return_1", "return_3", "return_5", "ema_21", "ema_50", "ema_200",
                                "htf_trend", "atr",
                            )
                        },
                    }

                    # Кэшируем котировку для кнопки "📊 Статус Бота"
                    notifier.update_price(sym, close_p, quote_at=latest_timestamp)

                    # 2. Проверяем закрытие новой свечи
                    if latest_timestamp != last_processed_timestamps.get(sym):
                        last_processed_timestamps[sym] = latest_timestamp
                        live_signal_created = False
                        logger.info(f"[{sym}] Анализ свечи: {latest_timestamp} | Close: {close_p:.2f} | ATR: {atr_val:.2f} | ADX: {adx_val:.1f}")

                        # Shadow candidates are diagnostic only: they never affect the live action.
                        # Predict before early filters so blocked decisions are still measurable.
                        regime_info = detect_market_regime(latest_candle)
                        prediction = ml_model.predict(sym, latest_candle)
                        raw_action = prediction.get("action", "HOLD")
                        session_name = get_current_trading_session_name(now_utc)
                        try:
                            local_dt = now_utc.astimezone(ZoneInfo("Europe/Chisinau"))
                        except Exception:
                            local_dt = now_utc
                        shadow_candidates = []

                        def add_shadow_candidate(name, candidate_action):
                            if candidate_action not in ("BUY", "SELL"):
                                return
                            shadow_levels = calculate_risk_levels(candidate_action, close_p, atr_val, symbol=sym)
                            shadow_candidates.append({
                                "name": name,
                                "action": candidate_action,
                                "entry": float(shadow_levels["entry_price"]),
                                "tp": float(shadow_levels["take_profit"]),
                                "sl": float(shadow_levels["stop_loss"]),
                                "horizon_bars": 15,
                            })

                        add_shadow_candidate("ml_raw", raw_action)
                        regime_action = raw_action
                        if (regime_action == "BUY" and not regime_info.get("allow_buy", True)) or (
                            regime_action == "SELL" and not regime_info.get("allow_sell", True)
                        ):
                            regime_action = "HOLD"
                        add_shadow_candidate("ml_regime_only", regime_action)
                        regime_name = str(regime_info.get("regime", "RANGE_FLAT"))
                        trend_action = "BUY" if regime_name == "BULL_TREND" else "SELL" if regime_name == "BEAR_TREND" else "HOLD"
                        add_shadow_candidate("regime_trend", trend_action)
                        candle_diagnostics.update({
                            "weekday_local": local_dt.strftime("%A"),
                            "weekday_local_number": local_dt.weekday(),
                            "hour_local": local_dt.hour,
                            "session_name": session_name,
                            "market_regime": regime_info,
                            "shadow_candidates": shadow_candidates,
                            "shadow_evaluation_note": "Гипотетические варианты; не влияют на действующие сигналы.",
                        })
                        pred_diag = prediction.get("diagnostics", {}) or {}
                        candle_diagnostics["model_diagnostics"] = {
                            key: pred_diag.get(key) for key in (
                                "model_accuracy", "model_reliable", "samples_count", "buy_probability",
                                "sell_probability", "min_probability", "intercept", "primary_driver",
                            ) if key in pred_diag
                        }
                        candle_diagnostics["model_action"] = raw_action

                        # Блокируем только новые сигналы. Анализ и запись свечей продолжаются.
                        if ks_active and signal_guard_enabled:
                            lock_reason = f"Ограничитель новых сигналов: {ks_reason}"
                            log_candle_analysis(
                                sym, close_p, "HOLD", 0.0,
                                "🛑 Риск-лимит: новые сигналы приостановлены",
                                lock_reason, model_snapshot_id, candle_diagnostics,
                            )
                            continue

                        # 3. ИНДИВИДУАЛЬНЫЙ ФИЛЬТР СЕССИИ И БОКОВИКА (ADX)
                        allowed, block_reason = check_asset_trading_allowed(sym, candle=latest_candle, check_time=now_utc)
                        if not allowed:
                            logger.info(f"[{sym}] Пропуск: {block_reason}")
                            log_candle_analysis(sym, close_p, "HOLD", 0.0, "⏸ Вне сессии / Флэт", block_reason,
                                                model_snapshot_id, candle_diagnostics)
                            continue

                        # 3.1. ЗАЩИТНЫЙ ТАЙМ-АУТ ПОСЛЕ СЕРИИ СТОПОВ ПО АКТИВУ
                        loss_ok, loss_reason = check_symbol_consecutive_losses(sym, cooldown_minutes=90)
                        if not loss_ok:
                            logger.info(loss_reason)
                            log_candle_analysis(sym, close_p, "HOLD", 0.0, "⏸ Тайм-аут актива", loss_reason,
                                                model_snapshot_id, candle_diagnostics)
                            continue

                        # 4. ДНЕВНОЙ ЛИМИТ СИГНАЛОВ ПО ЭТОМУ АКТИВУ (в боевом режиме)
                        sym_signals_today = get_today_symbol_signal_count(sym)
                        max_sym_signals = profile.get("max_signals_per_day", 3)
                        if not DEMO_MODE and sym_signals_today >= max_sym_signals:
                            logger.info(f"[{sym}] Достигнут лимит сигналов на день ({sym_signals_today}/{max_sym_signals}). Отдых.")
                            log_candle_analysis(sym, close_p, "HOLD", 0.0, "⏸ Дневной лимит актива",
                                                f"{sym_signals_today}/{max_sym_signals} сигналов",
                                                model_snapshot_id, candle_diagnostics)
                            continue

                        # 5. ОБЩИЙ ДНЕВНОЙ ЛИМИТ СИГНАЛОВ ВСЕГО БОТА (в боевом режиме)
                        if not DEMO_MODE and daily_stats.get("total_signals", 0) >= KILL_SWITCH_MAX_DAILY_SIGNALS:
                            logger.info(f"[{sym}] Достигнут дневной потолок сигналов ({KILL_SWITCH_MAX_DAILY_SIGNALS}).")
                            log_candle_analysis(sym, close_p, "HOLD", 0.0, "⏸ Дневной лимит бота",
                                                "Защита от овертрейдинга", model_snapshot_id, candle_diagnostics)
                            continue

                        # 6. НОВОСТНОЙ ЩИТ (Economic Calendar Shield)
                        news_info = fetch_news_sentiment(sym)
                        candle_diagnostics["news"] = news_info
                        if NEWS_FILTER_ENABLED and news_info["shield_active"]:
                            logger.info(f"[{sym}] НОВОСТНОЙ ЩИТ АКТИВЕН: {news_info['shield_reason']}. Блокировка.")
                            log_candle_analysis(sym, close_p, "HOLD", 0.0, "🛡 Новостной щит",
                                                news_info["shield_reason"], model_snapshot_id,
                                                {**candle_diagnostics, "news": news_info})
                            continue

                        # 7. ИНДИВИДУАЛЬНЫЙ ML ПРОГНОЗ уже рассчитан для теневого журнала выше.
                        action = prediction["action"]
                        prob = prediction["probability"]
                        reason = prediction["reason"]

                        logger.info(f"[{sym}] ML Вердикт: {action} ({prob:.1%}) — {reason} | Режим: {regime_info['regime']}")
                        outcome_label = f"ML {action}"

                        # 8. СТРУКТУРНЫЙ, РЕЖИМНЫЙ И МУЛЬТИ-ТАЙМФРЕЙМ ФИЛЬТР
                        if action in ("BUY", "SELL"):
                            ema_200 = float(latest_candle.get("ema_200", close_p))
                            ema_50 = float(latest_candle.get("ema_50", close_p))
                            ema_21 = float(latest_candle.get("ema_21", close_p))
                            rsi_val = float(latest_candle.get("rsi", 50.0))
                            rsi_diff = float(latest_candle.get("rsi_diff", 0.0))
                            htf_trend = float(latest_candle.get("htf_trend", 0.0))

                            # 8.1. СООТВЕТСТВИЕ РЕЖИМУ РЫНКА (Запрет контртренда в сильном тренде!)
                            if action == "BUY" and not regime_info["allow_buy"]:
                                logger.info(f"[{sym}] BUY заблокирован: {regime_info['description']}. Запрет покупки против нисходящего тренда.")
                                action = "HOLD"
                                outcome_label = "❌ Контртренд (Bear Trend)"
                            elif action == "SELL" and not regime_info["allow_sell"]:
                                logger.info(f"[{sym}] SELL заблокирован: {regime_info['description']}. Запрет продажи против восходящего тренда.")
                                action = "HOLD"
                                outcome_label = "❌ Контртренд (Bull Trend)"

                            # 8.2. СТАРШИЙ ЧАСОВОЙ ТРЕНД (HTF H1 Proxy)
                            elif action == "BUY" and htf_trend < 0.0 and profile.get("strict_ema200", True):
                                if prob < 0.72:
                                    logger.info(f"[{sym}] BUY отклонен: старший часовой тренд H1 нисходящий (оценка направления {prob:.1%} < 72%).")
                                    action = "HOLD"
                                    outcome_label = "❌ Против H1 тренда"
                            elif action == "SELL" and htf_trend > 0.0 and profile.get("strict_ema200", True):
                                if prob < 0.72:
                                    logger.info(f"[{sym}] SELL отклонен: старший часовой тренд H1 восходящий (оценка направления {prob:.1%} < 72%).")
                                    action = "HOLD"
                                    outcome_label = "❌ Против H1 тренда"

                            # 8.3. ЗАЩИТА ОТ ЛОВЛИ ПАДАЮЩИХ НОЖЕЙ (RSI Hook)
                            elif action == "BUY" and rsi_val < 32.0 and rsi_diff < 0.0:
                                logger.info(f"[{sym}] BUY отклонен: ловля падающего ножа (RSI={rsi_val:.1f} падает, разворотный крюк отсутствует).")
                                action = "HOLD"
                                outcome_label = "❌ Ловля ножа (RSI падает)"
                            elif action == "SELL" and rsi_val > 68.0 and rsi_diff > 0.0:
                                logger.info(f"[{sym}] SELL отклонен: продажа против ракеты (RSI={rsi_val:.1f} растет, разворотный крюк отсутствует).")
                                action = "HOLD"
                                outcome_label = "❌ Шорт против ракеты"

                            # 8.4. КЛАССИЧЕСКИЙ ФИЛЬТР СРЕДНИХ (EMA 200 / EMA 50)
                            elif action == "BUY":
                                if profile.get("strict_ema200", True) and close_p < ema_200:
                                    logger.info(f"[{sym}] BUY отклонен: цена ({close_p:.2f}) ниже базовой EMA 200 ({ema_200:.2f}). Тренд нисходящий.")
                                    action = "HOLD"
                                    outcome_label = "❌ Против тренда EMA200"
                                elif close_p < ema_50 or ema_21 < ema_50:
                                    logger.info(f"[{sym}] BUY отклонен: цена ниже EMA50 или нисходящий веер EMA.")
                                    action = "HOLD"
                                    outcome_label = "❌ Против тренда EMA50"
                                elif rsi_val > 68.0:
                                    logger.info(f"[{sym}] BUY отклонен: RSI={rsi_val:.1f} перекуплен (>68). Опасность покупки на пике.")
                                    action = "HOLD"
                                    outcome_label = f"❌ Перекуплен RSI={rsi_val:.1f}"

                            elif action == "SELL":
                                if profile.get("strict_ema200", True) and close_p > ema_200:
                                    logger.info(f"[{sym}] SELL отклонен: цена ({close_p:.2f}) выше базовой EMA 200 ({ema_200:.2f}). Тренд восходящий.")
                                    action = "HOLD"
                                    outcome_label = "❌ Против тренда EMA200"
                                elif close_p > ema_50 or ema_21 > ema_50:
                                    logger.info(f"[{sym}] SELL отклонен: цена выше EMA50 или восходящий веер EMA.")
                                    action = "HOLD"
                                    outcome_label = "❌ Против тренда EMA50"
                                elif rsi_val < 32.0:
                                    logger.info(f"[{sym}] SELL отклонен: RSI={rsi_val:.1f} перепродан (<32). Опасность шорта на дне.")
                                    action = "HOLD"
                                    outcome_label = f"❌ Перепродан RSI={rsi_val:.1f}"

                        # FX uses Groq's pair-relative classification; keyword sentiment is
                        # retained only as diagnostic context and never drives FX direction.
                        is_forex_pair = profile.get("category") == "Forex Major"
                        news_status = str(news_info.get("news_status", "unknown"))
                        if (
                            action in ("BUY", "SELL")
                            and NEWS_FILTER_ENABLED
                            and is_forex_pair
                            and news_status in {"source_unavailable", "analysis_failed", "not_configured", "disabled", "unknown"}
                        ):
                            failure_reason = {
                                "source_unavailable": "источник не вернул проверяемые новости",
                                "analysis_failed": "Groq не смог завершить анализ",
                                "not_configured": "не задан GROQ_API_KEY",
                                "disabled": "AI-анализ новостей отключён",
                                "unknown": "нет статуса проверки",
                            }.get(news_status, "анализ недоступен")
                            logger.warning("[%s] %s — %s; новый FX-сигнал заблокирован.", sym, failure_reason, news_status)
                            action = "HOLD"
                            outcome_label = "🛡 Новостная проверка не пройдена"

                        ai_news_actionable = bool(
                            NEWS_FILTER_ENABLED and is_forex_pair and news_info.get("directional_filter_applied")
                        )
                        if action == "BUY" and (
                            (NEWS_FILTER_ENABLED and not is_forex_pair and news_info["score"] <= -0.5)
                            or (ai_news_actionable and news_info.get("pair_bias") == "BEARISH")
                        ):
                            logger.info(f"[{sym}] BUY отклонен: сильный негативный новостной фон ({news_info['score']}).")
                            action = "HOLD"
                            outcome_label = "❌ Новостной уклон против BUY"
                        elif action == "SELL" and (
                            (NEWS_FILTER_ENABLED and not is_forex_pair and news_info["score"] >= 0.5)
                            or (ai_news_actionable and news_info.get("pair_bias") == "BULLISH")
                        ):
                            logger.info(f"[{sym}] SELL отклонен: сильный позитивный новостной фон ({news_info['score']}).")
                            action = "HOLD"
                            outcome_label = "❌ Новостной уклон против SELL"

                        # 10. ГЕНЕРАЦИЯ СИГНАЛА И ДВИЖОК ПИРАМИДИНГА / ДОБОРА НА ОТКАТЕ
                        if action in ("BUY", "SELL"):
                            pyramid_ok, pyramid_msg = check_pyramiding_allowed(sym, action, close_p, atr_val, probability=prob)
                            if not pyramid_ok:
                                logger.info(f"[{sym}] Сигнал {action} отклонен: {pyramid_msg}")
                                outcome_label = f"⏳ {pyramid_msg.split(':')[0]}" if ":" in pyramid_msg else "⏳ Доливка отклонена"
                                action = "HOLD"
                            else:
                                logger.info(f"[{sym}] {pyramid_msg}")

                                # Проверка кулдауна с корректным учетом часовых поясов
                                active_signals = get_open_signals()
                                same_dir_signals = [s for s in active_signals if s.get("symbol") == sym and s["direction"] == action]
                                allow_signal = True

                                if same_dir_signals:
                                    last_sig = same_dir_signals[-1]
                                    try:
                                        last_dt = datetime.fromisoformat(last_sig["created_at"])
                                        if last_dt.tzinfo is None:
                                            last_dt = last_dt.replace(tzinfo=timezone.utc)
                                        sig_age_min = (now_utc - last_dt).total_seconds() / 60.0
                                        # При пирамидинге (доливке в прибыль) пауза между сделками 10 мин
                                        pyramid_cd = 10.0
                                        if sig_age_min < pyramid_cd:
                                            logger.info(f"[{sym}] Пауза доливки: прошло {sig_age_min:.0f} из {pyramid_cd:.0f} мин.")
                                            allow_signal = False
                                            outcome_label = f"⏳ Пауза доливки #{last_sig['id']}"
                                    except Exception as ex_dt:
                                        logger.warning(f"Ошибка проверки времени кулдауна: {ex_dt}")

                                if allow_signal:
                                    logger.info(f"[{sym}] {pyramid_msg}")
                                    levels = calculate_risk_levels(action, close_p, atr_val, symbol=sym)
                                    session_name = get_current_trading_session_name(now_utc)

                                    # Собираем исчерпывающие диагностические данные для детального анализа сделки
                                    try:
                                        local_dt = now_utc.astimezone(ZoneInfo("Europe/Chisinau"))
                                        local_time_str = local_dt.strftime("%Y-%m-%d %H:%M:%S")
                                        is_after_17 = local_dt.hour >= 17
                                    except Exception:
                                        local_time_str = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
                                        is_after_17 = False

                                    model_reference = ml_model.get_model_snapshot_reference(sym)

                                    diagnostic_payload = {
                                        "symbol": sym,
                                        "direction": action,
                                        "created_at_utc": now_utc.isoformat(),
                                        "created_at_local": local_time_str,
                                        "is_after_17_chisinau": is_after_17,
                                        "session_name": session_name,
                                        "category": profile.get("category", ""),
                                        "market_regime": regime_info.get("regime", "RANGE_FLAT"),
                                        "pyramiding_info": pyramid_msg,
                                        "prices": {
                                            "open": float(latest_candle.get("open", close_p)),
                                            "high": float(latest_candle.get("high", close_p)),
                                            "low": float(latest_candle.get("low", close_p)),
                                            "close": float(close_p),
                                            "volume": float(latest_candle.get("volume", 0.0))
                                        },
                                        "market_data_source": df.attrs.get("market_data_source", "unknown"),
                                        "training_features": {
                                            key: _finite_number(latest_candle.get(key))
                                            for key in ("rsi", "dist_ema_21", "dist_ema_50", "dist_ema_200", "ema_trend",
                                                        "atr_pct", "adx", "plus_di", "minus_di", "macd", "macd_hist",
                                                        "return_1", "return_3", "return_5")
                                        },
                                        "indicators": {
                                            "rsi": float(latest_candle.get("rsi", 50.0)),
                                            "atr": float(atr_val),
                                            "atr_pct": float(latest_candle.get("atr_pct", 0.0)),
                                            "adx": float(adx_val),
                                            "plus_di": float(latest_candle.get("plus_di", 0.0)),
                                            "minus_di": float(latest_candle.get("minus_di", 0.0)),
                                            "macd": float(latest_candle.get("macd", 0.0)),
                                            "macd_hist": float(latest_candle.get("macd_hist", 0.0)),
                                            "ema_21": float(latest_candle.get("ema_21", close_p)),
                                            "ema_50": float(latest_candle.get("ema_50", close_p)),
                                            "ema_200": float(latest_candle.get("ema_200", close_p)),
                                            "dist_ema_200": float(latest_candle.get("dist_ema_200", 0.0)),
                                            "ema_trend": float(latest_candle.get("ema_trend", 0.0)),
                                            "htf_trend": float(latest_candle.get("htf_trend", 0.0)),
                                            "return_1": float(latest_candle.get("return_1", 0.0)),
                                            "return_3": float(latest_candle.get("return_3", 0.0)),
                                            "return_5": float(latest_candle.get("return_5", 0.0)),
                                        },
                                        "ml_prediction": prediction.get("diagnostics", {}),
                                        "model_snapshot": model_reference,
                                        "ml_action": action,
                                        "ml_probability": float(prob),
                                        "ml_reason": reason,
                                        "news": {
                                            "shield_active": bool(news_info.get("shield_active", False)),
                                            "shield_reason": str(news_info.get("shield_reason", "")),
                                            "score": float(news_info.get("score", 0.0)),
                                            "label": str(news_info.get("label", "Neutral")),
                                            "top_headline": str(news_info.get("top_headline", "")),
                                            "source": str(news_info.get("source", "")),
                                            "fetched_at_utc": news_info.get("fetched_at_utc"),
                                            "cache_hit": bool(news_info.get("cache_hit", False)),
                                            "cache_age_seconds": _finite_number(news_info.get("cache_age_seconds")),
                                            "article_count": int(news_info.get("article_count", 0)),
                                            "news_available": bool(news_info.get("news_available", False)),
                                            "news_status": str(news_info.get("news_status", "unknown")),
                                            "source_errors": news_info.get("source_errors", []),
                                            "articles": news_info.get("articles", []),
                                            "directional_filter_applied": bool(ai_news_actionable if is_forex_pair else NEWS_FILTER_ENABLED),
                                            "directional_filter_note": str(news_info.get("directional_filter_note", "")),
                                            "ai_pair_bias": news_info.get("pair_bias"),
                                            "ai_confidence": int(news_info.get("ai_confidence", 0)),
                                            "ai_pair_relevance": int(news_info.get("ai_pair_relevance", 0)),
                                            "ai_actionable": bool(news_info.get("ai_actionable", False)),
                                            "ai_reason": str(news_info.get("ai_reason", "")),
                                            "ai_model": news_info.get("ai_model"),
                                            "ai_analyzed_at_utc": news_info.get("ai_analyzed_at_utc"),
                                            "text_sentiment_score": float(news_info.get("text_sentiment_score", 0.0)),
                                        },
                                        "risk": {
                                            "entry_price": float(levels["entry_price"]),
                                            "take_profit": float(levels["take_profit"]),
                                            "stop_loss": float(levels["stop_loss"]),
                                            "risk_reward_ratio": str(levels.get("risk_reward_ratio", "1:1.33")),
                                            "recommended_lot": float(levels.get("recommended_lot", 0.01)),
                                            "sl_distance": float(levels.get("sl_distance", 0.0)),
                                            "tp_distance": float(levels.get("tp_distance", 0.0))
                                        },
                                        "asset_profile": {
                                            "min_adx": profile.get("min_adx"),
                                            "min_probability": profile.get("min_probability")
                                        }
                                    }

                                    # Сохранение в базу данных с расширенным диагностическим пакетом
                                    sig_id = save_signal(
                                        symbol=sym,
                                        direction=action,
                                        entry_price=levels["entry_price"],
                                        take_profit=levels["take_profit"],
                                        stop_loss=levels["stop_loss"],
                                        atr=levels["atr"],
                                        probability=prob,
                                        diagnostic_data=diagnostic_payload,
                                        model_snapshot_id=model_reference.get("snapshot_id")
                                    )
                                    live_signal_created = bool(sig_id)

                                    logger.info(f"[{sym}] Сформирован сигнал #{sig_id}: {action} @ {levels['entry_price']}, TP: {levels['take_profit']}, SL: {levels['stop_loss']}")
                                    outcome_label = f"✅ Сигнал #{sig_id} {action}"

                                    # Отправка в Telegram с полным контекстом
                                    sent_msg_id = notifier.send_trade_signal(
                                        signal_id=sig_id,
                                        symbol=sym,
                                        direction=action,
                                        entry_price=levels["entry_price"],
                                        stop_loss=levels["stop_loss"],
                                        take_profit=levels["take_profit"],
                                        probability=prob,
                                        atr=levels["atr"],
                                        risk_reward=levels["risk_reward_ratio"],
                                        session_name=session_name,
                                        recommended_lot=levels.get("recommended_lot", 0.01),
                                        news_sentiment=news_info["label"],
                                        headline=news_info["top_headline"],
                                        news_reason=news_info.get("ai_reason", ""),
                                        adx=adx_val,
                                        asset_category=profile.get("category", ""),
                                        scaling_info=pyramid_msg
                                    )
                                    if sent_msg_id and sig_id:
                                        try:
                                            set_signal_message_id(sig_id, sent_msg_id)
                                        except Exception as e:
                                            logger.warning(f"Не удалось связать message_id с сигналом #{sig_id}: {e}")

                        # Записываем в журнал анализов для кнопки "📊 Статус Бота"
                        prediction_diagnostics = prediction.get("diagnostics", {}) or {}
                        compact_model_diagnostics = {
                            key: prediction_diagnostics.get(key)
                            for key in (
                                "model_accuracy", "model_reliable", "samples_count",
                                "buy_probability", "sell_probability", "min_probability",
                                "intercept", "primary_driver",
                            )
                            if key in prediction_diagnostics
                        }
                        candle_diagnostics.update({
                            "market_regime": regime_info,
                            "news": news_info,
                            "model_action": prediction.get("action"),
                            "filtered_action": action,
                            "model_reason": reason,
                            "model_diagnostics": compact_model_diagnostics,
                        })
                        if live_signal_created and action in ("BUY", "SELL"):
                            add_shadow_candidate("current_logic", action)
                        candle_diagnostics["shadow_candidates"] = shadow_candidates
                        candle_diagnostics["filtered_action"] = action
                        log_candle_analysis(sym, close_p, action, prob, outcome_label, reason,
                                            model_snapshot_id, candle_diagnostics)

                except RateLimitError as e:
                    logger.warning(f"[{sym}] Rate limit Twelve Data: {e}. Пауза 10 сек...")
                    log_operational_event("market_data_rate_limited", "main", {"symbol": sym, "error": str(e)[:2000]})
                    time.sleep(10)
                except Exception as e:
                    logger.error(f"Ошибка при обработке {sym}: {e}", exc_info=False)
                    log_operational_event("symbol_cycle_failed", "main", {
                        "symbol": sym, "candle_timestamp": str(locals().get("latest_timestamp", "")),
                        "error_type": type(e).__name__, "error": str(e)[:4000],
                    })

            # 3. Плановое обновление candle-моделей или ручной запрос пользователя.
            elapsed_hours = (time.time() - last_retrain_time) / 3600.0
            manual_request = consume_retrain_request()
            if manual_request or elapsed_hours >= RETRAIN_INTERVAL_HOURS:
                trigger_reason = "по вашему запросу из Telegram" if manual_request else f"плановое (каждые {RETRAIN_INTERVAL_HOURS} ч)"
                logger.info(f"Запуск индивидуального самообучения моделей ({trigger_reason})...")

                candidate_count = 0
                activated_count = 0
                evaluated_accuracies = []
                for s in SYMBOLS:
                    try:
                        c_df = fetcher.fetch_time_series(symbol=s, outputsize=TRAINING_CANDLES_COUNT)
                        if not c_df.empty:
                            save_candles(c_df, symbol=s)
                            fresh_with_ind = calculate_indicators(c_df, atr_period=ATR_PERIOD)
                            if ml_model.train(fresh_with_ind, symbol=s, activate=False):
                                candidate_count += 1
                                if ml_model.last_training_activated.get(s, False):
                                    activated_count += 1
                                    evaluated_accuracies.append(ml_model.accuracies.get(s, 0.0))
                        time.sleep(1)
                    except Exception as ex:
                        logger.warning(f"[{s}] Ошибка обновления модели: {ex}")

                if candidate_count > 0:
                    try:
                        notifier.send_retrain_notification(
                            candidate_count, (sum(evaluated_accuracies) / len(evaluated_accuracies)) if evaluated_accuracies else ml_model.last_accuracy,
                            activated=activated_count > 0, activated_symbols=activated_count,
                        )
                    except Exception:
                        pass
                # Also back off after a failed/insufficient-data attempt; otherwise
                # the scheduled path would retry the entire training batch every loop.
                last_retrain_time = time.time()
                log_operational_event("retraining_batch_finished", "main", {
                    "trigger": trigger_reason, "requested_symbols": list(SYMBOLS),
                    "candidate_symbols": int(candidate_count),
                    "active_models_changed": activated_count > 0,
                    "activated_symbols": activated_count,
                })

        except Exception as e:
            logger.error(f"Непредвиденная ошибка в основном цикле: {e}", exc_info=True)
            log_operational_event("main_loop_failed", "main", {"error_type": type(e).__name__, "error": str(e)[:4000]})

        # Пауза перед следующим циклом опроса
        for _ in range(POLL_INTERVAL_SECONDS):
            if not running:
                break
            time.sleep(1)

    logger.info("Бот завершил работу.")
    log_operational_event("process_stopped", "main", {})


if __name__ == "__main__":
    main()
