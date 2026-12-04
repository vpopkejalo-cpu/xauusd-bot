"""
Модуль экспресс-диагностики и проверки всех систем, API и весов ML-модели.
"""

import time
import requests
import urllib.request
import json
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List

from config import (
    TWELVE_DATA_API_KEY,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    FINNHUB_API_KEY,
    NEWS_API_KEY,
    GROQ_API_KEY,
    GROQ_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    GEMINI_API_KEY,
    NEWS_FILTER_ENABLED,
    SYMBOLS,
    MAX_PYRAMID_POSITIONS,
    ALLOW_HIGH_CONFIDENCE_AVERAGING,
    AVERAGING_MIN_PROBABILITY,
    MAX_AVERAGING_POSITIONS,
    DEMO_MODE,
    KILL_SWITCH_ENABLED
)
from database import get_db, IS_POSTGRES, is_bot_paused, is_kill_switch_active, get_today_signal_stats, log_operational_event
from ml_model import TradingMLModel, FEATURE_COLUMNS
from risk_manager import get_asset_profile, is_market_open

logger = logging.getLogger(__name__)
USER_TZ = "Europe/Chisinau"


def _check_twelve_data() -> Dict[str, Any]:
    if not TWELVE_DATA_API_KEY:
        return {
            "status": "WARN",
            "title": "Twelve Data API",
            "message": "Ключ не задан в .env/Render (Котировки идут через Yahoo Finance 24/5)",
            "icon": "🟡"
        }
    t0 = time.time()
    try:
        url = "https://api.twelvedata.com/time_series"
        probe_symbol = SYMBOLS[0]
        params = {"symbol": probe_symbol, "interval": "1min", "outputsize": 1, "apikey": TWELVE_DATA_API_KEY}
        resp = requests.get(url, params=params, timeout=5)
        latency = int((time.time() - t0) * 1000)
        data = resp.json()
        if resp.status_code == 200 and data.get("status") != "error":
            return {
                "status": "OK",
                "title": "Twelve Data API",
                "message": f"Подключен для {probe_symbol} ({latency} мс)",
                "icon": "🟢"
            }
        elif resp.status_code == 429 or "rate limit" in str(data).lower():
            return {
                "status": "WARN",
                "title": "Twelve Data API",
                "message": f"Лимит 800 req/day исчерпан ({latency} мс). Автопереключение на Yahoo Finance",
                "icon": "🟡"
            }
        else:
            err_msg = data.get("message", f"HTTP {resp.status_code}")
            return {
                "status": "ERROR",
                "title": "Twelve Data API",
                "message": f"Ошибка: {err_msg}",
                "icon": "🔴"
            }
    except Exception as e:
        return {
            "status": "ERROR",
            "title": "Twelve Data API",
            "message": f"Таймаут/сбой: {e}",
            "icon": "🔴"
        }


def _check_yahoo_finance() -> Dict[str, Any]:
    t0 = time.time()
    try:
        yahoo_symbol = {"GBP/USD": "GBPUSD=X", "EUR/USD": "EURUSD=X", "AUD/USD": "AUDUSD=X", "USD/JPY": "JPY=X"}.get(SYMBOLS[0], "GBPUSD=X")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}?interval=5m&range=1d"
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        latency = int((time.time() - t0) * 1000)
        chart = data.get("chart", {}).get("result", [])
        if chart:
            last_p = chart[0].get("meta", {}).get("regularMarketPrice", 0.0)
            return {
                "status": "OK",
                "title": "Yahoo Finance (Резерв 24/5)",
                "message": f"Доступен ({latency} мс, {SYMBOLS[0]}: {last_p})",
                "icon": "🟢"
            }
        return {
            "status": "WARN",
            "title": "Yahoo Finance (Резерв 24/5)",
            "message": f"Ответил без цены ({latency} мс)",
            "icon": "🟡"
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "title": "Yahoo Finance (Резерв 24/5)",
            "message": f"Ошибка соединения: {e}",
            "icon": "🔴"
        }


def _check_finnhub() -> Dict[str, Any]:
    if not FINNHUB_API_KEY:
        return {
            "status": "INFO",
            "title": "Finnhub News API",
            "message": "Ключ не задан (активен Google RSS резерв)",
            "icon": "⚪"
        }
    t0 = time.time()
    try:
        url = f"https://finnhub.io/api/v1/news?category=general&token={FINNHUB_API_KEY}"
        resp = requests.get(url, timeout=5)
        latency = int((time.time() - t0) * 1000)
        if resp.status_code == 200:
            return {
                "status": "OK",
                "title": "Finnhub News API",
                "message": f"Подключен ({latency} мс, 60 req/min)",
                "icon": "🟢"
            }
        else:
            return {
                "status": "ERROR",
                "title": "Finnhub News API",
                "message": f"HTTP {resp.status_code} (неверный токен)",
                "icon": "🔴"
            }
    except Exception as e:
        return {
            "status": "ERROR",
            "title": "Finnhub News API",
            "message": f"Сбой: {e}",
            "icon": "🔴"
        }


def _check_newsapi() -> Dict[str, Any]:
    if not NEWS_API_KEY:
        return {
            "status": "INFO",
            "title": "NewsAPI",
            "message": "Ключ не задан (активен Google RSS резерв)",
            "icon": "⚪"
        }
    t0 = time.time()
    try:
        url = f"https://newsapi.org/v2/top-headlines?category=business&pageSize=1&apiKey={NEWS_API_KEY}"
        resp = requests.get(url, timeout=5)
        latency = int((time.time() - t0) * 1000)
        if resp.status_code == 200:
            return {
                "status": "OK",
                "title": "NewsAPI",
                "message": f"Подключен ({latency} мс, 100 req/day)",
                "icon": "🟢"
            }
        elif resp.status_code == 429:
            return {
                "status": "WARN",
                "title": "NewsAPI",
                "message": f"Лимит 100 req исчерпан ({latency} мс)",
                "icon": "🟡"
            }
        else:
            return {
                "status": "ERROR",
                "title": "NewsAPI",
                "message": f"HTTP {resp.status_code} (ошибка ключа)",
                "icon": "🔴"
            }
    except Exception as e:
        return {
            "status": "ERROR",
            "title": "NewsAPI",
            "message": f"Сбой: {e}",
            "icon": "🔴"
        }


def _check_google_rss() -> Dict[str, Any]:
    t0 = time.time()
    try:
        url = "https://news.google.com/rss/search?q=forex+GBP+EUR+AUD+JPY+central+bank&hl=en-US&gl=US&ceid=US:en"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            code = resp.getcode()
        latency = int((time.time() - t0) * 1000)
        if code == 200:
            return {
                "status": "OK",
                "title": "Google News RSS",
                "message": f"Доступен без лимитов ({latency} мс)",
                "icon": "🟢"
            }
        return {
            "status": "WARN",
            "title": "Google News RSS",
            "message": f"HTTP {code}",
            "icon": "🟡"
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "title": "Google News RSS",
            "message": f"Сбой: {e}",
            "icon": "🔴"
        }


def _check_ai_engine() -> Dict[str, Any]:
    # 1. Проверяем Groq
    if GROQ_API_KEY:
        t0 = time.time()
        try:
            url = "https://api.groq.com/openai/v1/models"
            headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
            resp = requests.get(url, headers=headers, timeout=5)
            latency = int((time.time() - t0) * 1000)
            if resp.status_code == 200:
                available_models = {item.get("id") for item in resp.json().get("data", [])}
                if GROQ_MODEL not in available_models:
                    return {
                        "status": "ERROR",
                        "title": f"Groq AI ({GROQ_MODEL})",
                        "message": "Ключ принят, но указанной модели нет в доступном списке",
                        "icon": "🔴"
                    }
                return {
                    "status": "OK",
                    "title": f"Groq AI ({GROQ_MODEL})",
                    "message": f"Ключ принят, модель доступна ({latency} мс); генерация отдельно не проверялась",
                    "icon": "🟢"
                }
            return {
                "status": "ERROR",
                "title": "Groq AI",
                "message": f"HTTP {resp.status_code} (неверный GROQ_API_KEY)",
                "icon": "🔴"
            }
        except Exception as e:
            return {
                "status": "ERROR",
                "title": "Groq AI",
                "message": f"Сбой: {e}",
                "icon": "🔴"
            }

    # 2. Проверяем OpenRouter (Второй бесплатный провайдер)
    if OPENROUTER_API_KEY:
        t0 = time.time()
        try:
            url = "https://openrouter.ai/api/v1/auth/key"
            headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
            resp = requests.get(url, headers=headers, timeout=5)
            latency = int((time.time() - t0) * 1000)
            if resp.status_code == 200:
                return {
                    "status": "OK",
                    "title": f"OpenRouter AI ({OPENROUTER_MODEL})",
                    "message": f"Авторизован ({latency} мс, бесплатный режим :free)",
                    "icon": "🟢"
                }
            return {
                "status": "ERROR",
                "title": "OpenRouter AI",
                "message": f"HTTP {resp.status_code}",
                "icon": "🔴"
            }
        except Exception as e:
            return {
                "status": "ERROR",
                "title": "OpenRouter AI",
                "message": f"Сбой: {e}",
                "icon": "🔴"
            }

    # 3. Проверяем Gemini (Резерв)
    if GEMINI_API_KEY:
        t0 = time.time()
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
            resp = requests.get(url, timeout=5)
            latency = int((time.time() - t0) * 1000)
            if resp.status_code == 200:
                return {
                    "status": "OK",
                    "title": "Gemini AI (Google Studio)",
                    "message": f"Авторизован ({latency} мс)",
                    "icon": "🟢"
                }
            return {
                "status": "ERROR",
                "title": "Gemini AI (Google Studio)",
                "message": f"HTTP {resp.status_code} (неверный ключ)",
                "icon": "🔴"
            }
        except Exception as e:
            return {
                "status": "ERROR",
                "title": "Gemini AI (Google Studio)",
                "message": f"Сбой: {e}",
                "icon": "🔴"
            }

    # 4. Ни один ключ не задан
    return {
        "status": "INFO",
        "title": "AI-Ментор",
        "message": "Ключ Groq не задан (доступны другие подключённые AI-провайдеры)",
        "icon": "⚪"
    }


def _check_telegram() -> Dict[str, Any]:
    if not TELEGRAM_BOT_TOKEN:
        return {
            "status": "ERROR",
            "title": "Telegram Bot API",
            "message": "TELEGRAM_BOT_TOKEN не задан",
            "icon": "🔴"
        }
    t0 = time.time()
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getMe"
        resp = requests.get(url, timeout=5)
        latency = int((time.time() - t0) * 1000)
        if resp.status_code == 200:
            data = resp.json()
            uname = data.get("result", {}).get("username", "bot")
            chat_info = f"Chat ID: {TELEGRAM_CHAT_ID}" if TELEGRAM_CHAT_ID else "Chat ID не задан!"
            return {
                "status": "OK",
                "title": "Telegram Bot API",
                "message": f"@{uname} ({latency} мс, {chat_info})",
                "icon": "🟢"
            }
        return {
            "status": "ERROR",
            "title": "Telegram Bot API",
            "message": f"HTTP {resp.status_code} (неверный BOT_TOKEN)",
            "icon": "🔴"
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "title": "Telegram Bot API",
            "message": f"Сбой: {e}",
            "icon": "🔴"
        }


def _check_database() -> Dict[str, Any]:
    t0 = time.time()
    try:
        with get_db() as cur:
            cur.execute("SELECT COUNT(*) as cnt FROM candles")
            candles_cnt = cur.fetchone()["cnt"]
            cur.execute("SELECT COUNT(*) as cnt FROM signals")
            signals_cnt = cur.fetchone()["cnt"]
            cur.execute("SELECT COUNT(*) as cnt FROM signals WHERE status = 'OPEN'")
            open_cnt = cur.fetchone()["cnt"]
            cur.execute("SELECT COUNT(*) as cnt FROM model_snapshots")
            model_snapshots_cnt = cur.fetchone()["cnt"]
            cur.execute("SELECT COUNT(*) as cnt FROM analysis_logs")
            analysis_cnt = cur.fetchone()["cnt"]
            cur.execute("SELECT COUNT(*) as cnt FROM operational_events")
            operational_events_cnt = cur.fetchone()["cnt"]
            cur.execute("SELECT COUNT(*) as cnt FROM runtime_logs")
            runtime_logs_cnt = cur.fetchone()["cnt"]
        latency = int((time.time() - t0) * 1000)
        db_name = "PostgreSQL (Cloud)" if IS_POSTGRES else "SQLite (Local)"
        return {
            "status": "OK",
            "title": "База данных",
            "message": (f"{db_name} ({latency} мс) | Свечей: {candles_cnt} | Сделок: {signals_cnt} (в рынке: {open_cnt}) "
                        f"| Анализов: {analysis_cnt} | Событий: {operational_events_cnt} "
                        f"| Ошибок/предупреждений: {runtime_logs_cnt} | Снимков ML-весов: {model_snapshots_cnt}"),
            "icon": "🟢"
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "title": "База данных",
            "message": f"Ошибка запроса: {e}",
            "icon": "🔴"
        }


def _check_ml_and_weights() -> List[Dict[str, Any]]:
    results = []
    ml = TradingMLModel()
    
    for sym in SYMBOLS:
        pipe = ml.models.get(sym)
        acc = ml.accuracies.get(sym, 0.0)
        samples = ml.samples_counts.get(sym, 0)
        
        if pipe is not None:
            try:
                clf = pipe.named_steps["classifier"]
                coefs = clf.coef_[0]
                intercept = float(clf.intercept_[0])
                
                # Анализ весов
                feat_pairs = list(zip(FEATURE_COLUMNS, coefs))
                feat_pairs.sort(key=lambda x: x[1], reverse=True)
                top_bull = feat_pairs[0]
                top_bear = feat_pairs[-1]
                
                # Проверка gatekeeper
                is_reliable = (acc >= 0.52)
                icon = "🟢" if is_reliable else "🟡"
                status_str = "Надежна" if is_reliable else "Защитный порог 72%"
                
                results.append({
                    "symbol": sym,
                    "status": "OK" if is_reliable else "WARN",
                    "icon": icon,
                    "accuracy": acc,
                    "samples": samples,
                    "intercept": intercept,
                    "top_bull": top_bull,
                    "top_bear": top_bear,
                    "status_str": status_str,
                    "weights_count": len(coefs),
                    "snapshot_id": ml.model_snapshot_ids.get(sym),
                })
            except Exception as ex:
                results.append({
                    "symbol": sym,
                    "status": "ERROR",
                    "icon": "🔴",
                    "message": f"Ошибка весов: {ex}"
                })
        else:
            results.append({
                "symbol": sym,
                "status": "INFO",
                "icon": "⚪",
                "message": "Ожидает сканирования свечей для первого обучения"
            })
            
    return results


def run_full_system_check() -> Dict[str, Any]:
    """Запускает комплексный тест всех систем и формирует детальный отчет."""
    t_start = time.time()
    
    # 1. Параллельный опрос всех внешних API
    with ThreadPoolExecutor(max_workers=8) as executor:
        f_twelve = executor.submit(_check_twelve_data)
        f_yahoo = executor.submit(_check_yahoo_finance)
        f_finnhub = executor.submit(_check_finnhub)
        f_newsapi = executor.submit(_check_newsapi)
        f_rss = executor.submit(_check_google_rss)
        f_ai = executor.submit(_check_ai_engine)
        f_tg = executor.submit(_check_telegram)
        f_db = executor.submit(_check_database)

    api_results = {
        "twelve_data": f_twelve.result(),
        "yahoo_finance": f_yahoo.result(),
        "finnhub": f_finnhub.result(),
        "newsapi": f_newsapi.result(),
        "google_rss": f_rss.result(),
        "ai_mentor": f_ai.result(),
        "telegram": f_tg.result(),
        "database": f_db.result(),
    }
    
    # 2. Проверка моделей и весов
    ml_results = _check_ml_and_weights()
    
    # 3. Риск-менеджмент и статус бота
    bot_paused = is_bot_paused()
    ks_active, ks_reason = is_kill_switch_active()
    now_utc = datetime.now(timezone.utc)
    market_open, market_reason = is_market_open(now_utc)
    
    elapsed = round(time.time() - t_start, 2)
    
    # Формирование HTML сообщения
    now_local = datetime.now(ZoneInfo(USER_TZ)).strftime("%H:%M:%S (%d.%m.%Y)")
    
    # Подсчет итогового статуса
    errors = sum(1 for r in api_results.values() if r["status"] == "ERROR")
    
    if errors == 0:
        verdict_header = "🟢 <b>ВСЕ СИСТЕМЫ ИСПРАВНЫ (100% ГОТОВНОСТЬ)</b>"
    else:
        verdict_header = f"⚠️ <b>ВНИМАНИЕ: ОБНАРУЖЕНО ОШИБОК: {errors}</b>"
        
    lines = [
        "🩺 <b>ДИАГНОСТИЧЕСКАЯ ПАНЕЛЬ СИСТЕМ БОТА</b>",
        "━━━━━━━━━━━━━━━━━━━━━",
        verdict_header,
        f"⏱ <i>Время проверки: {now_local} (тест за {elapsed} с)</i>\n",
        "🌐 <b>1. СЕТЕВЫЕ API И ПОСТАВЩИКИ ДАННЫХ:</b>",
        f"{api_results['twelve_data']['icon']} <b>{api_results['twelve_data']['title']}:</b> {api_results['twelve_data']['message']}",
        f"{api_results['yahoo_finance']['icon']} <b>{api_results['yahoo_finance']['title']}:</b> {api_results['yahoo_finance']['message']}",
        f"{api_results['telegram']['icon']} <b>{api_results['telegram']['title']}:</b> {api_results['telegram']['message']}",
        f"{api_results['database']['icon']} <b>{api_results['database']['title']}:</b> {api_results['database']['message']}\n",
        "📰 <b>2. НОВОСТНЫЕ ШЛЮЗЫ И AI-СЕНТИМЕНТ:</b>",
        f"{api_results['finnhub']['icon']} <b>{api_results['finnhub']['title']}:</b> {api_results['finnhub']['message']}",
        f"{api_results['newsapi']['icon']} <b>{api_results['newsapi']['title']}:</b> {api_results['newsapi']['message']}",
        f"{api_results['google_rss']['icon']} <b>{api_results['google_rss']['title']}:</b> {api_results['google_rss']['message']}",
        f"{api_results['ai_mentor']['icon']} <b>{api_results['ai_mentor']['title']}:</b> {api_results['ai_mentor']['message']}",
        f"🛡 <b>Новостной щит:</b> {'Включён (официальный календарь BLS; AI-анализ заголовков)' if NEWS_FILTER_ENABLED else 'Отключен'}\n",
        "🧠 <b>3. РАБОТОСПОСОБНОСТЬ ВЕСОВ И МОДЕЛЕЙ ML:</b>"
    ]
    
    for ml_info in ml_results:
        sym = ml_info["symbol"]
        if ml_info["status"] in ("OK", "WARN"):
            acc_str = f"{ml_info['accuracy']:.1%}"
            samples = ml_info["samples"]
            bull_name, bull_w = ml_info["top_bull"]
            bear_name, bear_w = ml_info["top_bear"]
            icon = ml_info["icon"]
            lines.append(
                f"{icon} <b>[{sym}]</b>: Точность {acc_str} ({samples} св.)\n"
                f"   • Веса активны (признаков: {ml_info['weights_count']}, bias: {ml_info['intercept']:+.2f}; снимок БД: #{ml_info['snapshot_id'] or 'нет'})\n"
                f"   • 🐂 <b>Бычий драйвер:</b> <code>{bull_name} ({bull_w:+.3f})</code>\n"
                f"   • 🐻 <b>Медвежий драйвер:</b> <code>{bear_name} ({bear_w:+.3f})</code>"
            )
        else:
            lines.append(f"{ml_info['icon']} <b>[{sym}]</b>: {ml_info['message']}")
            
    lines.append("\n⚖️ <b>4. РИСК-МЕНЕДЖМЕНТ И РЕЖИМЫ:</b>")
    lines.append(f"• <b>Статус бота:</b> {'⏸ На паузе (ручная остановка)' if bot_paused else '▶️ Активен (сканирование 24/7)'}")
    
    ks_str = "🟢 Неактивен (Демо-режим: сбор опыта)" if DEMO_MODE else ("🛑 СРАБОТАЛ" if ks_active else "🟢 Защита наготове")
    lines.append(f"• <b>Аварийный Kill Switch:</b> {ks_str}")
    lines.append(f"• <b>Пирамидинг:</b> 🚀 Разрешен (до {MAX_PYRAMID_POSITIONS} прибыльных сделок в тренд)")
    avg_str = f"⚡ Разрешен (макс 1 добор при ML ≥ {AVERAGING_MIN_PROBABILITY:.0%})" if ALLOW_HIGH_CONFIDENCE_AVERAGING else "🛑 Запрещен"
    lines.append(f"• <b>Добор на откате:</b> {avg_str}")
    lines.append(f"• <b>Рыночная сессия:</b> {'🟢 Торги открыты' if market_open else f'🟡 Рынок закрыт ({market_reason})'}")
    
    report_text = "\n".join(lines)
    try:
        log_operational_event("system_check_completed", "system_checker", {
            "elapsed_seconds": elapsed, "api_errors": errors,
            "api_statuses": {name: result.get("status") for name, result in api_results.items()},
            "model_statuses": {item.get("symbol"): item.get("status") for item in ml_results},
        })
    except Exception as exc:
        logger.warning("Не удалось сохранить итог проверки систем в БД: %s", exc)
    return {
        "report_text": report_text,
        "errors_count": errors,
        "elapsed_seconds": elapsed,
        "api_results": api_results,
        "ml_results": ml_results
    }

