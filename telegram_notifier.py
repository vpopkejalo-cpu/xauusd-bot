"""
Модуль интеграции с Telegram Bot API.
Поддерживает:
1. Нативную постоянную клавиатуру внизу экрана (Reply Keyboard):
   - [ 📊 Статус Бота ] [ 📈 Уровень качества (Винрейт) ]
   - [ ⏸ Поставить на паузу / ▶️ Запустить бота ] [ 🧹 Сброс сделок ]
2. Выбор периода для расчета уровня качества и точности (День, Неделя, Месяц, 3 мес, 6 мес, Год, Всего)
3. Отображение последних 5 анализов рынка для полной прозрачности
4. Интерактивные кнопки под сигналами для подтверждения сделок
5. Управление паузой/запуском бота для экономии ресурсов ночью
"""

import time
import threading
import math
import re
import json
import html
import requests
import logging
from typing import Optional, Dict, Any, List
from config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    MINI_APP_URL,
    SYMBOL,
    SYMBOLS,
    SYMBOL_NAMES,
    KILL_SWITCH_MAX_DAILY_SIGNALS
)
from database import (
    close_all_open_signals,
    update_signal_status,
    get_signal_by_id,
    get_open_signals,
    get_recent_analyses,
    get_winrate_stats,
    get_today_signal_stats,
    is_kill_switch_active,
    set_bot_paused,
    is_bot_paused,
    request_retrain,
    set_signal_message_id,
    set_signal_entered_at,
    get_signal_level_history,
    update_signal_trade_values,
    set_signal_position_quantity,
    set_daily_risk_setup,
    get_daily_risk_setup,
)

logger = logging.getLogger(__name__)

# Часовой пояс пользователя (Молдова)
_USER_TZ = "Europe/Chisinau"


def _mini_app_trade_url(signal_id: int) -> Optional[str]:
    """Build an HTTPS deep link to the trade editor when hosting is configured."""
    if not MINI_APP_URL.startswith("https://"):
        return None
    from urllib.parse import urlencode
    return f"{MINI_APP_URL}/miniapp?{urlencode({'trade_id': int(signal_id)})}"


def _utc_to_local_hhmm(utc_iso: str) -> str:
    """Конвертирует UTC ISO-строку в HH:MM по местному времени пользователя (Europe/Chisinau).
    Если конвертация не удалась — возвращает UTC HH:MM как запасной вариант."""
    try:
        from datetime import datetime, timezone
        from zoneinfo import ZoneInfo
        dt = datetime.fromisoformat(utc_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(ZoneInfo(_USER_TZ)).strftime("%H:%M")
    except Exception:
        return utc_iso[11:16] if len(utc_iso) >= 16 else ""


def format_efficiency_rating(winrate: float, finished_count: int) -> str:
    """Rate TP/SL prediction accuracy; cash profitability is tracked separately."""
    if finished_count == 0:
        return "⚪ (Пока нет закрытых сделок)"
    if winrate >= 75:
        return "⭐⭐⭐⭐⭐ (Высокая точность TP/SL)"
    elif winrate >= 60:
        return "⭐⭐⭐⭐ (Хорошая точность TP/SL)"
    elif winrate >= 50:
        return "⭐⭐⭐ (Средняя точность TP/SL)"
    elif winrate >= 40:
        return "⭐⭐ (Низкая точность TP/SL) ⚠️"
    else:
        return "⭐ (Критически низкая точность TP/SL) 🛑"


def _format_actual_pnl_stats(stats: Dict[str, Any]) -> str:
    """Format broker-reported money without ever summing different currencies."""
    totals = stats.get("actual_pnl_by_currency") or {}
    if not totals:
        return "ещё не внесён в карточках сделок"
    return "; ".join(f"{currency} {amount:+.2f}" for currency, amount in sorted(totals.items()))


def get_main_keyboard(is_paused: bool = False) -> Dict:
    """Возвращает постоянную нативную клавиатуру внизу экрана Telegram."""
    toggle_btn = "▶️ Запустить бота" if is_paused else "⏸ Поставить на паузу"
    keyboard = [
        [{"text": "📊 Статус Бота"}, {"text": "📈 Винрейт"}],
        [{"text": toggle_btn}, {"text": "🧹 Сброс сделок"}],
        [{"text": "🔄 Переобучить модель"}, {"text": "📄 Логи сделок"}],
        [{"text": "🤖 Разбор ИИ"}, {"text": "🩺 Проверка систем"}],
    ]
    if MINI_APP_URL.startswith("https://"):
        # Reply-keyboard Mini Apps are intended for sendData input flows and do
        # not provide the signed user context required by our authenticated API.
        keyboard.append([{"text": "📱 Кабинет трейдера"}])
    return {
        "keyboard": keyboard,
        "resize_keyboard": True,
        "is_persistent": True
    }


def get_winrate_period_keyboard() -> Dict:
    """Возвращает inline-кнопки для выбора периода расчета статистики."""
    return {
        "inline_keyboard": [
            [
                {"text": "📅 Сегодня", "callback_data": "wr_today"},
                {"text": "📅 Вчера", "callback_data": "wr_yesterday"},
                {"text": "📆 7 Дней", "callback_data": "wr_7"}
            ],
            [
                {"text": "🗓 1 Месяц", "callback_data": "wr_30"},
                {"text": "📊 3 Месяца", "callback_data": "wr_90"},
                {"text": "🏆 За всё время", "callback_data": "wr_all"}
            ]
        ]
    }


def get_daily_report_keyboard(target_date_key: str = "today") -> Dict:
    """Возвращает кнопки действий под ежедневным отчетом."""
    return {
        "inline_keyboard": [
            [
                {"text": "🤖 AI-Разбор этого дня", "callback_data": f"ai_date_{target_date_key}"},
                {"text": "📄 Логи и веса (CSV/TXT)", "callback_data": f"diag_date_{target_date_key}"}
            ],
            [
                {"text": "📅 Отчет за Сегодня", "callback_data": "wr_today"},
                {"text": "📅 Отчет за Вчера", "callback_data": "wr_yesterday"}
            ],
            [
                {"text": "🔄 Обновить отчет", "callback_data": f"wr_{target_date_key}"},
                {"text": "📆 Другие периоды", "callback_data": "wr_menu"}
            ]
        ]
    }


def _format_daily_report_message(stats: Dict[str, Any], date_label: str = "Сегодня") -> str:
    """Форматирует красивый и прозрачный отчет за день с учетом овернайт-сделок."""
    winrate = stats.get("winrate", 0.0)
    finished_cnt = stats.get("finished", 0)
    rating = format_efficiency_rating(winrate, finished_cnt)
    pnl_val = stats.get("total_pnl", 0.0)
    pnl_sign = f"+{pnl_val:.2f}" if pnl_val >= 0 else f"{pnl_val:.2f}"
    actual_pnl_text = _format_actual_pnl_stats(stats)
    actual_winrate = stats.get("actual_winrate")
    actual_winrate_text = f"{actual_winrate}% по {stats.get('actual_pnl_count', 0)} сделкам" if actual_winrate is not None else "нет данных"

    overnight_open = stats.get("overnight_open", 0)
    overnight_closed = stats.get("overnight_closed", 0)
    overnight_total = stats.get("overnight_total", 0)

    overnight_block = ""
    if overnight_total > 0:
        overnight_block = (
            f"🌙 <b>Перешли на овернайт:</b> {overnight_total} "
            f"(в рынке: {overnight_open}, закрыто на след. день: {overnight_closed})\n"
        )
    elif stats.get("open_count", 0) > 0:
        overnight_block = f"⏳ <b>Сейчас в рынке (Open):</b> {stats['open_count']}\n"

    report = (
        f"📊 <b>ОТЧЕТ ЗА СЕССИЮ: {date_label.upper()}</b>\n"
        "━━━━━━━━━━━━━━━━━━━\n"
        f"🎯 <b>Точность TP/SL:</b> <b>{winrate}%</b>\n"
        f"🏅 <b>Оценка качества:</b> {rating}\n\n"
        f"📊 <b>Всего открыто сигналов:</b> {stats['total_signals']}\n"
        f"✅ <b>Take Profit:</b> {stats['wins']}\n"
        f"🛑 <b>Stop Loss:</b> {stats['losses']}\n"
        f"✖️ <b>Сброшено / в 0:</b> {stats['manual']}\n"
        f"{overnight_block}\n"
        f"📏 <b>Движение цены:</b> <code>{pnl_sign} пунктов</code>\n"
        f"💵 <b>Фактический P/L:</b> <code>{actual_pnl_text}</code>\n"
        f"📈 <b>Прибыльность по факту:</b> {actual_winrate_text}\n"
        "━━━━━━━━━━━━━━━━━━━\n"
    )

    # Список сделок сессии
    deals = stats.get("signals") or []
    if deals:
        report += "\n<b>📋 Сделки этой сессии (по дате открытия):</b>\n"
        for s in deals:
            sym = s.get('symbol', 'XAU/USD')
            dir_emoji = "🟢" if s['direction'] == 'BUY' else "🔴"
            status_text = {
                "TP_HIT": "🏆 Take Profit",
                "SL_HIT": "🛑 Stop Loss",
                "OPEN": "⏳ В рынке (овернайт)",
                "MANUAL_CLOSE": "✖️ Вручную",
                "SKIPPED": "⏭ Пропущена"
            }.get(s['status'], s['status'])

            pnl_v = s.get("pnl")
            pnl_str = f" ({pnl_v:+.2f} п.)" if pnl_v is not None and s['status'] in ("TP_HIT", "SL_HIT") else ""

            # Пометка переноса овернайт
            on_tag = ""
            if s.get("closed_at"):
                try:
                    c_dt = datetime.fromisoformat(s["closed_at"])
                    o_dt = datetime.fromisoformat(s["created_at"])
                    if c_dt.date() > o_dt.date():
                        on_tag = f" [🌙 закрыта {_utc_to_local_hhmm(s['closed_at'])}]"
                except Exception:
                    pass
            elif s.get("status") == "OPEN":
                on_tag = " [🌙 в рынке]"

            time_str = _utc_to_local_hhmm(s.get('created_at', ''))
            report += f"• #{s['id']} {dir_emoji} <b>{sym}</b> {s['direction']} @ {s['entry_price']} → {status_text}{pnl_str}{on_tag} [{time_str}]\n"
    elif stats['total_signals'] == 0:
        report += "\n<i>В эту сессию новых сделок не открывалось.</i>\n"

    return report


class TelegramNotifier:
    def __init__(self, token: str = TELEGRAM_BOT_TOKEN, chat_id: str = TELEGRAM_CHAT_ID):
        self.token = token
        self.bot_token = token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{self.token}"
        self.last_update_id = 0
        self.is_polling = False
        self.latest_prices: Dict[str, float] = {}
        self.latest_price_times: Dict[str, float] = {}
        self.pending_level_updates: Dict[Any, Dict[str, Any]] = {}
        self.pending_risk_setup: Dict[Any, Dict[str, Any]] = {}
        self._widget_chat_type_checked = False
        self._widget_chat_type: Optional[str] = None
        self._widget_retry_after = 0.0

    @staticmethod
    def _trade_markup(signal_id: int) -> Dict:
        keyboard = [
            [
                {"text": "🏆 Закрыл в плюс (+TP)", "callback_data": f"win_{signal_id}"},
                {"text": "🛑 Закрыл в минус (-SL)", "callback_data": f"loss_{signal_id}"}
            ],
            [{"text": "✏️ Изменить Entry/TP/SL", "callback_data": f"levels_{signal_id}"}],
            [{"text": "✖️ Сбросить / Закрыть в 0", "callback_data": f"manual_{signal_id}"}]
        ]
        app_url = _mini_app_trade_url(signal_id)
        if app_url:
            keyboard.insert(1, [{"text": "📱 Управлять сделкой", "web_app": {"url": app_url}}])
        return {"inline_keyboard": keyboard}

    @staticmethod
    def _trade_widget_html() -> str:
        """Небольшая карточка с локальной цифровой клавиатурой (без сетевых запросов)."""
        return '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;padding:14px;background:var(--tg-theme-bg-color,#fff);color:var(--tg-theme-text-color,#17212b);font:14px -apple-system,BlinkMacSystemFont,Arial,sans-serif}.card{border:1px solid var(--tg-theme-hint-color,#d8dee5);border-radius:16px;padding:14px;background:var(--tg-theme-secondary-bg-color,#f4f6f8)}.top{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}.title{font-weight:700;font-size:16px}.badge{padding:5px 9px;border-radius:20px;font-weight:700;background:#e5e7eb;color:#4b5563}.badge.market{background:#dbeafe;color:#1d4ed8}.badge.tp{background:#dcfce7;color:#15803d}.badge.sl{background:#fee2e2;color:#b91c1c}.badge.flat{background:#222;color:#fff}.badge.skip{background:#e5e7eb;color:#6b7280}.meta{color:var(--tg-theme-hint-color,#707579);font-size:12px}.levels{display:grid;grid-template-columns:1fr 1fr 1fr;gap:7px;margin:14px 0}.level{padding:9px 5px;border-radius:11px;background:var(--tg-theme-bg-color,#fff);text-align:center;border:1px solid #00000010;color:var(--tg-theme-text-color,#17212b);font:inherit;cursor:pointer}.level:active{opacity:.7}.label{font-size:11px;color:var(--tg-theme-hint-color,#707579);margin-bottom:5px}.value{font-weight:700;font-size:13px;word-break:break-all}.actions{display:grid;grid-template-columns:1fr 1fr;gap:8px}.btn{border:0;border-radius:11px;padding:11px 7px;background:var(--tg-theme-button-color,#3390ec);color:var(--tg-theme-button-text-color,#fff);font-weight:700;font-size:13px}.secondary{background:var(--tg-theme-bg-color,#fff);color:var(--tg-theme-text-color,#17212b);border:1px solid #00000018}.danger{background:#fff0ef;color:#c7433d}.wide{grid-column:1/-1}.note{margin-top:11px;text-align:center;color:var(--tg-theme-hint-color,#707579);font-size:11px}.editor{display:none}.readout{padding:10px;text-align:center;font-size:20px;font-weight:700;background:var(--tg-theme-bg-color,#fff);border-radius:10px;margin:10px 0}.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}.pad .btn{padding:9px}.toast{min-height:18px;text-align:center;color:var(--tg-theme-hint-color,#707579);margin-top:7px;font-size:12px}
</style></head><body><div class="card"><div class="top"><div><div class="title" id="title">Сделка</div><div class="meta" id="symbol"></div></div><div class="badge" id="badge">СИГНАЛ</div></div><div class="meta" id="direction"></div><div class="levels" id="levels"></div><div class="actions" id="actions"></div><div class="editor" id="editor"><div class="meta" id="editLabel"></div><div class="readout" id="readout"></div><div class="pad" id="pad"></div><div class="actions" style="margin-top:8px"><button class="btn secondary" id="cancel">Назад</button><button class="btn" id="next">Далее</button></div></div><div class="toast" id="toast"></div><div class="note">Изменения уровней сохраняются в истории сделки</div></div><script>
const W=window.TelegramWidget;let s={};try{s=JSON.parse(W.chatData||'{}')}catch(e){};let edit=null,buf='',busy=false,draft={};
function el(id){return document.getElementById(id)}function req(data){if(busy)return;busy=true;el('toast').textContent='Сохраняю…';W.request(data).then(r=>{let result=r&&r.result;try{let reply=JSON.parse(result);if(reply.state){s=reply.state;render()}result=reply.message||result}catch(e){}el('toast').textContent=result||'Готово';setTimeout(()=>{el('toast').textContent=''},2200)}).catch(e=>{el('toast').textContent='Не удалось: '+(e.code||'повторите');}).finally(()=>busy=false)}
function copyPrice(key){try{W.copyText(String(s[key]));el('toast').textContent=({entry:'Цена входа',tp:'Take Profit',sl:'Stop Loss'}[key]+' скопирован')}catch(e){el('toast').textContent='Не удалось скопировать цену'}}
function render(){el('title').textContent='Сделка #'+s.id;el('symbol').textContent=(s.symbol||'')+(s.quantity?' · размер '+s.quantity:'');el('direction').textContent=(s.direction==='BUY'?'🟢 Покупка':'🔴 Продажа')+' · вход по сигналу '+s.reference;let badge=el('badge'),label='Сигнал',tone='';if(s.status==='OPEN'&&s.entered){label='В рынке';tone='market'}else if(s.status==='TP_HIT'){label='Take Profit';tone='tp'}else if(s.status==='SL_HIT'){label='Stop Loss';tone='sl'}else if(s.status==='MANUAL_CLOSE'){label='Закрыта вручную';tone='flat'}else if(s.status==='SKIPPED'){label='Пропущено';tone='skip'}else if(s.status!=='OPEN'){label=s.status}badge.textContent=label;badge.className='badge '+tone;el('levels').innerHTML=[[ 'entry',s.entered?'ВХОД':'ВХОД (СИГНАЛ)',s.entry],['tp','TAKE PROFIT',s.tp],['sl','STOP LOSS',s.sl]].map(x=>'<button type="button" class="level" data-price="'+x[0]+'"><div class="label">'+x[1]+' · КОПИРОВАТЬ</div><div class="value">'+x[2]+'</div></button>').join('');[...el('levels').children].forEach(b=>b.onclick=()=>copyPrice(b.getAttribute('data-price')));let a=el('actions');a.innerHTML='';el('editor').style.display='none';if(s.status!=='OPEN')return;
if(!s.entered){a.innerHTML='<button class="btn" id="enter">✅ Вошёл</button><button class="btn secondary" id="skip">⏭ Пропустить</button>';el('enter').onclick=()=>req('e|'+s.id);el('skip').onclick=()=>req('k|'+s.id);return}
a.innerHTML='<button class="btn secondary wide" id="change">✏️ Изменить вход / TP / SL</button><button class="btn secondary wide" id="quantity">📦 Размер позиции</button><button class="btn" id="win">🏆 Закрыть по TP</button><button class="btn danger" id="loss">🛑 Закрыть по SL</button><button class="btn secondary wide" id="manual">Закрыть вручную</button>';el('change').onclick=()=>selectField('entry');el('quantity').onclick=()=>selectField('quantity');el('win').onclick=()=>beginExit('TP_HIT',s.tp);el('loss').onclick=()=>beginExit('SL_HIT',s.sl);el('manual').onclick=()=>beginExit('MANUAL_CLOSE',s.entry)}
function beginExit(status,price){draft={closeStatus:status,exit:price};selectField('exit')}
function selectField(f){edit=f;buf=String(draft[f]===undefined?(s[f]||''):draft[f]);el('actions').style.display='none';el('editor').style.display='block';el('editLabel').textContent='Новое значение: '+({entry:'Фактический вход',tp:'Take Profit',sl:'Stop Loss',exit:'Фактическая цена закрытия',quantity:'Размер позиции по данным брокера'}[f]);el('next').textContent=(f==='sl'||f==='exit'||f==='quantity')?'Сохранить':'Далее';drawPad()}
function drawPad(){el('readout').textContent=buf||'0';el('pad').innerHTML=['1','2','3','4','5','6','7','8','9','−','0','.','⌫','Очистить'].map(k=>'<button class="btn secondary">'+k+'</button>').join('');[...el('pad').children].forEach(b=>b.onclick=()=>{let k=b.textContent;if(k==='⌫')buf=buf.slice(0,-1);else if(k==='Очистить')buf='';else if(k==='−'&&!buf)buf='-';else if(k==='.'&&!buf.includes('.'))buf+='.';else if(/[0-9]/.test(k))buf+=k;drawPad()})}
el('cancel').onclick=()=>{draft={};el('editor').style.display='none';el('actions').style.display='grid'};el('next').onclick=()=>{if(!isFinite(Number(buf))||Number(buf)<=0){el('toast').textContent='Введите положительное число';return}draft[edit]=Number(buf);if(edit==='quantity'){let payload=['q',s.id,draft.quantity].join('|');draft={};el('editor').style.display='none';el('actions').style.display='grid';req(payload);return}if(edit==='exit'){let payload=['c',s.id,draft.closeStatus,draft.exit].join('|');draft={};el('editor').style.display='none';el('actions').style.display='grid';req(payload);return}if(edit==='entry'){selectField('tp');return}if(edit==='tp'){selectField('sl');return}let entry=Number(draft.entry===undefined?s.entry:draft.entry),tp=Number(draft.tp===undefined?s.tp:draft.tp),sl=Number(draft.sl),buy=s.direction==='BUY';if(!(buy?sl<entry&&entry<tp:tp<entry&&entry<sl)){el('toast').textContent='Проверьте порядок Entry / TP / SL';return}let payload=['v',s.id,entry,tp,sl].join('|');draft={};el('editor').style.display='none';el('actions').style.display='grid';req(payload)};
W.onEvent('chatDataChanged',()=>{try{s=JSON.parse(W.chatData||'{}');render()}catch(e){}});render();
</script></body></html>'''

    def _send_trade_widget(self, signal_id: int, symbol: str, direction: str, entry: float,
                           tp: float, sl: float, reply_to_message_id: Optional[int] = None,
                           entered: bool = False, actual_entry: Optional[float] = None) -> Optional[int]:
        # Telegram currently rejects widgets for general bots. Keep ordinary cards working
        # and retry occasionally in case server-side eligibility changes.
        if time.time() < self._widget_retry_after:
            return None
        state = {"id": int(signal_id), "symbol": SYMBOL_NAMES.get(symbol, symbol), "direction": direction.upper(), "quantity": None,
                 "reference": float(entry), "entry": float(actual_entry if actual_entry is not None else entry), "tp": float(tp), "sl": float(sl),
                 "entered": bool(entered), "status": "OPEN"}
        payload = {"chat_id": self.chat_id, "html": self._trade_widget_html(), "width": 390,
                   "chat_data": json.dumps(state, separators=(",", ":")), "allow_queries": True,
                   "caption": f"📍 Сделка #{signal_id} · {state['symbol']}"}
        if reply_to_message_id:
            payload["reply_parameters"] = {"message_id": int(reply_to_message_id), "allow_sending_without_reply": True}
        try:
            response = requests.post(f"{self.base_url}/sendWidget", json=payload, timeout=10)
            data = response.json()
            if response.ok and data.get("ok"):
                return data["result"]["message_id"]
            if data.get("description") == "Bad Request: INPUT_MEDIA_WIDGET_NOT_ALLOWED":
                self._widget_retry_after = time.time() + 3600
                chat_type = self._probe_widget_chat_type()
                if chat_type == "private":
                    hint = "чат личный; проверьте доступность функции для бота на стороне Telegram"
                elif chat_type:
                    hint = "рабочий Bot API пока разрешает виджеты только в личных чатах"
                else:
                    hint = "тип целевого чата проверить не удалось"
                logger.warning("sendWidget отклонён: %s; chat_type=%s; html_bytes=%s; chat_id и токен скрыты",
                               hint, chat_type or "unknown", len(payload["html"].encode("utf-8")))
            logger.warning("sendWidget недоступен (%s): %s; использую обычную карточку", response.status_code, data)
        except Exception as exc:
            logger.warning("Ошибка sendWidget, использую обычную карточку: %s", exc)
        return None

    def _probe_widget_chat_type(self) -> Optional[str]:
        """Reads only the destination chat type, once, to diagnose Telegram eligibility errors."""
        if self._widget_chat_type_checked:
            return self._widget_chat_type
        self._widget_chat_type_checked = True
        try:
            response = requests.get(f"{self.base_url}/getChat", params={"chat_id": self.chat_id}, timeout=5)
            result = response.json()
            if response.ok and result.get("ok"):
                self._widget_chat_type = (result.get("result") or {}).get("type")
        except Exception as exc:
            # Never include the request URL: it contains the bot token.
            logger.debug("Не удалось определить тип чата для диагностики виджета (%s)", type(exc).__name__)
        return self._widget_chat_type

    def _handle_widget_query(self, query: Dict[str, Any]):
        """Проверяет владельца карточки, применяет действие и синхронизирует её состояние."""
        qid = query.get("id")
        sender_id = str(query.get("from", {}).get("id", ""))
        if not qid:
            return
        def answer(message: str):
            try:
                requests.post(f"{self.base_url}/answerWidgetQuery",
                              json={"widget_query_id": qid, "data": message[:1024]}, timeout=5)
            except Exception:
                logger.exception("Не удалось ответить на widget_query")
        if sender_id != str(self.chat_id):
            answer("Эта карточка доступна только владельцу бота.")
            return
        # В WidgetQuery chat и message_id находятся на верхнем уровне, не внутри message.
        chat = query.get("chat") or {}
        chat_id = chat.get("id")
        msg_id = query.get("message_id")
        try:
            parts = str(query.get("data", "")).split("|")
            action, sig_id = parts[0], int(parts[1])
            feedback = ""
            sig = get_signal_by_id(sig_id)
            if not sig:
                answer("Сделка не найдена.")
                return
            if action == "e":
                if sig.get("status") != "OPEN":
                    answer("Эта сделка уже закрыта.")
                    return
                set_signal_entered_at(sig_id, source="widget")
                feedback = "Вход отмечен. Можно изменить цены или зафиксировать закрытие."
            elif action == "k":
                if sig.get("status") != "OPEN":
                    answer("Эта сделка уже закрыта.")
                    return
                update_signal_status(sig_id, "SKIPPED", None, 0.0, source="widget_skip", pnl_basis="none")
                feedback = "Сигнал отмечен как пропущенный."
            elif action == "v":
                if len(parts) != 5 or sig.get("status") != "OPEN":
                    answer("Сделка уже закрыта или данные некорректны.")
                    return
                entry, tp, sl = map(float, parts[2:])
                if not all(math.isfinite(x) and x > 0 for x in (entry, tp, sl)):
                    answer("Цены должны быть положительными числами.")
                    return
                buy = str(sig.get("direction", "BUY")).upper() == "BUY"
                if not (sl < entry < tp if buy else tp < entry < sl):
                    answer("Порядок уровней не подходит направлению сделки.")
                    return
                if not update_signal_trade_values(sig_id, entry, tp, sl):
                    answer("Не удалось сохранить: сделка могла закрыться.")
                    return
                feedback = "Сохранено. Изменение добавлено в историю сделки."
            elif action == "q":
                if len(parts) != 3 or sig.get("status") != "OPEN":
                    answer("Сделка уже закрыта или данные некорректны.")
                    return
                quantity = float(parts[2])
                if not math.isfinite(quantity) or quantity <= 0 or not set_signal_position_quantity(sig_id, quantity):
                    answer("Введите положительный размер позиции.")
                    return
                feedback = "Размер позиции сохранён. Единица указана так, как её показывает брокер."
            elif action == "c":
                if len(parts) != 4 or sig.get("status") != "OPEN":
                    answer("Сделка уже закрыта или данные некорректны.")
                    return
                status = parts[2]
                if status not in ("TP_HIT", "SL_HIT", "MANUAL_CLOSE"):
                    answer("Неизвестный способ закрытия.")
                    return
                exit_price = float(parts[3])
                entry = float(sig.get("actual_entry_price") or sig.get("entry_price") or 0)
                if not math.isfinite(exit_price) or exit_price <= 0 or entry <= 0:
                    answer("Проверьте цену выхода.")
                    return
                move = exit_price - entry
                pnl = move if str(sig.get("direction", "BUY")).upper() == "BUY" else -move
                if status == "TP_HIT" and pnl < 0:
                    status = "SL_HIT"
                elif status == "SL_HIT" and pnl > 0:
                    status = "TP_HIT"
                source = "widget_exit_confirmed_" + parts[2]
                if not update_signal_status(sig_id, status, exit_price, pnl,
                                            source=source,
                                            pnl_basis="signed_price_move_estimate"):
                    answer("Результат уже сохранён или сделка закрылась параллельно.")
                    return
                feedback = f"Закрытие сохранено. Изменение цены с учётом направления: {pnl:+g}. Это не денежный PnL брокера."
            elif action in ("w", "l", "m"):
                if sig.get("status") != "OPEN":
                    answer("Результат уже зафиксирован.")
                    return
                entry = float(sig.get("actual_entry_price") or sig.get("entry_price") or 0)
                if action == "w":
                    exit_price = float(sig["take_profit"])
                    pnl = (exit_price - entry) if str(sig.get("direction", "BUY")).upper() == "BUY" else (entry - exit_price)
                    status = "TP_HIT"
                elif action == "l":
                    exit_price = float(sig["stop_loss"])
                    pnl = (exit_price - entry) if str(sig.get("direction", "BUY")).upper() == "BUY" else (entry - exit_price)
                    status = "SL_HIT"
                else:
                    exit_price, pnl, status = entry, 0.0, "MANUAL_CLOSE"
                update_signal_status(sig_id, status, exit_price, pnl, source="widget_legacy_level")
                feedback = "Результат сделки сохранён."
            else:
                answer("Неизвестное действие.")
                return

            fresh = get_signal_by_id(sig_id) or sig
            state = {"id": sig_id, "symbol": SYMBOL_NAMES.get(fresh.get("symbol", ""), fresh.get("symbol", "")),
                     "direction": fresh.get("direction", "BUY"), "reference": fresh.get("entry_price"),
                     "entry": fresh.get("actual_entry_price") or fresh.get("entry_price"),
                     "tp": fresh.get("take_profit"), "sl": fresh.get("stop_loss"),
                     "entered": bool(fresh.get("entered_at")), "quantity": fresh.get("position_quantity"),
                     "status": fresh.get("status", "OPEN")}
            if action == "e":
                state["entered"] = True
            if chat_id is not None and msg_id is not None:
                state_response = requests.post(f"{self.base_url}/editMessageWidgetData", json={
                    "chat_id": chat_id, "message_id": msg_id,
                    "chat_data": json.dumps(state, separators=(",", ":"))
                }, timeout=5)
                if not state_response.ok or not state_response.json().get("ok"):
                    logger.warning("Telegram не обновил состояние виджета для сделки #%s: %s",
                                   sig_id, state_response.text)
            answer(json.dumps({"message": feedback, "state": state}, ensure_ascii=False, separators=(",", ":")))
        except Exception:
            logger.exception("Ошибка обработки widget_query")
            answer("Не удалось обработать действие. Проверьте карточку и попробуйте снова.")

    @staticmethod
    def _parse_trade_levels(text: str):
        # Telegram clients may insert regular, non-breaking, or narrow no-break
        # spaces as thousands separators when copying formatted prices.
        number = r"(-?\d(?:[\d\s\u00a0\u202f]*\d)?(?:[.,]\d+)?)"
        entry_match = re.search(rf"\b(?:ENTRY|ВХОД)\s*[:= ]\s*{number}", text, re.IGNORECASE)
        tp_match = re.search(rf"\bTP\s*[:= ]\s*{number}", text, re.IGNORECASE)
        sl_match = re.search(rf"\bSL\s*[:= ]\s*{number}", text, re.IGNORECASE)
        if not tp_match or not sl_match:
            return None
        try:
            def parse_number(match):
                raw = re.sub(r"[\s\u00a0\u202f]", "", match.group(1))
                return float(raw.replace(",", "."))

            entry = parse_number(entry_match) if entry_match else None
            tp = parse_number(tp_match)
            sl = parse_number(sl_match)
            if ((entry is not None and (not math.isfinite(entry) or entry <= 0))
                    or not math.isfinite(tp) or tp <= 0 or not math.isfinite(sl) or sl <= 0):
                return None
            return entry, tp, sl
        except ValueError:
            return None

    def _apply_level_update_message(self, msg: Dict[str, Any]) -> bool:
        chat_id = msg.get("chat", {}).get("id")
        pending = self.pending_level_updates.get(chat_id)
        if not pending:
            return False

        message_text = msg.get("text", "").strip()
        if message_text.lower() in ("/cancel", "отмена", "отменить"):
            self.pending_level_updates.pop(chat_id, None)
            self.send_raw_message("Ожидающий ввод отменён. Сделка не изменена.")
            return True

        if pending.get("kind") == "close":
            match = re.fullmatch(r"\s*(?:(?:EXIT|ЦЕНА)\s*[:=]\s*)?([0-9]+(?:[.,][0-9]+)?)\s*", message_text, re.IGNORECASE)
            if not match:
                return False
            exit_price = float(match.group(1).replace(",", "."))
            sig_id = pending["signal_id"]
            sig = get_signal_by_id(sig_id)
            if not sig or sig.get("status") != "OPEN":
                self.pending_level_updates.pop(chat_id, None)
                self.send_raw_message(f"Сделка #{sig_id} уже закрыта или не найдена.")
                return True
            if not math.isfinite(exit_price) or exit_price <= 0:
                self.send_raw_message("Введите положительную цену выхода или /cancel.")
                return True
            entry = float(sig.get("actual_entry_price") or sig.get("entry_price") or 0)
            move = exit_price - entry
            pnl = move if str(sig.get("direction", "BUY")).upper() == "BUY" else -move
            intent = pending["status"]
            status = intent
            if intent == "TP_HIT" and pnl < 0:
                status = "SL_HIT"
            elif intent == "SL_HIT" and pnl > 0:
                status = "TP_HIT"
            if not update_signal_status(sig_id, status, exit_price, pnl,
                                        source=f"inline_exit_confirmed_{intent}",
                                        pnl_basis="signed_price_move_estimate"):
                self.pending_level_updates.pop(chat_id, None)
                self.send_raw_message(f"Не удалось закрыть сделку #{sig_id}: результат уже записан.")
                return True
            self.pending_level_updates.pop(chat_id, None)
            label = {"TP_HIT": "Take Profit", "SL_HIT": "Stop Loss", "MANUAL_CLOSE": "Закрыта вручную"}[status]
            self.edit_message_text(chat_id, pending["message_id"],
                                   pending["card_text"] + f"\n\n<b>Статус:</b> {label}\nЦена выхода: <code>{exit_price}</code>\nИзменение цены: <code>{pnl:+g}</code> (не денежный PnL брокера)",
                                   reply_markup=None)
            if sig.get("message_id") and sig["message_id"] != pending["message_id"]:
                try:
                    self.edit_message_text(chat_id, sig["message_id"],
                                           f"🔔 <b>СИГНАЛ #{sig_id} ({sig.get('symbol', '')}) ЗАКРЫТ — {label}</b>\nЦена выхода: <code>{exit_price}</code>",
                                           reply_markup=None)
                except Exception as exc:
                    logger.debug("Не удалось обновить исходное сообщение сделки #%s: %s", sig_id, exc)
            self.send_raw_message(f"Сделка #{sig_id} записана. Цена выхода: <code>{exit_price}</code>; изменение цены: <code>{pnl:+g}</code>.")
            return True

        # Не перехватываем обычные команды/кнопки Telegram, пока ожидаем уровни.
        # Обрабатываем здесь только сообщения, похожие на ввод TP или SL.
        looks_like_level_input = re.search(r"\b(?:ENTRY|TP|SL|ВХОД)\b", message_text, re.IGNORECASE)
        if not looks_like_level_input:
            return False

        parsed = self._parse_trade_levels(message_text)
        if not parsed:
            self.send_raw_message(
                "Не удалось распознать цены. Отправьте <code>ENTRY=4120 TP=4130 SL=4090</code> или только <code>TP=4130 SL=4090</code>.",
                reply_to_message_id=msg.get("message_id")
            )
            return True

        requested_entry, tp, sl = parsed
        sig_id = pending["signal_id"]
        sig = get_signal_by_id(sig_id)
        if not sig or sig.get("status") != "OPEN":
            self.pending_level_updates.pop(chat_id, None)
            self.send_raw_message(f"Сделка #{sig_id} уже закрыта или не найдена. Уровни не изменены.")
            return True

        entry = float(requested_entry if requested_entry is not None else
                      (sig.get("actual_entry_price") or sig["entry_price"]))
        is_buy = str(sig["direction"]).upper() == "BUY"
        valid = (sl < entry < tp) if is_buy else (tp < entry < sl)
        if not valid:
            expected = "SL < вход < TP" if is_buy else "TP < вход < SL"
            self.send_raw_message(
                f"❌ Получено ENTRY=<code>{entry}</code>, TP=<code>{tp}</code>, SL=<code>{sl}</code>. Эти цены не подходят для сделки #{sig_id} ({sig['symbol']}, {sig['direction']}).\n"
                f"Вход: <code>{entry}</code>; требуется <code>{expected}</code>.\n"
                f"Введите цены именно для {sig['symbol']}, например: <code>ENTRY={entry} TP={sig['take_profit']} SL={sig['stop_loss']}</code>.",
                reply_to_message_id=msg.get("message_id")
            )
            return True

        if not update_signal_trade_values(sig_id, entry, tp, sl, source="inline_text"):
            self.pending_level_updates.pop(chat_id, None)
            self.send_raw_message(f"Не удалось обновить уровни сделки #{sig_id}: возможно, она уже закрыта.")
            return True

        self.pending_level_updates.pop(chat_id, None)
        original_text = pending["card_text"]
        updated_text = re.sub(r"(💵 <b>Цена входа:</b> <code>).*?(</code>)", rf"\g<1>{entry}\g<2>", original_text, count=1)
        updated_text = re.sub(r"(🏆 <b>Take Profit:</b> <code>).*?(</code>)", rf"\g<1>{tp}\g<2>", updated_text, count=1)
        updated_text = re.sub(r"(🛑 <b>Stop Loss:</b> <code>).*?(</code>)", rf"\g<1>{sl}\g<2>", updated_text, count=1)
        history = get_signal_level_history(sig_id)
        history_lines = []
        for item in history:
            changed_local = _utc_to_local_hhmm(item.get("changed_at", ""))
            history_lines.append(
                f"• {changed_local}: TP <code>{item['old_take_profit']}</code> → <code>{item['new_take_profit']}</code>; "
                f"SL <code>{item['old_stop_loss']}</code> → <code>{item['new_stop_loss']}</code>"
            )
        history_block = "\n🕘 <b>История изменений TP/SL:</b>\n" + "\n".join(history_lines) if history_lines else ""
        initial_block = (
            f"\n📌 <b>Исходные уровни:</b> TP <code>{pending['initial_tp']}</code> | SL <code>{pending['initial_sl']}</code>"
            if history else ""
        )
        footer_marker = "\n━━━━━━━━━━━━━━━━━━━\n"
        insertion = updated_text.rfind(footer_marker)
        if insertion >= 0:
            updated_text = updated_text[:insertion] + initial_block + history_block + updated_text[insertion:]
        self.edit_message_text(
            pending["chat_id"], pending["message_id"], updated_text,
            reply_markup=self._trade_markup(sig_id)
        )
        self.send_raw_message(
            f"✅ Уровни сделки #{sig_id} обновлены. При закрытии PnL будет рассчитан по последнему TP/SL.",
            reply_to_message_id=msg.get("message_id")
        )
        return True

    def update_price(self, symbol: str, price: float, quote_at=None):
        """Cache last candle price and its market-data timestamp."""
        self.latest_prices[symbol] = price
        try:
            from datetime import timezone
            quote_dt = quote_at.to_pydatetime() if hasattr(quote_at, "to_pydatetime") else quote_at
            if quote_dt is None or not hasattr(quote_dt, "timestamp"):
                self.latest_price_times[symbol] = time.time()
            else:
                if quote_dt.tzinfo is None:
                    quote_dt = quote_dt.replace(tzinfo=timezone.utc)
                self.latest_price_times[symbol] = float(quote_dt.timestamp())
        except Exception:
            self.latest_price_times[symbol] = time.time()

    def send_raw_message(
        self,
        text: str,
        reply_markup: Optional[Dict] = None,
        parse_mode: str = "HTML",
        reply_to_message_id: Optional[int] = None
    ) -> Optional[int]:
        """Отправляет текстовое сообщение в Telegram через метод sendMessage."""
        if not self.token or not self.chat_id:
            logger.warning("Telegram токен или Chat ID не заданы. Сообщение не отправлено.")
            return None

        url = f"{self.base_url}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True
        }
        if reply_to_message_id:
            payload["reply_parameters"] = {
                "message_id": int(reply_to_message_id),
                "allow_sending_without_reply": True
            }

        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        else:
            # По умолчанию всегда поддерживаем главную нативную клавиатуру
            payload["reply_markup"] = get_main_keyboard(is_bot_paused())

        try:
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get("ok"):
                    msg_id = data["result"]["message_id"]
                    logger.info(f"Сообщение #{msg_id} успешно доставлено в Telegram.")
                    return msg_id

            # Резервная попытка без reply_parameters при ошибке привязки
            if reply_to_message_id and "reply_parameters" in payload:
                logger.warning(f"Ошибка при отправке с reply_parameters ({response.text}), пробуем без привязки...")
                payload.pop("reply_parameters", None)
                response = requests.post(url, json=payload, timeout=10)
                if response.status_code == 200 and response.json().get("ok"):
                    return response.json()["result"]["message_id"]

            logger.error(f"Ошибка отправки в Telegram: HTTP {response.status_code}, Ответ: {response.text}")
            return None
        except requests.RequestException as e:
            logger.error(f"Сетевой сбой при отправке сообщения в Telegram: {e}")
            return None

    def edit_message_text(self, chat_id: Any, message_id: int, text: str, reply_markup: Optional[Dict] = None) -> bool:
        """Редактирует текст и кнопки существующего сообщения."""
        url = f"{self.base_url}/editMessageText"
        payload = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        try:
            res = requests.post(url, json=payload, timeout=10)
            return res.status_code == 200 and res.json().get("ok", False)
        except Exception as e:
            logger.error(f"Ошибка редактирования сообщения #{message_id}: {e}")
            return False

    def answer_callback_query(self, callback_query_id: str, text: str, show_alert: bool = False):
        """Отправляет всплывающее уведомление пользователю при нажатии на кнопку."""
        url = f"{self.base_url}/answerCallbackQuery"
        payload = {
            "callback_query_id": callback_query_id,
            "text": text,
            "show_alert": show_alert
        }
        try:
            requests.post(url, json=payload, timeout=5)
        except Exception as e:
            logger.warning(f"Не удалось ответить на callback: {e}")

    def send_document(
        self,
        file_content: Any,
        filename: str,
        caption: str = "",
        parse_mode: str = "HTML"
    ) -> bool:
        """Отправляет документ (текстовый отчет, CSV, логи) пользователю в Telegram."""
        if not self.token or not self.chat_id:
            logger.warning("Telegram Bot Token или Chat ID не заданы. Пропуск отправки файла.")
            return False

        url = f"{self.base_url}/sendDocument"

        if isinstance(file_content, str):
            file_bytes = file_content.encode("utf-8")
        else:
            file_bytes = file_content

        mime_type = "text/csv; charset=utf-8" if filename.endswith(".csv") else "text/plain; charset=utf-8"
        files = {
            "document": (filename, file_bytes, mime_type)
        }
        data = {
            "chat_id": self.chat_id,
            "caption": caption[:1024],
            "parse_mode": parse_mode
        }

        try:
            response = requests.post(url, data=data, files=files, timeout=30)
            if response.status_code == 200 and response.json().get("ok"):
                logger.info(f"Файл '{filename}' успешно доставлен в Telegram.")
                return True
            else:
                logger.error(f"Ошибка отправки документа '{filename}' в Telegram: HTTP {response.status_code}, Ответ: {response.text}")
                return False
        except Exception as e:
            logger.error(f"Сетевой сбой при отправке документа '{filename}' в Telegram: {e}")
            return False

    def send_startup_notification(self, interval: str, min_prob: float, symbols: Optional[list] = None):
        """Отправляет тестовое приветственное сообщение при старте бота с нативной клавиатурой."""
        self._configure_mini_app_menu_button()
        sym_list = symbols or [SYMBOL]
        display_syms = "\n".join([f"• <b>{SYMBOL_NAMES.get(s, s)}</b>" for s in sym_list])
        paused = is_bot_paused()

        message = (
            "🚀 <b>Торговый помощник для Trading 212 запущен!</b>\n\n"
            f"✅ <b>Статус:</b> {'⏸ НА ПАУЗЕ' if paused else '🟢 АКТИВЕН И СКАНИРУЕТ РЫНОК'}\n"
            f"⏱ <b>Таймфрейм:</b> {interval}\n"
            "🛡 <b>Защита риска:</b> Короткий Stop Loss (0.8 ATR), умеренный Take Profit (1.6 ATR)\n"
            "🛡 <b>Новостной щит:</b> Активен (календарь BLS, Groq-анализ новостей FX)\n\n"
            "📊 <b>Отслеживаемые инструменты:</b>\n"
            f"{display_syms}\n\n"
            "📱 <b>Управление ботом доступно кнопками внизу экрана:</b>\n"
            "• <b>📱 Кабинет трейдера</b> — сделки, уровни, история, статистика, модели и отчёты в Mini App\n"
            "• <b>📊 Статус Бота</b> — текущие цены, последние 5 анализов и открытые сделки\n"
            "• <b>📈 Винрейт</b> — статистика винрейта за день, неделю, месяц, год\n"
            "• <b>⏸ Поставить на паузу</b> — выключайте бота на ночь для экономии ресурсов\n"
            "• <b>🧹 Сброс сделок</b> — мгновенная очистка зависших позиций\n"
            "• <b>🤖 Разбор ИИ</b> — разбор сессии и рецензия AI-Ментора\n"
            "• <b>🩺 Проверка систем</b> — экспресс-тест всех API, весов ML и базы данных"
        )
        return self.send_raw_message(message, reply_markup=get_main_keyboard(paused))

    def _configure_mini_app_menu_button(self):
        """Use Telegram's menu-button launch, which provides signed initData."""
        if not self.token or not self.chat_id or not MINI_APP_URL.startswith("https://"):
            return False
        try:
            response = requests.post(
                f"{self.base_url}/setChatMenuButton",
                json={
                    "chat_id": self.chat_id,
                    "menu_button": {
                        "type": "web_app",
                        "text": "Кабинет трейдера",
                        "web_app": {"url": f"{MINI_APP_URL}/miniapp"},
                    },
                },
                timeout=10,
            )
            result = response.json()
            if response.ok and result.get("ok"):
                logger.info("Кнопка Mini App настроена в меню личного чата Telegram")
                return True
            logger.warning("Не удалось настроить кнопку Mini App в меню Telegram: %s", result.get("description", response.status_code))
        except Exception as exc:
            logger.warning("Не удалось настроить кнопку Mini App в меню Telegram: %s", exc)
        return False

    def send_trade_signal(
        self,
        signal_id: int,
        symbol: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        probability: float,
        atr: float,
        risk_reward: str,
        session_name: str,
        recommended_lot: float = 0.01,
        news_sentiment: str = "",
        headline: str = "",
        news_reason: str = "",
        adx: Optional[float] = None,
        asset_category: str = "",
        scaling_info: str = ""
    ) -> Optional[int]:
        """
        Форматирует и отправляет готовый торговый сигнал с кнопками управления:
        [✅ Вошел в сделку] [⏭ Пропустил]
        """
        display_name = SYMBOL_NAMES.get(symbol, symbol)

        if direction.upper() == "BUY":
            dir_emoji = "🟢"
            dir_name = "ПОКУПКА (BUY)"
            color_badge = "📈 <b>ВХОД В ЛОНГ</b>"
        else:
            dir_emoji = "🔴"
            dir_name = "ПРОДАЖА (SELL)"
            color_badge = "📉 <b>ВХОД В ШОРТ</b>"

        news_block = ""
        if news_sentiment:
            news_block = f"📰 <b>Новостной фон:</b> {news_sentiment}\n"
        if headline and headline != "Рыночный фон стабилен":
            clean_head = headline[:90] + ("..." if len(headline) > 90 else "")
            news_block += f"🗞 <b>Свежая новость:</b> <i>«{clean_head}»</i>\n"
        if news_reason:
            news_block += f"🧠 <i>Groq по предоставленным заголовкам (не независимая проверка): {html.escape(news_reason[:220])}</i>\n"

        adx_block = f"📊 <b>Сила тренда (ADX 14):</b> <code>{adx:.1f}</code>\n" if adx is not None else ""
        category_badge = f" ({asset_category})" if asset_category else ""
        forex_lot = asset_category == "Forex Major"
        lot_caption = ("Ориентировочный FX-объём при $10 риска (стандартный лот):" if forex_lot
                       else "Рекомендуемый объем лота (для риска $10):")
        lot_note = ("Оценка предполагает стандартный FX-контракт; сверьте размер CFD и стоимость пункта у брокера."
                    if forex_lot else "На Trading 212 контролируйте размер позиции!")
        scaling_block = f"🧬 <b>Тактика:</b> {scaling_info}\n" if (scaling_info and ("Добор" in scaling_info or "Pyramiding" in scaling_info)) else ""

        message = (
            f"🔔 <b>НОВЫЙ ТОРГОВЫЙ СИГНАЛ: #{signal_id}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"🏷 <b>Инструмент:</b> <b>{display_name}</b>{category_badge}\n"
            f"{color_badge} {dir_emoji}\n\n"
            f"{scaling_block}"
            f"🎯 <b>Направление:</b> {dir_name}\n"
            f"💵 <b>Цена входа:</b> <code>{entry_price}</code>\n"
            f"🛑 <b>Stop Loss:</b> <code>{stop_loss}</code> (защита от шума)\n"
            f"🏆 <b>Take Profit:</b> <code>{take_profit}</code>\n"
            f"⚖️ <b>Соотношение R:R:</b> <code>{risk_reward}</code>\n\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"🤖 <b>Оценка направления BUY/SELL:</b> <b>{probability:.1%}</b>\n"
            f"<i>Это оценка выбора направления, не вероятность прибыльной сделки.</i>\n"
            f"{adx_block}"
            f"{news_block}"
            f"🌊 <b>Волатильность (ATR 14):</b> <code>${atr}</code>\n"
            f"🌍 <b>Сессия:</b> {session_name}\n\n"
            f"💼 <b>{lot_caption}</b> <b>{recommended_lot}</b>\n"
            f"💡 <i>{lot_note}</i>\n\n"
            f"👇 <b>Вы вошли в эту сделку? Нажмите кнопку:</b>"
        )

        reply_markup = {
            "inline_keyboard": [
                [
                    {"text": "✅ Вошел в сделку", "callback_data": f"enter_{signal_id}"},
                    {"text": "⏭ Пропустил", "callback_data": f"skip_{signal_id}"}
                ]
            ]
        }

        msg_id = self._send_trade_widget(signal_id, symbol, direction, entry_price, take_profit, stop_loss)
        if not msg_id:
            msg_id = self.send_raw_message(message, reply_markup=reply_markup)
        if msg_id and signal_id:
            try:
                set_signal_message_id(signal_id, msg_id)
            except Exception as e:
                logger.warning(f"Не удалось связать message_id с сигналом #{signal_id}: {e}")
        return msg_id

    def send_kill_switch_alert(self, reason: str, stats: Dict[str, Any]) -> Optional[int]:
        """Отправляет экстренное оповещение о срабатывании аварийного Kill Switch."""
        consecutive = stats.get("consecutive_losses", 0)
        total = stats.get("total_signals", 0)
        wins = stats.get("wins", 0)
        losses = stats.get("losses", 0)
        actual_pnl_by_currency = stats.get("actual_pnl_by_currency") or {}
        actual_usd = actual_pnl_by_currency.get("USD")
        actual_pnl_line = (
            f"• Записанный фактический P/L: <code>{actual_usd:+.2f} USD</code>\n"
            if actual_usd is not None
            else "• Фактический P/L в USD пока не записан.\n"
        )

        msg = (
            "🛑 <b>АВАРИЙНЫЙ ТОРГОВЫЙ KILL SWITCH АКТИВИРОВАН!</b>\n"
            "━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ <b>Причина:</b> {reason}\n\n"
            f"📊 <b>Статистика дня на момент остановки:</b>\n"
            f"• Сигналов выдано: <b>{total}</b>\n"
            f"• Результаты: <b>{wins} TP</b> / <b>{losses} SL</b>\n"
            f"• Серия убытков: <b>{consecutive} подряд</b>\n"
            f"{actual_pnl_line}\n"
            "🛡 <b>Новые сигналы приостановлены до сброса дневного ограничения.</b> Анализ свечей продолжается. Уже открытые позиции ограничитель не закрывает.\n\n"
            "<i>Если вы уверены в рынке и хотите принудительно разблокировать бота, нажмите кнопку ниже:</i>"
        )
        markup = {
            "inline_keyboard": [
                [{"text": "🔓 Сбросить Kill Switch (Разблокировать)", "callback_data": "action_reset_ks"}]
            ]
        }
        return self.send_raw_message(msg, reply_markup=markup)

    def send_trade_outcome(
        self,
        signal_id: int,
        direction: str,
        status: str,
        pnl: float,
        exit_price: float
    ) -> bool:
        """Отправляет уведомление об автоматическом закрытии по рынку."""
        if status == "TP_HIT":
            outcome_emoji = "🎉✅"
            title = "TAKE PROFIT ДОСТИГНУТ!"
            pnl_sign = f"+${abs(pnl):.2f}"
        else:
            outcome_emoji = "⚠️🛑"
            title = "STOP LOSS СРАБОТАЛ"
            pnl_sign = f"-${abs(pnl):.2f}"

        message = (
            f"{outcome_emoji} <b>{title}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"📌 Сигнал #{signal_id} ({direction})\n"
            f"🏁 <b>Цена выхода:</b> <code>{exit_price}</code>\n"
            f"💰 <b>Результат движения:</b> <code>{pnl_sign}</code>\n"
            f"━━━━━━━━━━━━━━━━━━━"
        )
        return bool(self.send_raw_message(message))

    def send_retrain_notification(self, samples_count: int, accuracy: float, activated: bool = True,
                                  activated_symbols: int = 0):
        """Report whether new weights were activated or saved only as candidates."""
        if activated:
            message = (
                "🧠 <b>ОБУЧЕНИЕ МОДЕЛИ ЗАВЕРШЕНО</b>\n\n"
                f"📊 <b>Сформировано моделей:</b> {samples_count}\n"
                f"✅ <b>Активировано после проверки:</b> {activated_symbols}\n"
                f"🎯 <b>CV точность направления:</b> {accuracy:.1%}\n"
                "💾 Новые веса активированы. Это оценка направления BUY/SELL, не винрейт сделок."
            )
        else:
            message = (
                "🧪 <b>СОХРАНЕНЫ КАНДИДАТЫ МОДЕЛЕЙ</b>\n\n"
                f"📦 <b>Сформировано кандидатов:</b> {samples_count}\n"
                "🔒 Действующие веса не изменены. Кандидаты доступны во вкладке «Модели» для сравнения.\n"
                "ℹ️ CV оценивает направление BUY/SELL, а не прибыльность сделок."
            )
        return bool(self.send_raw_message(message))

    def _poll_updates(self):
        """Фоновый цикл обработки входящих нажатий кнопок и команд в Telegram."""
        logger.info("Фоновый слушатель кнопок Telegram запущен.")
        while self.is_polling:
            try:
                url = f"{self.base_url}/getUpdates"
                params = {
                    "offset": self.last_update_id + 1,
                    "timeout": 20,
                    "allowed_updates": json.dumps(["message", "callback_query", "widget_query"])
                }
                res = requests.get(url, params=params, timeout=25)
                if res.status_code != 200:
                    time.sleep(3)
                    continue

                data = res.json()
                if not data.get("ok"):
                    time.sleep(3)
                    continue

                for update in data.get("result", []):
                    self.last_update_id = update["update_id"]

                    # Обработка нажатий на inline-кнопки
                    if "callback_query" in update:
                        self._handle_callback(update["callback_query"])

                    elif "widget_query" in update:
                        self._handle_widget_query(update["widget_query"])

                    # Обработка текстовых команд и нативных кнопок меню
                    elif "message" in update and "text" in update["message"]:
                        self._handle_command(update["message"])

            except Exception as e:
                logger.error(f"Ошибка в цикле Telegram polling: {e}")
                time.sleep(3)

    def _handle_callback(self, cb: Dict):
        cb_id = cb["id"]
        cb_data = cb.get("data", "")
        msg = cb.get("message", {})
        chat_id = msg.get("chat", {}).get("id")
        msg_id = msg.get("message_id")
        orig_text = msg.get("text", "")

        # 0. Подтверждение паузы с активными сделками овернайт
        if cb_data == "confirm_pause_active":
            self.answer_callback_query(cb_id, "Бот переведен на паузу с открытыми позициями", show_alert=False)
            self._execute_pause(has_active_deals=True)
            return

        # 0.1 Отмена паузы
        if cb_data == "cancel_pause":
            self.answer_callback_query(cb_id, "Пауза отменена", show_alert=False)
            self.send_raw_message("▶️ <b>Пауза отменена.</b> Бот продолжает активное сканирование рынка в штатном режиме.", reply_markup=get_main_keyboard(is_bot_paused()))
            return

        # 0.2 Меню выбора периода отчетов
        if cb_data == "wr_menu":
            self.answer_callback_query(cb_id, "Выбор периода", show_alert=False)
            self.send_raw_message("👇 <b>Выберите день или период для расчета отчета:</b>", reply_markup=get_winrate_period_keyboard())
            return

        # 0.3 AI-Разбор конкретного дня
        if cb_data.startswith("ai_date_"):
            date_key = cb_data.replace("ai_date_", "")
            self.answer_callback_query(cb_id, f"Формирую AI-разбор ({date_key})...", show_alert=False)
            self.send_raw_message(f"🧠 <i>AI-Аналитик изучает сделки и контекст ({date_key})... Пожалуйста, подождите.</i>")
            try:
                from ai_analyst import generate_ai_session_analysis
                ai_review = generate_ai_session_analysis(target_date=date_key)
                self.send_raw_message(ai_review, reply_markup=get_daily_report_keyboard(date_key))
            except Exception as e_ai:
                logger.error(f"Ошибка AI-разбора за {date_key}: {e_ai}", exc_info=True)
                self.send_raw_message(f"❌ <b>Ошибка AI-разбора:</b> {e_ai}")
            return

        # 0.4 Диагностические файлы конкретного дня
        if cb_data.startswith("diag_date_"):
            date_key = cb_data.replace("diag_date_", "")
            self.answer_callback_query(cb_id, f"Выгрузка файлов ({date_key})...", show_alert=False)
            self.send_raw_message(f"⏳ <i>Формирую диагностические файлы за <b>{date_key}</b>...</i>")
            try:
                from report_generator import generate_diagnostics_report
                report_data = generate_diagnostics_report(target_date=date_key)
                self.send_document(
                    file_content=report_data["txt_content"],
                    filename=report_data["txt_filename"],
                    caption=f"📋 <i>Диагностический отчет ({report_data.get('date_label') or date_key})</i>"
                )
                if report_data.get("csv_content"):
                    self.send_document(
                        file_content=report_data["csv_content"],
                        filename=report_data["csv_filename"],
                        caption=f"📊 <i>Таблица сделок CSV ({report_data.get('date_label') or date_key})</i>"
                    )
            except Exception as e_diag:
                logger.error(f"Ошибка выгрузки файлов за {date_key}: {e_diag}", exc_info=True)
                self.send_raw_message(f"❌ <b>Ошибка выгрузки файлов:</b> {e_diag}")
            return

        # 1. Выбор периода для расчета уровня качества / винрейта / отчета дня
        if cb_data.startswith("wr_"):
            period_str = cb_data.replace("wr_", "")
            if period_str in ("today", "1"):
                stats = get_winrate_stats(target_date="today")
                report = _format_daily_report_message(stats, "Сегодня")
                kb = get_daily_report_keyboard("today")
                self.answer_callback_query(cb_id, f"Отчет за Сегодня: {stats['winrate']}%", show_alert=False)
                self.send_raw_message(report, reply_markup=kb)
                return
            elif period_str in ("yesterday", "вчера"):
                stats = get_winrate_stats(target_date="yesterday")
                report = _format_daily_report_message(stats, "Вчера")
                kb = get_daily_report_keyboard("yesterday")
                self.answer_callback_query(cb_id, f"Отчет за Вчера: {stats['winrate']}%", show_alert=False)
                self.send_raw_message(report, reply_markup=kb)
                return
            elif period_str.startswith("date_"):
                date_val = period_str.replace("date_", "")
                stats = get_winrate_stats(target_date=date_val)
                report = _format_daily_report_message(stats, stats.get("period_name", date_val))
                kb = get_daily_report_keyboard(date_val)
                self.answer_callback_query(cb_id, f"Отчет за {stats.get('period_name', date_val)}", show_alert=False)
                self.send_raw_message(report, reply_markup=kb)
                return
            else:
                days_map = {
                    "7": (7, "7 Дней"),
                    "30": (30, "1 Месяц"),
                    "90": (90, "3 Месяца"),
                    "180": (180, "6 Месяцев"),
                    "365": (365, "1 Год"),
                    "all": (None, "За всё время")
                }
                days_val, period_name = days_map.get(period_str, (None, "За всё время"))
                stats = get_winrate_stats(period_days=days_val)

                winrate = stats["winrate"]
                finished_cnt = stats.get("finished", 0)
                rating = format_efficiency_rating(winrate, finished_cnt)

                pnl_val = stats["total_pnl"]
                pnl_sign = f"+{pnl_val:.2f}" if pnl_val >= 0 else f"{pnl_val:.2f}"
                actual_pnl_text = _format_actual_pnl_stats(stats)
                actual_winrate = stats.get("actual_winrate")
                actual_winrate_text = f"{actual_winrate}% по {stats.get('actual_pnl_count', 0)} сделкам" if actual_winrate is not None else "нет данных"

                report = (
                    f"🏆 <b>СТАТИСТИКА ВИНРЕЙТА</b>\n"
                    f"Период: <b>{period_name}</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━\n"
                    f"🎯 <b>Точность TP/SL:</b> <b>{winrate}%</b>\n"
                    f"🏅 <b>Оценка точности:</b> {rating}\n\n"
                    f"📊 <b>Всего сигналов выдано:</b> {stats['total_signals']}\n"
                    f"✅ <b>Успешных (Take Profit):</b> {stats['wins']}\n"
                    f"🛑 <b>Убыточных (Stop Loss):</b> {stats['losses']}\n"
                    f"⌛ <b>Истекло по времени:</b> {stats['expired']}\n"
                    f"✖️ <b>Сброшено / Закрыто в 0:</b> {stats['manual']}\n"
                    f"⏳ <b>Сейчас в рынке (Open):</b> {stats['open_count']}\n\n"
                    f"📏 <b>Движение цены:</b> <code>{pnl_sign} пунктов</code>\n"
                    f"💵 <b>Фактический P/L:</b> <code>{actual_pnl_text}</code>\n"
                    f"📈 <b>Прибыльность по фактическому P/L:</b> {actual_winrate_text}\n"
                    f"━━━━━━━━━━━━━━━━━━━\n"
                    f"<i>Точность TP/SL и денежный результат считаются отдельно.</i>"
                )
                open_sigs = get_open_signals()
                inline_rows = [
                    [{"text": "📅 За Сегодня", "callback_data": "wr_today"}, {"text": "📅 За Вчера", "callback_data": "wr_yesterday"}],
                    [{"text": "📆 Другие периоды", "callback_data": "wr_menu"}]
                ]
                if open_sigs:
                    report += "\n\n<b>⏳ Активные позиции в рынке:</b>\n"
                    for s in open_sigs:
                        sym = s.get('symbol', 'XAU/USD')
                        dir_txt = s['direction']
                        report += f"• #{s['id']} <b>{sym}</b> {dir_txt} по <code>{s['entry_price']}</code> (TP: {s['take_profit']}, SL: {s['stop_loss']})\n"
                        inline_rows.insert(0, [
                            {"text": f"🎯 #{s['id']} {_utc_to_local_hhmm(s.get('entered_at') or s.get('created_at',''))} {sym} {dir_txt} → Карточка", "callback_data": f"goto_{s['id']}"}
                        ])

                self.answer_callback_query(cb_id, f"Винрейт за {period_name}: {winrate}%", show_alert=False)
                self.send_raw_message(report, reply_markup={"inline_keyboard": inline_rows})
                return

        # 2. Сброс зависших сделок из кнопки статуса
        if cb_data == "action_reset_trades":
            count = close_all_open_signals("MANUAL_RESET")
            self.answer_callback_query(cb_id, f"Сброшено сделок: {count}", show_alert=True)
            self.send_raw_message(f"🧹 <b>Сброс выполнен!</b> Закрыто зависших позиций: <b>{count}</b>. Бот свободен.")
            return

        # 2.1 Сброс аварийного Kill Switch
        if cb_data == "action_reset_ks":
            self.answer_callback_query(cb_id, "Защиту нельзя отключить вручную. Она снимется автоматически после восстановления P/L.", show_alert=True)
            return

        # 3. Быстрый переход прямо к карточке сделки
        if cb_data.startswith("goto_"):
            sig_id = int(cb_data.split("_")[1]) if len(cb_data.split("_")) > 1 and cb_data.split("_")[1].isdigit() else 0
            sig = get_signal_by_id(sig_id)
            if not sig:
                self.answer_callback_query(cb_id, "Сделка не найдена в базе.", show_alert=True)
                return

            self.answer_callback_query(cb_id, f"Открываем карточку #{sig_id}...", show_alert=False)

            sym = sig.get("symbol", "XAU/USD")
            display_name = SYMBOL_NAMES.get(sym, sym)
            direction = sig.get("direction", "BUY")
            dir_emoji = "🟢" if direction.upper() == "BUY" else "🔴"
            dir_name = "ПОКУПКА (BUY)" if direction.upper() == "BUY" else "ПРОДАЖА (SELL)"
            prob = sig.get("probability", 0.6)
            created_dt = sig.get("created_at", "")[:19].replace("T", " ")

            status = sig.get("status", "OPEN")
            is_open = status == "OPEN"
            level_history = get_signal_level_history(sig_id)

            if is_open:
                header = f"📍 <b>КАРТОЧКА ОТКРЫТОЙ СДЕЛКИ: #{sig_id}</b>"
                footer = (
                    "<i>👆 Нажмите на цитату-ответ вверху этого сообщения, чтобы Telegram перенес вас прямо к первому сигналу!</i>\n\n"
                "👇 <b>Либо укажите фактические Entry/TP/SL или результат:</b>"
                )
                markup = self._trade_markup(sig_id)
            else:
                status_ru = {
                    "TP_HIT": "✅ Закрыта в плюс (TP)",
                    "SL_HIT": "🛑 Закрыта в минус (SL)",
                    "EXPIRED": "⌛ Истекло время",
                    "MANUAL_CLOSE": "✖️ Закрыта вручную",
                    "MANUAL_RESET": "🧹 Сброшена",
                    "SKIPPED": "⏭ Пропущена"
                }.get(status, status)
                header = f"📋 <b>КАРТОЧКА СДЕЛКИ: #{sig_id} ({status_ru})</b>"
                footer = f"<i>Сделка уже закрыта. Результат: <code>{sig.get('pnl', 0.0)}</code> пунктов.</i>\n<i>👆 Нажмите на цитату вверху, чтобы перейти к оригинальному сигналу в истории.</i>"
                markup = None

            levels_history_text = ""
            if level_history:
                history_rows = [
                    f"• {_utc_to_local_hhmm(item.get('changed_at', ''))}: вход <code>{item.get('old_actual_entry_price') or '—'}</code> → <code>{item.get('new_actual_entry_price') or '—'}</code>; "
                    f"TP <code>{item['old_take_profit']}</code> → <code>{item['new_take_profit']}</code>; "
                    f"SL <code>{item['old_stop_loss']}</code> → <code>{item['new_stop_loss']}</code>"
                    for item in level_history
                ]
                levels_history_text = (
                    f"\n📌 <b>Исходные уровни:</b> TP <code>{sig.get('initial_take_profit', sig.get('take_profit'))}</code> | "
                    f"SL <code>{sig.get('initial_stop_loss', sig.get('stop_loss'))}</code>\n"
                    "🕘 <b>История изменений TP/SL:</b>\n" + "\n".join(history_rows) + "\n"
                )

            card_text = (
                f"{header}\n"
                f"━━━━━━━━━━━━━━━━━━━\n"
                f"🏷 <b>Инструмент:</b> <b>{display_name}</b>\n"
                f"🎯 <b>Направление:</b> {dir_name} {dir_emoji}\n\n"
                    f"💵 <b>Цена входа:</b> <code>{sig.get('actual_entry_price') or sig.get('entry_price')}</code>\n"
                    f"📝 <b>Вход по сигналу:</b> <code>{sig.get('entry_price')}</code>\n"
                f"🏆 <b>Take Profit:</b> <code>{sig.get('take_profit')}</code>\n"
                f"🛑 <b>Stop Loss:</b> <code>{sig.get('stop_loss')}</code>\n"
                f"{levels_history_text}"
                f"🌊 <b>Волатильность (ATR):</b> <code>${sig.get('atr')}</code>\n"
                f"🤖 <b>Оценка направления BUY/SELL:</b> <b>{prob:.1%}</b>\n"
                f"<i>Это оценка выбора направления, не вероятность прибыльной сделки.</i>\n"
                f"⏱ <b>Время открытия:</b> <code>{created_dt} UTC</code>\n"
                f"━━━━━━━━━━━━━━━━━━━\n"
                f"{footer}"
            )

            orig_msg_id = sig.get("message_id")
            if is_open:
                widget_msg_id = self._send_trade_widget(
                    sig_id, sym, direction, sig.get("entry_price"), sig.get("take_profit"),
                    sig.get("stop_loss"), reply_to_message_id=orig_msg_id,
                    entered=bool(sig.get("entered_at")), actual_entry=sig.get("actual_entry_price")
                )
                if widget_msg_id:
                    return
            self.send_raw_message(card_text, reply_markup=markup, reply_to_message_id=orig_msg_id)
            return

        # 4. Интерактивные действия по сигналам
        parts = cb_data.split("_")
        action = parts[0]
        sig_id = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0

        logger.info(f"Нажата кнопка Telegram: action={action}, signal_id={sig_id}")

        if action == "levels":
            sig = get_signal_by_id(sig_id)
            if not sig or sig.get("status") != "OPEN":
                self.answer_callback_query(cb_id, "Изменять уровни можно только у открытой сделки.", show_alert=True)
                return
            self.answer_callback_query(cb_id, "Введите фактические Entry, TP и SL либо только TP и SL.", show_alert=False)
            self.pending_level_updates[chat_id] = {
                "kind": "levels",
                "signal_id": sig_id,
                "chat_id": chat_id,
                "message_id": msg_id,
                "card_text": orig_text,
                "initial_tp": sig.get("initial_take_profit", sig["take_profit"]),
                "initial_sl": sig.get("initial_stop_loss", sig["stop_loss"])
            }
            self.send_raw_message(
                f"✏️ <b>Новые уровни для сделки #{sig_id}</b>\n"
                f"Текущий TP: <code>{sig['take_profit']}</code> | SL: <code>{sig['stop_loss']}</code>\n"
                f"Текущий Entry: <code>{sig.get('actual_entry_price') or sig['entry_price']}</code> ({sig['direction']}); вход по сигналу: <code>{sig['entry_price']}</code>.\n\n"
                f"Отправьте <code>ENTRY=... TP=... SL=...</code> чтобы изменить все цены, либо <code>TP={sig['take_profit']} SL={sig['stop_loss']}</code> чтобы оставить Entry прежним.\n"
                "Для BUY: SL ниже входа, TP выше. Для SELL: TP ниже входа, SL выше.\n"
                "Можно менять уровни снова этой же кнопкой; все изменения сохраняются в истории.",
                reply_to_message_id=msg_id
            )
            return

        if action == "enter":
            self.answer_callback_query(cb_id, "Сделка принята! Укажите результат после ее закрытия.", show_alert=False)
            # Фиксируем точное время входа в сделку
            if sig_id:
                set_signal_entered_at(sig_id, source="inline_button")
            new_text = orig_text + "\n\n<b>Статус:</b> ВЫ В СДЕЛКЕ 🟢\n<i>Когда закроете позицию брокера, нажмите результат:</i>"
            markup = self._trade_markup(sig_id)
            self.edit_message_text(chat_id, msg_id, new_text, reply_markup=markup)

        elif action == "skip":
            self.answer_callback_query(cb_id, "Сигнал пропущен вами.", show_alert=False)
            if sig_id:
                update_signal_status(sig_id, "SKIPPED", None, 0.0, source="inline_skip", pnl_basis="none")
            new_text = orig_text + "\n\n<b>Статус:</b> Сделка пропущена вами ⏭"
            self.edit_message_text(chat_id, msg_id, new_text, reply_markup=None)

        elif action in ("win", "loss", "manual"):
            sig = get_signal_by_id(sig_id)
            if not sig or sig.get("status") != "OPEN":
                self.answer_callback_query(cb_id, "Сделка уже закрыта или не найдена.", show_alert=True)
                return
            intent = {"win": "TP_HIT", "loss": "SL_HIT", "manual": "MANUAL_CLOSE"}[action]
            default_exit = sig.get("take_profit") if action == "win" else sig.get("stop_loss") if action == "loss" else (sig.get("actual_entry_price") or sig.get("entry_price"))
            self.pending_level_updates[chat_id] = {
                "kind": "close", "signal_id": sig_id, "message_id": msg_id,
                "card_text": orig_text, "status": intent
            }
            self.answer_callback_query(cb_id, "Введите фактическую цену выхода.", show_alert=False)
            self.send_raw_message(
                f"💱 Цена выхода для сделки #{sig_id}\n"
                f"Текущий ориентир: <code>{default_exit}</code>\n\n"
                "Введите фактическую цену одним числом (или <code>EXIT=...</code>).\n"
                "Изменение цены будет рассчитано с учётом BUY/SELL; это не PnL в валюте брокера. Для отмены: /cancel.",
                reply_to_message_id=msg_id
            )

    def _execute_pause(self, has_active_deals: bool = False):
        """Переводит бота на паузу и отправляет структурированный отчет сессии."""
        set_bot_paused(True)
        open_sigs = get_open_signals()
        active_cnt = len(open_sigs)

        if has_active_deals and active_cnt > 0:
            msg_text = (
                "⏸ <b>БОТ ПОСТАВЛЕН НА ПАУЗУ С АКТИВНЫМИ СДЕЛКАМИ</b>\n\n"
                "✅ Сканирование рынка приостановлено, новые сигналы ночью открываться не будут.\n"
                f"🌙 <b>{active_cnt} открытые сделки переведены в овернайт</b> и продолжают работу в рынке.\n"
                "📊 Все итоговые результаты этих сделок пойдут в зачет сессии <b>дня их открытия</b>.\n"
                "😴 <i>Вы можете спокойно ложиться спать! Завтра сделки будут ждать вас в боте и Mini App.</i>\n\n"
                "<i>Когда проснетесь, просто нажмите кнопку <b>▶️ Запустить бота</b> внизу экрана.</i>"
            )
        else:
            msg_text = (
                "⏸ <b>БОТ ПОСТАВЛЕН НА ПАУЗУ</b>\n\n"
                "✅ Сканирование рынка приостановлено.\n"
                "✅ Запросы к API остановлены.\n"
                "🌙 Вы можете спокойно ложиться спать, ресурсы не тратятся!\n\n"
                "<i>Когда проснетесь, просто нажмите кнопку <b>▶️ Запустить бота</b> внизу экрана.</i>"
            )
        self.send_raw_message(msg_text, reply_markup=get_main_keyboard(is_paused=True))

        # Автоматически отправляем отчет за день (по местному времени)
        try:
            stats = get_winrate_stats(target_date="today")
            today_report = _format_daily_report_message(stats, "Сегодня")
            self.send_raw_message(today_report, reply_markup=get_daily_report_keyboard("today"))
        except Exception as e:
            logger.warning(f"Не удалось отправить статистику за день при паузе: {e}")

        # Автоматически генерируем глубокий аналитический файл с весами модели и отправляем в чат
        try:
            from report_generator import generate_diagnostics_report
            report_data = generate_diagnostics_report(days=1, target_date="today")
            sig_count = report_data.get("signals_count", 0)

            caption = (
                "📋 <b>ГЛУБОКИЙ ДИАГНОСТИЧЕСКИЙ ОТЧЕТ ПО СДЕЛКАМ (СЕГОДНЯ)</b>\n"
                "━━━━━━━━━━━━━━━━━━━\n"
                f"📊 Сигналов в анализе: <b>{sig_count}</b>\n"
                f"🎯 Винрейт: <b>{report_data.get('winrate')}%</b> | PnL: <b>{report_data.get('pnl_str')}</b>\n\n"
                "🔍 <i>В прикрепленных файлах: полный расклад весов каждого индикатора, влияние новостей и динамика переобучения весов.</i>"
            )
            self.send_document(
                file_content=report_data["txt_content"],
                filename=report_data["txt_filename"],
                caption=caption
            )
            if report_data.get("csv_content"):
                self.send_document(
                    file_content=report_data["csv_content"],
                    filename=report_data["csv_filename"],
                    caption="📊 <i>Табличный файл сделок и признаков (CSV для Excel / Google Sheets)</i>"
                )
            if report_data.get("analysis_csv_content"):
                self.send_document(
                    file_content=report_data["analysis_csv_content"],
                    filename=report_data["analysis_csv_filename"],
                    caption="🧭 <i>Журнал всех решений по свечам: признаки, фильтры, причины и версия ML-модели</i>"
                )

            # Автоматически отправляем рецензию AI-Аналитика
            try:
                from ai_analyst import generate_ai_session_analysis
                ai_review = generate_ai_session_analysis(days=1, target_date="today")
                self.send_raw_message(ai_review, reply_markup=get_main_keyboard(is_paused=True))
            except Exception as e_ai:
                logger.warning(f"Не удалось сформировать AI разбор при паузе: {e_ai}")
        except Exception as e:
            logger.error(f"Не удалось сформировать или отправить диагностический отчет при паузе: {e}", exc_info=True)

    def _handle_command(self, msg: Dict):
        text = msg.get("text", "").strip()
        lower_text = text.lower()
        chat_id = msg.get("chat", {}).get("id")

        pending_risk = self.pending_risk_setup.get(chat_id)
        if pending_risk:
            if lower_text in ("/cancel", "отмена", "отменить"):
                self.pending_risk_setup.pop(chat_id, None)
                self.send_raw_message("Настройка дневного лимита отменена. Бот остаётся на паузе.")
                return
            raw = re.sub(r"[\s\u00a0\u202f]", "", text).replace(",", ".")
            try:
                value = float(raw)
            except ValueError:
                value = float("nan")
            if not math.isfinite(value):
                self.send_raw_message("Не удалось распознать число. Введите число или /cancel.")
                return
            if pending_risk.get("stage") == "balance":
                if value <= 0:
                    self.send_raw_message("Баланс должен быть больше нуля. Введите баланс или /cancel.")
                    return
                pending_risk.update(stage="loss_pct", starting_balance=value)
                self.send_raw_message(
                    f"Баланс начала дня: <b>{value:,.2f}</b>.\n"
                    "Теперь введите максимальную дневную просадку в процентах (от 0,1 до 5). Например: 2."
                )
                return
            if not 0.1 <= value <= 5:
                self.send_raw_message("Для защиты счёта допустимо указать от 0,1% до 5%. Введите процент или /cancel.")
                return
            try:
                from risk_manager import capture_opening_position_pnl
                opening_pnl = capture_opening_position_pnl(
                    get_open_signals(), self.latest_prices, self.latest_price_times
                )
                setup = set_daily_risk_setup(
                    pending_risk["starting_balance"], value, opening_positions_pnl_usd=opening_pnl
                )
            except Exception as exc:
                logger.exception("Не удалось сохранить дневной риск-профиль")
                self.send_raw_message(f"Не удалось сохранить настройки риска: {html.escape(str(exc))}")
                self.pending_risk_setup.pop(chat_id, None)
                return
            self.pending_risk_setup.pop(chat_id, None)
            set_bot_paused(False)
            loss_amount = setup["starting_balance"] * setup["max_loss_pct"] / 100
            self.send_raw_message(
                "▶️ <b>Бот запущен с дневной защитой</b>\n\n"
                f"Баланс на старте: <b>{setup['starting_balance']:.2f} USD</b>\n"
                f"Лимит: <b>{setup['max_loss_pct']:.2f}%</b> (−{loss_amount:.2f} USD)\n"
                "Kill switch учитывает закрытый фактический P/L и расчётный плавающий P/L записанных FX-позиций. "
                "Если плавающий убыток восстановится выше лимита, генерация сигналов возобновится автоматически."
            , reply_markup=get_main_keyboard(is_paused=False))
            return

        if self._apply_level_update_message(msg):
            return

        # The reply-keyboard item is a text launcher; the actual authenticated
        # Mini App is opened from an inline button or Telegram's menu button.
        if "кабинет трейдера" in lower_text or "мини прилож" in lower_text:
            if MINI_APP_URL.startswith("https://"):
                self.send_raw_message(
                    "📱 <b>Кабинет трейдера</b>\nОткройте приложение кнопкой ниже или через кнопку меню рядом с полем ввода.",
                    reply_markup={"inline_keyboard": [[{
                        "text": "Открыть кабинет трейдера",
                        "web_app": {"url": f"{MINI_APP_URL}/miniapp"},
                    }]]},
                )
            else:
                self.send_raw_message("Mini App недоступен: не настроен HTTPS-адрес.")

        # 1. Кнопка "📊 Статус Бота"
        elif "статус" in lower_text:
            paused = is_bot_paused()
            status_badge = "⏸ НА ПАУЗЕ (Остановлен вами)" if paused else "🟢 АКТИВЕН И СКАНИРУЕТ РЫНОК"

            # Текущие котировки активов
            price_lines = []
            for s in SYMBOLS:
                display_name = SYMBOL_NAMES.get(s, s)
                p = self.latest_prices.get(s)
                p_str = f"<code>{p}</code>" if p else "<i>ожидание свечи...</i>"
                price_lines.append(f"• {display_name}: {p_str}")
            prices_block = "\n".join(price_lines)

            # Открытые сделки
            open_sigs = get_open_signals()
            inline_buttons = []
            if not open_sigs:
                deals_block = "<i>Открытых сделок нет. Бот свободен.</i>"
                action_hint = "<i>Чтобы сбросить зависшие сделки, нажмите кнопку ниже:</i>"
            else:
                deals_lines = [f"• #{s['id']} <b>{s.get('symbol', 'XAU/USD')}</b> {s['direction']} по <code>{s['entry_price']}</code> (TP: {s['take_profit']}, SL: {s['stop_loss']})" for s in open_sigs]
                deals_block = "\n".join(deals_lines)
                action_hint = "<i>👇 Нажмите на сделку ниже, чтобы сразу открыть её карточку:</i>"
                for s in open_sigs:
                    sym = s.get('symbol', 'XAU/USD')
                    inline_buttons.append([
                        {"text": f"🎯 #{s['id']} {_utc_to_local_hhmm(s.get('entered_at') or s.get('created_at',''))} {sym} {s['direction']} → Карточка", "callback_data": f"goto_{s['id']}"}
                    ])

            # Статус Kill Switch и лимиты
            ks_active, ks_reason = is_kill_switch_active()
            today_stats = get_today_signal_stats()
            if ks_active:
                ks_block = f"🛑 <b>KILL SWITCH:</b> <b>АКТИВИРОВАН</b>\n<i>Причина: {ks_reason}</i>\n"
                inline_buttons.append([{"text": "🔓 Разблокировать Kill Switch", "callback_data": "action_reset_ks"}])
            else:
                ks_block = f"🛡 <b>Защита риска:</b> В норме (Сигналов сегодня: <b>{today_stats['total_signals']} / {KILL_SWITCH_MAX_DAILY_SIGNALS}</b>, SL подряд — справочно: <b>{today_stats['consecutive_losses']}</b>)\n"

            inline_buttons.append([{"text": "🧹 Сбросить зависшие сделки", "callback_data": "action_reset_trades"}])
            inline_reset = {"inline_keyboard": inline_buttons}

            # Последние 6 анализов свечей (по числу активов)
            recent = get_recent_analyses(6)
            if not recent:
                analyses_block = "<i>История анализов формируется при закрытии свечей...</i>"
            else:
                a_lines = []
                for a in recent:
                    dt = a["created_at"].split("T")[-1][:5] if "T" in a["created_at"] else ""
                    sym = a["symbol"]
                    act = a["action"]
                    prob = round(a["probability"] * 100, 1)
                    outcome = a["outcome"]
                    a_lines.append(f"• <b>{dt} [{sym}]</b>: ML {act} (оценка направления {prob}%) | {outcome}")
                analyses_block = "\n".join(a_lines)

            reply = (
                "📊 <b>ТЕКУЩИЙ СТАТУС БОТА:</b>\n"
                f"Состояние: <b>{status_badge}</b>\n"
                f"{ks_block}\n"
                "💰 <b>Котировки активов (Trading 212):</b>\n"
                f"{prices_block}\n\n"
                "📋 <b>Активные сделки в боте:</b>\n"
                f"{deals_block}\n\n"
                "🔍 <b>Последние 6 анализов рынка:</b>\n"
                f"{analyses_block}\n\n"
                f"{action_hint}"
            )

            self.send_raw_message(reply, reply_markup=inline_reset)

        # 2. Кнопка "📈 Винрейт"
        elif "винрейт" in lower_text or "уровень качества" in lower_text or "качество" in lower_text:
            text_prompt = (
                "📈 <b>СТАТИСТИКА И ТОЧНОСТЬ СИГНАЛОВ (ВИНРЕЙТ)</b>\n\n"
                "Здесь вы можете посмотреть реальную статистику: сколько сигналов вы открыли, "
                "сколько из них закрылись в плюс по Take Profit, сколько по Stop Loss, и точный процент побед (Win Rate).\n\n"
                "👇 <b>Выберите период для расчета:</b>"
            )
            self.send_raw_message(text_prompt, reply_markup=get_winrate_period_keyboard())

        # 3. Кнопка "⏸ Поставить на паузу" / "Стоп"
        elif "пауз" in lower_text or lower_text in ("стоп", "stop") or lower_text.startswith(("/pause", "/stop")):
            open_sigs = get_open_signals()
            force_pause = "force" in lower_text or "принуд" in lower_text

            if open_sigs and not force_pause:
                deals_info = "\n".join([
                    f"• #{s['id']} <b>{s.get('symbol', 'XAU/USD')}</b> {s['direction']} @ <code>{s['entry_price']}</code> "
                    f"({_utc_to_local_hhmm(s.get('entered_at') or s.get('created_at',''))})"
                    for s in open_sigs
                ])
                confirm_msg = (
                    f"⚠️ <b>ВНИМАНИЕ: ЕСТЬ АКТИВНЫЕ СДЕЛКИ ({len(open_sigs)} шт.)</b>\n"
                    "━━━━━━━━━━━━━━━━━━━\n"
                    f"Прямо сейчас в рынке находятся открытые позиции:\n\n"
                    f"{deals_info}\n\n"
                    "Вы можете поставить бота на паузу:\n"
                    "✅ <b>Сканирование рынка и новые сигналы прекратятся</b> (ночью новые сделки открываться не будут, запросы API остановлены).\n"
                    f"🌙 <b>Открытые позиции ({len(open_sigs)} шт.) останутся в рынке</b> (перейдут овернайт). Утром или позже вы сможете их закрыть либо они закроются по TP/SL.\n"
                    "📊 Все результаты этих сделок пойдут в зачет сессии <b>дня их открытия</b>.\n\n"
                    "<b>Подтверждаете перевод бота на паузу?</b>"
                )
                pause_btns = [
                    [{"text": f"⏸ Да, на паузу (перенести {len(open_sigs)} сдел. овернайт)", "callback_data": "confirm_pause_active"}],
                    [{"text": "❌ Отмена (продолжить работу)", "callback_data": "cancel_pause"}],
                    [{"text": "🧹 Сбросить зависшие сделки", "callback_data": "action_reset_trades"}]
                ]
                self.send_raw_message(confirm_msg, reply_markup={"inline_keyboard": pause_btns})
                return

            self._execute_pause(has_active_deals=bool(open_sigs))

        # 4. Кнопка "▶️ Запустить бота" / "Старт"
        elif "запустить" in lower_text or lower_text in ("старт", "start", "/start"):
            today_risk = get_daily_risk_setup()
            if today_risk:
                set_bot_paused(False)
                loss_amount = today_risk["starting_balance"] * today_risk["max_loss_pct"] / 100
                self.send_raw_message(
                    "▶️ <b>Бот возобновил работу с уже установленной защитой</b>\n"
                    f"Баланс начала дня: <b>{today_risk['starting_balance']:.2f} USD</b>; "
                    f"лимит: <b>{today_risk['max_loss_pct']:.2f}% (−{loss_amount:.2f} USD)</b>.\n"
                    "Дневной профиль нельзя изменить до следующих суток. Если Kill Switch активен, новые сигналы останутся заблокированы до автоматического восстановления."
                , reply_markup=get_main_keyboard(is_paused=False))
            else:
                self.pending_risk_setup[chat_id] = {"stage": "balance"}
                self.send_raw_message(
                    "🛡 <b>Перед дневным запуском настроим защиту</b>\n\n"
                    "Введите текущую стоимость счёта (Account Value / Equity) в USD, включая плавающий P/L открытых позиций. Это станет базой дня.\n"
                    "Пример: <code>4400</code> или <code>4 400,50</code>.\n"
                    "Следующим сообщением бот спросит допустимую просадку. До заполнения бот остаётся на паузе.\n"
                    "Для отмены отправьте /cancel."
                )

        # 5. Кнопка "🧹 Сброс сделок" / /reset
        elif "сброс" in lower_text or lower_text in ("/reset", "reset"):
            count = close_all_open_signals("MANUAL_RESET")
            reply = f"🧹 <b>Сброс выполнен!</b>\nЗакрыто зависших позиций: <b>{count}</b>.\nБот полностью свободен и готов отправлять новые сигналы."
            self.send_raw_message(reply, reply_markup=get_main_keyboard(is_bot_paused()))

        # 6. Кнопка "🔄 Переобучить модель" / /retrain
        elif "переобуч" in lower_text or lower_text in ("/retrain", "retrain"):
            request_retrain()
            msg_text = (
                "🔄 <b>ЗАПРОС НА ПЕРЕОБУЧЕНИЕ ПРИНЯТ!</b>\n\n"
                "✅ Бот выкачивает свежие данные по всем 6 активам.\n"
                "✅ Модель пересчитает математические веса индикаторов.\n"
                "📊 Отчет с обновленной точностью придет в течение 30 секунд!"
            )
            self.send_raw_message(msg_text, reply_markup=get_main_keyboard(is_bot_paused()))

        # 7. Сброс Kill Switch вручную / /reset_ks
        elif "kill" in lower_text or "килл" in lower_text or "разблок" in lower_text or lower_text in ("/reset_ks", "reset_ks"):
            reply = "🛡 <b>Kill Switch нельзя отключить вручную.</b> Он снимается автоматически, когда расчётный P/L открытых FX-позиций возвращается выше заданного дневного лимита и все данные актуальны."
            self.send_raw_message(reply, reply_markup=get_main_keyboard(is_bot_paused()))

        # 7.1 Отчет за вчера / /yesterday / вчера
        elif lower_text in ("/yesterday", "вчера", "yesterday") or "отчет за вчера" in lower_text or "итоги вчера" in lower_text or "винрейт вчера" in lower_text:
            try:
                stats = get_winrate_stats(target_date="yesterday")
                rep = _format_daily_report_message(stats, "Вчера")
                self.send_raw_message(rep, reply_markup=get_daily_report_keyboard("yesterday"))
            except Exception as e_y:
                logger.error(f"Ошибка отчета за вчера: {e_y}", exc_info=True)
                self.send_raw_message(f"❌ Ошибка формирования отчета за вчера: {e_y}", reply_markup=get_main_keyboard(is_bot_paused()))

        # 7.2 Отчет за сегодня / /today / сегодня
        elif lower_text in ("/today", "сегодня", "today") or "отчет за сегодня" in lower_text or "итоги сегодня" in lower_text:
            try:
                stats = get_winrate_stats(target_date="today")
                rep = _format_daily_report_message(stats, "Сегодня")
                self.send_raw_message(rep, reply_markup=get_daily_report_keyboard("today"))
            except Exception as e_t:
                logger.error(f"Ошибка отчета за сегодня: {e_t}", exc_info=True)
                self.send_raw_message(f"❌ Ошибка формирования отчета за сегодня: {e_t}", reply_markup=get_main_keyboard(is_bot_paused()))

        # 8. Кнопка "📄 Логи сделок" / /logs / /report
        elif "лог" in lower_text or lower_text.startswith(("/report", "report", "/logs", "logs")):
            parts = text.strip().split()
            target_arg = parts[1] if len(parts) > 1 else None

            # Если пользователь передал конкретную дату через команду, например: /report 2026-11-17 или /report yesterday
            if target_arg and (re.match(r"^\d{4}-\d{2}-\d{2}$", target_arg) or target_arg.lower() in ("yesterday", "today", "вчера", "сегодня")):
                try:
                    stats = get_winrate_stats(target_date=target_arg)
                    rep = _format_daily_report_message(stats, stats.get("period_name", target_arg))
                    self.send_raw_message(rep, reply_markup=get_daily_report_keyboard(target_arg))
                except Exception as ex_rep:
                    self.send_raw_message(f"❌ Не удалось загрузить отчет за {target_arg}: {ex_rep}")
                return

            try:
                target_date = "yesterday" if ("вчера" in lower_text or "yesterday" in lower_text) else ("today" if ("сегодня" in lower_text or "today" in lower_text) else None)
                from report_generator import generate_diagnostics_report
                label_txt = f"({target_date})" if target_date else "(свежая сессия)"
                self.send_raw_message(f"⏳ <i>Формирую подробный файл с весами модели и логами сделок {label_txt}...</i>", reply_markup=get_main_keyboard(is_bot_paused()))
                report_data = generate_diagnostics_report(days=1, target_date=target_date)
                sig_count = report_data.get("signals_count", 0)

                caption = (
                    f"📋 <b>ГЛУБОКИЙ ДИАГНОСТИЧЕСКИЙ ОТЧЕТ ПО СДЕЛКАМ {report_data.get('date_label', '').upper()}</b>\n"
                    "━━━━━━━━━━━━━━━━━━━\n"
                    f"📊 Сигналов в анализе: <b>{sig_count}</b>\n"
                    f"🎯 Винрейт: <b>{report_data.get('winrate')}%</b> | PnL: <b>{report_data.get('pnl_str')}</b>\n\n"
                    f"☀️ До 17:00 (Европа): {report_data.get('day_signals', 0)} сигн. (Винрейт {report_data.get('day_winrate', 0)}%)\n"
                    f"🌙 После 17:00 (США): {report_data.get('evening_signals', 0)} сигн. (Винрейт {report_data.get('evening_winrate', 0)}%)\n\n"
                    "🔍 <i>В прикрепленных файлах: полный расклад весов каждого индикатора, влияние новостей, разбор поведения после 17:00 и динамика переобучения весов.</i>"
                )
                self.send_document(
                    file_content=report_data["txt_content"],
                    filename=report_data["txt_filename"],
                    caption=caption
                )
                if report_data.get("csv_content"):
                    self.send_document(
                        file_content=report_data["csv_content"],
                        filename=report_data["csv_filename"],
                        caption="📊 <i>Табличный файл сделок и признаков (CSV для Excel / Google Sheets)</i>"
                    )
                if report_data.get("analysis_csv_content"):
                    self.send_document(
                        file_content=report_data["analysis_csv_content"],
                        filename=report_data["analysis_csv_filename"],
                        caption="🧭 <i>Журнал всех решений по свечам: признаки, фильтры, причины и версия ML-модели</i>"
                    )

                # Автоматически отправляем рецензию AI-Аналитика
                try:
                    from ai_analyst import generate_ai_session_analysis
                    ai_review = generate_ai_session_analysis(days=1, target_date=target_date)
                    self.send_raw_message(ai_review, reply_markup=get_main_keyboard(is_bot_paused()))
                except Exception as e_ai:
                    logger.warning(f"Не удалось сформировать AI разбор при запросе логов: {e_ai}")
            except Exception as e:
                logger.error(f"Ошибка при формировании диагностического отчета по запросу: {e}", exc_info=True)
                self.send_raw_message(f"❌ <b>Ошибка генерации отчета:</b> {e}", reply_markup=get_main_keyboard(is_bot_paused()))

        # 9. Кнопка "🤖 Разбор ИИ" / /ai
        elif "разбор" in lower_text or "ии" in lower_text or lower_text in ("/ai", "ai", "analyst") or lower_text.startswith("/ai"):
            try:
                target_date = "yesterday" if ("вчера" in lower_text or "yesterday" in lower_text) else ("today" if ("сегодня" in lower_text or "today" in lower_text) else None)
                date_label_str = "за Вчера" if target_date == "yesterday" else ("за Сегодня" if target_date == "today" else "")
                self.send_raw_message(f"🧠 <i>AI-Аналитик изучает паттерны сделок, веса модели и поведение рынка {date_label_str}... Пожалуйста, подождите.</i>", reply_markup=get_main_keyboard(is_bot_paused()))
                from ai_analyst import generate_ai_session_analysis
                ai_review = generate_ai_session_analysis(days=1, target_date=target_date)
                self.send_raw_message(ai_review, reply_markup=get_main_keyboard(is_bot_paused()))
            except Exception as e_ai:
                logger.error(f"Ошибка при вызове AI-Аналитика: {e_ai}", exc_info=True)
                self.send_raw_message(f"❌ <b>Ошибка формирования AI разбора:</b> {e_ai}", reply_markup=get_main_keyboard(is_bot_paused()))

        # 10. Кнопка "🩺 Проверка систем" / /check / /health / /test
        elif "провер" in lower_text or "диагност" in lower_text or "систем" in lower_text or "тест" in lower_text or lower_text in ("/check", "check", "/health", "health", "/test", "test", "/diag"):
            try:
                self.send_raw_message("🩺 <i>Запуск экспресс-теста всех систем, API и весов ML-модели...</i>", reply_markup=get_main_keyboard(is_bot_paused()))
                from system_checker import run_full_system_check
                diag = run_full_system_check()
                self.send_raw_message(diag["report_text"], reply_markup=get_main_keyboard(is_bot_paused()))
            except Exception as e_diag:
                logger.error(f"Ошибка при проверке систем: {e_diag}", exc_info=True)
                self.send_raw_message(f"❌ <b>Ошибка диагностики систем:</b> {e_diag}", reply_markup=get_main_keyboard(is_bot_paused()))

        else:
            # Неизвестная команда — просто возвращаем кнопки меню
            self.send_raw_message(
                "Используйте кнопки меню внизу экрана для управления ботом 👇",
                reply_markup=get_main_keyboard(is_bot_paused())
            )

    def start_polling(self):
        """Запускает фоновый поток опроса Telegram API."""
        if not self.is_polling:
            self.is_polling = True
            thread = threading.Thread(target=self._poll_updates, daemon=True)
            thread.start()
