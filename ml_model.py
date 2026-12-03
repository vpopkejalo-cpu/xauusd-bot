"""
Модуль машинного обучения (Machine Learning) с индивидуальными моделями под каждый актив.
Использует scikit-learn (Pipeline: StandardScaler + LogisticRegression с регуляризацией).

Ключевые преимущества:
1. Изолированные модели: каждый из 6 инструментов обучается исключительно на своей истории.
2. Честная разметка датасета по методу Triple Barrier (First-touch):
   Учитывает очередность касания TP и SL. Если цена сначала коснулась SL, а потом развернулась —
   сделка считается убыточной, исключая ложное обучение (Path-dependent validation).
3. Индивидуальные пороги вероятности (P >= 62%–70% в зависимости от волатильности инструмента).
"""

import os
import re
import logging
import joblib
import io
import hashlib
import hmac
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from pathlib import Path
from datetime import datetime, timezone
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss

from config import MODEL_PATH, MODELS_DIR, MIN_PROBABILITY, MODEL_DOMAIN, TIMEFRAME
from risk_manager import get_asset_profile
from database import (log_training_run, save_model_snapshot, get_latest_model_snapshots,
                      log_operational_event, get_closed_trade_feedback)

logger = logging.getLogger(__name__)

# Расширенный список признаков (features) для обучения моделей
FEATURE_COLUMNS = [
    "rsi",
    "dist_ema_21",
    "dist_ema_50",
    "dist_ema_200",
    "ema_trend",
    "atr_pct",
    "adx",
    "plus_di",
    "minus_di",
    "macd",
    "macd_hist",
    "return_1",
    "return_3",
    "return_5"
]

# Направленные классы: 0 - ПРОДАЖА/ПАДЕНИЕ (SELL), 1 - ПОКУПКА/РОСТ (BUY)
CLASS_SELL = 0
CLASS_BUY = 1


def clean_symbol_for_filename(symbol: str) -> str:
    """Преобразует тикер в безопасное имя файла (например, 'XAU/USD' -> 'XAU_USD')."""
    return re.sub(r"[^A-Za-z0-9_]", "_", symbol.strip())


class TradingMLModel:
    def __init__(self, models_dir: Path = MODELS_DIR, default_min_prob: float = MIN_PROBABILITY):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.default_min_prob = default_min_prob

        # Словари индивидуальных моделей по символам: symbol -> Pipeline
        self.models: Dict[str, Pipeline] = {}
        self.accuracies: Dict[str, float] = {}
        self.samples_counts: Dict[str, int] = {}
        self.model_snapshot_ids: Dict[str, int] = {}
        self.model_snapshot_hashes: Dict[str, str] = {}
        self.model_trained_at: Dict[str, Optional[str]] = {}
        self.model_metadata: Dict[str, Dict[str, Any]] = {}
        self.last_training_activated: Dict[str, bool] = {}

        # Общие атрибуты для обратной совместимости
        self.pipeline: Optional[Pipeline] = None
        self.is_trained = False
        self.samples_count = 0
        self.last_accuracy = 0.0

        # Загружаем все сохраненные модели с диска
        self.load_all_models()

    def get_model_path(self, symbol: str) -> Path:
        """Возвращает путь к файлу модели конкретного актива."""
        safe_sym = clean_symbol_for_filename(symbol)
        return self.models_dir / f"model_{safe_sym}.joblib"

    def load_all_models(self) -> int:
        """Load local caches, then restore authoritative models from the database."""
        if self.models_dir.exists():
            for file_path in self.models_dir.glob("model_*.joblib"):
                try:
                    data = joblib.load(file_path)
                    symbol, pipeline = data.get("symbol", ""), data.get("pipeline")
                    if not symbol or pipeline is None:
                        continue
                    self.models[symbol] = pipeline
                    self.accuracies[symbol] = float(data.get("accuracy", 0.0))
                    self.samples_counts[symbol] = int(data.get("samples_count", 0))
                    self.model_trained_at[symbol] = data.get("trained_at")
                    self.model_metadata[symbol] = dict(data.get("metadata") or {})
                    logger.info("Загружена локальная модель %s: CV %.1f%%, образцов %s", symbol,
                                self.accuracies[symbol] * 100, self.samples_counts[symbol])
                except Exception as exc:
                    logger.warning("Не удалось загрузить модель %s: %s", file_path, exc)

        if not self.models and os.path.exists(MODEL_PATH):
            try:
                data = joblib.load(MODEL_PATH)
                symbol, pipeline = data.get("symbol", "XAU/USD"), data.get("pipeline")
                if pipeline is not None:
                    self.models[symbol] = pipeline
                    self.accuracies[symbol] = float(data.get("accuracy", 0.0))
                    self.samples_counts[symbol] = int(data.get("samples_count", 0))
                    self.model_trained_at[symbol] = data.get("trained_at")
                    self.model_metadata[symbol] = dict(data.get("metadata") or {})
            except Exception as exc:
                logger.warning("Не удалось загрузить legacy ML модель: %s", exc)

        # Render's local filesystem can be ephemeral; the newest DB artifact is authoritative.
        try:
            restored_from_db = []
            for snapshot in get_latest_model_snapshots(include_artifact=True):
                artifact = snapshot.get("artifact")
                if not artifact:
                    continue
                expected = str(snapshot.get("artifact_sha256") or "")
                actual = hashlib.sha256(artifact).hexdigest()
                if not expected or not hmac.compare_digest(expected, actual):
                    logger.error("Хэш снимка модели %s не совпал; восстановление пропущено", snapshot.get("symbol"))
                    continue
                data = joblib.load(io.BytesIO(artifact))
                symbol, pipeline = str(snapshot["symbol"]), data.get("pipeline")
                if pipeline is None:
                    continue
                self.models[symbol] = pipeline
                self.accuracies[symbol] = float(snapshot.get("accuracy") or 0.0)
                self.samples_counts[symbol] = int(snapshot.get("samples_count") or 0)
                self.model_snapshot_ids[symbol] = int(snapshot["id"])
                self.model_snapshot_hashes[symbol] = expected
                self.model_trained_at[symbol] = snapshot.get("trained_at")
                self.model_metadata[symbol] = dict(snapshot.get("metadata") or {})
                restored_from_db.append({"symbol": symbol, "snapshot_id": int(snapshot["id"]),
                                         "sha256": expected, "samples": self.samples_counts[symbol],
                                         "cv_accuracy": self.accuracies[symbol]})
                logger.info("Восстановлена модель %s из БД: snapshot=%s, CV=%.1f%%, samples=%s",
                            symbol, snapshot["id"], self.accuracies[symbol] * 100, self.samples_counts[symbol])
            log_operational_event("models_restored_from_database", "ml_model", {"models": restored_from_db})
        except Exception as exc:
            try:
                log_operational_event("model_restore_failed", "ml_model", {"error_type": type(exc).__name__, "error": str(exc)[:4000]})
            except Exception:
                pass
            logger.warning("Не удалось восстановить снимки ML из БД: %s", exc)

        # One-time import of old local models that predate database snapshots.
        for symbol, pipeline in list(self.models.items()):
            if not self.model_snapshot_ids.get(symbol):
                try:
                    self.save_symbol_model(symbol, pipeline, self.accuracies.get(symbol, 0.0),
                                           self.samples_counts.get(symbol, 0),
                                           {"snapshot_reason": "legacy_model_imported_on_startup"},
                                           self.model_trained_at.get(symbol))
                except Exception as exc:
                    logger.error("Не удалось сохранить старую модель %s в БД: %s", symbol, exc)

        if self.models:
            default_symbol = "XAU/USD" if "XAU/USD" in self.models else next(iter(self.models))
            self.pipeline = self.models[default_symbol]
            self.is_trained = True
            self.last_accuracy = self.accuracies.get(default_symbol, 0.0)
            self.samples_count = self.samples_counts.get(default_symbol, 0)
        return len(self.models)

    @staticmethod
    def _weight_snapshot(pipeline: Pipeline) -> Dict[str, Any]:
        scaler = pipeline.named_steps.get("scaler")
        classifier = pipeline.named_steps.get("classifier")
        if scaler is None or classifier is None or not hasattr(classifier, "coef_"):
            raise ValueError("Ожидаются StandardScaler и classifier с coef_")
        means = np.asarray(scaler.mean_, dtype=float)
        scales = np.asarray(scaler.scale_, dtype=float)
        coefficients = np.asarray(classifier.coef_, dtype=float)
        intercepts = np.asarray(classifier.intercept_, dtype=float)
        return {
            "class_order": [int(value) for value in classifier.classes_],
            "class_names": {"0": "SELL", "1": "BUY"},
            "features": list(FEATURE_COLUMNS),
            "standard_scaler": {
                "mean": means.tolist(), "scale": scales.tolist(),
                "variance": np.asarray(scaler.var_, dtype=float).tolist(),
            },
            "standardized_coefficients": coefficients.tolist(),
            "standardized_intercepts": intercepts.tolist(),
            "raw_feature_coefficients": (coefficients / scales).tolist(),
            "raw_intercepts": (intercepts - np.sum(coefficients * means / scales, axis=1)).tolist(),
            "interpretation": "Для двух классов положительный коэффициент смещает log-odds к BUY, отрицательный — к SELL; стандартизированный коэффициент показывает эффект сдвига признака на одно стандартное отклонение.",
        }

    def get_model_snapshot_reference(self, symbol: str) -> Dict[str, Any]:
        return {"snapshot_id": self.model_snapshot_ids.get(symbol),
                "sha256": self.model_snapshot_hashes.get(symbol),
                "trained_at": self.model_trained_at.get(symbol)}

    def save_symbol_model(self, symbol: str, pipeline: Pipeline, accuracy: float, samples_count: int,
                          training_metadata: Optional[Dict[str, Any]] = None,
                          trained_at: Optional[str] = None, activate: bool = True) -> int:
        """Save a reproducible model; candidates never replace the active weights."""
        metadata = dict(training_metadata or {})
        metadata["snapshot_status"] = "active" if activate else "candidate"
        data = {"symbol": symbol, "pipeline": pipeline, "accuracy": float(accuracy),
                "samples_count": int(samples_count), "features": FEATURE_COLUMNS,
                "trained_at": trained_at, "metadata": metadata}
        buffer = io.BytesIO()
        joblib.dump(data, buffer, compress=3)
        artifact = buffer.getvalue()
        artifact_hash = hashlib.sha256(artifact).hexdigest()
        snapshot_id = save_model_snapshot(
            symbol, trained_at, accuracy, samples_count, FEATURE_COLUMNS,
            self._weight_snapshot(pipeline), metadata, artifact_hash, artifact, is_active=activate,
        )

        if not activate:
            logger.info("Кандидат модели %s сохранён (#%s); активные веса не изменены", symbol, snapshot_id)
            return snapshot_id

        data.update({"snapshot_id": snapshot_id, "artifact_sha256": artifact_hash})
        try:
            joblib.dump(data, self.get_model_path(symbol), compress=3)
        except Exception as exc:
            logger.warning("Снимок %s сохранён в БД, локальный кеш не записан: %s", symbol, exc)
        self.models[symbol] = pipeline
        self.accuracies[symbol] = float(accuracy)
        self.samples_counts[symbol] = int(samples_count)
        self.model_snapshot_ids[symbol] = snapshot_id
        self.model_snapshot_hashes[symbol] = artifact_hash
        self.model_trained_at[symbol] = trained_at
        self.model_metadata[symbol] = metadata
        if symbol == "XAU/USD" or not self.is_trained:
            self.pipeline, self.is_trained = pipeline, True
            self.last_accuracy, self.samples_count = float(accuracy), int(samples_count)
            try:
                joblib.dump(data, MODEL_PATH, compress=3)
            except Exception as exc:
                logger.warning("Снимок %s сохранён в БД, legacy-кеш не записан: %s", symbol, exc)
        logger.info("Снимок модели %s сохранён в БД: id=%s sha256=%s CV=%.1f%% samples=%s",
                    symbol, snapshot_id, artifact_hash, float(accuracy) * 100, samples_count)
        return snapshot_id

    def prepare_dataset(
        self,
        df: pd.DataFrame,
        symbol: str = "XAU/USD",
        horizon: int = 15
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Формирует матрицу признаков X и метки y по методу Triple Barrier (First-touch):
        Для каждой свечи i проверяет реальную траекторию цены на горизонте horizon свечей:
        - Если при сценарии BUY цена коснулась уровня TP раньше, чем уровня SL -> победа BUY.
        - Если при сценарии SELL цена коснулась уровня TP раньше, чем уровня SL -> победа SELL.
        - Если оба сценария выбило по стопу или рынок застрял во флэте -> шум отсекается.
        """
        data = df.copy()

        missing_cols = [c for c in FEATURE_COLUMNS if c not in data.columns]
        if missing_cols:
            raise ValueError(f"В DataFrame отсутствуют колонки: {missing_cols}")

        profile = get_asset_profile(symbol)
        sl_mult = profile["sl_atr_mult"]
        tp_mult = profile["tp_atr_mult"]
        min_sl = profile["min_sl_dist"]
        min_tp = profile["min_tp_dist"]

        n = len(data)
        closes = data["close"].values
        highs = data["high"].values
        lows = data["low"].values
        atrs = data.get("atr", data["close"] * 0.002).values

        labels = []
        valid_indices = []

        for i in range(n - horizon):
            entry = closes[i]
            atr = atrs[i]

            if np.isnan(atr) or atr <= 0 or np.isnan(entry):
                continue

            sl_dist = max(atr * sl_mult, min_sl)
            tp_dist = max(atr * tp_mult, min_tp)

            buy_tp = entry + tp_dist
            buy_sl = entry - sl_dist

            sell_tp = entry - tp_dist
            sell_sl = entry + sl_dist

            buy_outcome = None   # "WIN", "LOSS", None
            sell_outcome = None  # "WIN", "LOSS", None

            # Пошаговая проверка движения цены (Path-dependent Triple Barrier)
            for step in range(1, horizon + 1):
                idx = i + step
                h = highs[idx]
                l = lows[idx]

                # Проверка сценария BUY
                if buy_outcome is None:
                    hit_sl = (l <= buy_sl)
                    hit_tp = (h >= buy_tp)
                    if hit_sl and hit_tp:
                        buy_outcome = "LOSS"  # Консервативно: считаем, что выбило стоп
                    elif hit_sl:
                        buy_outcome = "LOSS"
                    elif hit_tp:
                        buy_outcome = "WIN"

                # Проверка сценария SELL
                if sell_outcome is None:
                    hit_sl = (h >= sell_sl)
                    hit_tp = (l <= sell_tp)
                    if hit_sl and hit_tp:
                        sell_outcome = "LOSS"
                    elif hit_sl:
                        sell_outcome = "LOSS"
                    elif hit_tp:
                        sell_outcome = "WIN"

                if buy_outcome is not None and sell_outcome is not None:
                    break

            # Принятие решения по метке
            if buy_outcome == "WIN" and sell_outcome != "WIN":
                labels.append(CLASS_BUY)
                valid_indices.append(i)
            elif sell_outcome == "WIN" and buy_outcome != "WIN":
                labels.append(CLASS_SELL)
                valid_indices.append(i)
            else:
                # Если ни один уровень не взят чисто, проверяем выраженность смещения
                # без касания стопов
                net_change = closes[i + horizon] - entry
                if buy_outcome != "LOSS" and net_change > 0.4 * tp_dist:
                    labels.append(CLASS_BUY)
                    valid_indices.append(i)
                elif sell_outcome != "LOSS" and net_change < -0.4 * tp_dist:
                    labels.append(CLASS_SELL)
                    valid_indices.append(i)
                # Иначе пропускаем свечу: не учим модель на распиле и двойных стопах

        if not valid_indices:
            return pd.DataFrame(), pd.Series(dtype=int)

        clean_data = data.iloc[valid_indices].copy()
        # Keep the original candle positions so validation can purge training
        # labels whose 15-bar outcome window reaches into the test period.
        clean_data["_source_position"] = valid_indices
        clean_data["target"] = labels

        valid_mask = ~clean_data[FEATURE_COLUMNS].isna().any(axis=1)
        final_data = clean_data[valid_mask]

        X = final_data[FEATURE_COLUMNS]
        X.attrs["source_positions"] = final_data["_source_position"].to_numpy(dtype=int)
        y = final_data["target"]
        return X, y

    def train(self, df: pd.DataFrame, symbol: str = "XAU/USD", activate: bool = True) -> bool:
        """
        Обучает модель для конкретного актива с использованием временной кросс-валидации.
        """
        training_started_at = datetime.now(timezone.utc).isoformat()
        self.last_training_activated[symbol] = False
        try:
            log_operational_event("training_started", "ml_model", {"symbol": symbol, "input_rows": int(len(df)) if df is not None else 0,
                                                                      "started_at": training_started_at})
            X, y = self.prepare_dataset(df, symbol=symbol)
            if len(X) < 35:
                logger.warning(f"[{symbol}] Недостаточно размеченных сделок ({len(X)} образцов). Требуется минимум 35.")
                log_operational_event("training_skipped", "ml_model", {"symbol": symbol, "reason": "insufficient_samples", "samples": int(len(X))})
                return False

            unique_classes = np.unique(y)
            if len(unique_classes) < 2:
                logger.warning(f"[{symbol}] В выборке представлен только один класс ({unique_classes}). Обучение отложено.")
                log_operational_event("training_skipped", "ml_model", {"symbol": symbol, "reason": "single_class", "samples": int(len(X)),
                                                                          "classes": [str(item) for item in unique_classes]})
                return False

            # Создаем Pipeline со стандартизацией и регуляризованной логистической регрессией
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=0.8,              # Регуляризация для защиты от переобучения
                    random_state=42
                ))
            ])

            # Evaluate chronologically. Purge each fold by source candle position:
            # a training label uses the next `horizon` bars and must not inspect
            # any bar from the validation interval.
            n_splits = min(5, max(2, len(X) // 20))
            tscv = TimeSeriesSplit(n_splits=n_splits)
            accuracies = []
            balanced_accuracies = []
            brier_scores = []
            fold_metrics = []
            source_positions = np.asarray(X.attrs.get("source_positions", []), dtype=int)
            if len(source_positions) != len(X):
                raise ValueError("Не удалось восстановить позиции свечей для очистки временных фолдов")

            for fold_number, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
                first_test_position = int(source_positions[test_idx[0]])
                train_idx = np.asarray([
                    idx for idx in train_idx
                    if int(source_positions[idx]) + 15 < first_test_position
                ], dtype=int)
                if not len(train_idx):
                    continue
                X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
                y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

                if len(np.unique(y_tr)) > 1:
                    pipeline.fit(X_tr, y_tr)
                    preds = pipeline.predict(X_te)
                    accuracy = float(accuracy_score(y_te, preds))
                    balanced_accuracy = float(balanced_accuracy_score(y_te, preds))
                    classes = list(pipeline.named_steps["classifier"].classes_)
                    buy_class_index = classes.index(CLASS_BUY)
                    buy_probabilities = pipeline.predict_proba(X_te)[:, buy_class_index]
                    brier = float(brier_score_loss(y_te, buy_probabilities, pos_label=CLASS_BUY))
                    accuracies.append(accuracy)
                    balanced_accuracies.append(balanced_accuracy)
                    brier_scores.append(brier)
                    fold_metrics.append({
                        "fold": fold_number,
                        "train_samples_after_purge": int(len(train_idx)),
                        "test_samples": int(len(test_idx)),
                        "first_test_source_position": first_test_position,
                        "accuracy": accuracy,
                        "balanced_accuracy": balanced_accuracy,
                        "brier_score_buy_probability": brier,
                    })

            mean_acc = float(np.mean(accuracies)) if accuracies else 0.50
            mean_balanced_acc = float(np.mean(balanced_accuracies)) if balanced_accuracies else 0.50
            mean_brier = float(np.mean(brier_scores)) if brier_scores else None
            if len(fold_metrics) < 2:
                log_operational_event("training_skipped", "ml_model", {
                    "symbol": symbol,
                    "reason": "insufficient_purged_validation_folds",
                    "evaluated_folds": len(fold_metrics),
                    "requested_folds": int(n_splits),
                    "samples": int(len(X)),
                    "label_horizon_bars": 15,
                })
                logger.warning(
                    "[%s] Переобучение отменено: после очистки пересекающихся горизонтов осталось %s проверочных фолдов",
                    symbol, len(fold_metrics),
                )
                return False

            # Realized outcomes are added to the fitting set using features saved at signal time.
            # Profitable trades reinforce the taken direction; losing trades teach its opposite.
            feedback_rows = []
            for trade in get_closed_trade_feedback(symbol=symbol):
                diagnostics = trade.get("diagnostic_data") or {}
                feature_values = dict(diagnostics.get("training_features") or {})
                # Older diagnostics already kept indicators and EMA values; reconstruct
                # the two normalized EMA distances so recent historical trades can teach too.
                indicators = diagnostics.get("indicators") or {}
                prices = diagnostics.get("prices") or {}
                close = prices.get("close")
                if close:
                    for period in (21, 50, 200):
                        key = f"dist_ema_{period}"
                        ema_key = f"ema_{period}"
                        if key not in feature_values and indicators.get(ema_key) is not None:
                            feature_values[key] = (float(close) - float(indicators[ema_key])) / float(close) * 100.0
                for key in FEATURE_COLUMNS:
                    if key not in feature_values and key in indicators:
                        feature_values[key] = indicators[key]
                if not all(name in feature_values and feature_values[name] is not None for name in FEATURE_COLUMNS):
                    continue
                try:
                    vector = [float(feature_values[name]) for name in FEATURE_COLUMNS]
                    if not np.isfinite(vector).all():
                        continue
                    reported = trade.get("reported_pnl")
                    if reported is not None:
                        outcome_sign = float(reported)
                    elif trade.get("status") == "TP_HIT":
                        outcome_sign = 1.0
                    elif trade.get("status") == "SL_HIT":
                        outcome_sign = -1.0
                    else:
                        continue  # Manual close without recorded broker P/L is ambiguous.
                    if outcome_sign == 0:
                        continue
                    direction = str(trade.get("direction", "")).upper()
                    won = outcome_sign > 0
                    label = CLASS_BUY if ((direction == "BUY") == won) else CLASS_SELL
                    feedback_rows.append((vector, label, int(trade["id"])))
                except (TypeError, ValueError, KeyError):
                    continue

            X_fit, y_fit = X.copy(), y.copy()
            sample_weights = np.ones(len(X_fit), dtype=float)
            feedback_ids = []
            if feedback_rows:
                feedback_X = pd.DataFrame([row[0] for row in feedback_rows], columns=FEATURE_COLUMNS)
                feedback_y = pd.Series([row[1] for row in feedback_rows], dtype=int)
                X_fit = pd.concat([X_fit.reset_index(drop=True), feedback_X], ignore_index=True)
                y_fit = pd.concat([y_fit.reset_index(drop=True), feedback_y], ignore_index=True)
                # One realized trade has the weight of three candle labels, without overwhelming history.
                sample_weights = np.concatenate([sample_weights, np.full(len(feedback_rows), 3.0)])
                feedback_ids = [row[2] for row in feedback_rows]

            pipeline.fit(X_fit, y_fit, classifier__sample_weight=sample_weights)

            training_metadata = {
                "model_domain": MODEL_DOMAIN,
                "timeframe": TIMEFRAME,
                "market_data_source": getattr(df, "attrs", {}).get("market_data_source", "historical_or_mixed"),
                "algorithm": "StandardScaler + LogisticRegression",
                "feature_columns": list(FEATURE_COLUMNS),
                "training_start": str(X.index.min()) if len(X.index) else None,
                "training_end": str(X.index.max()) if len(X.index) else None,
                "training_rows": int(len(X)),
                "realized_trade_feedback": {
                    "included_count": len(feedback_rows), "signal_ids": feedback_ids,
                    "sample_weight": 3.0,
                    "label_source": "reported P/L sign; otherwise TP_HIT/SL_HIT; manual close without reported P/L excluded",
                    "features_source": "signal-time diagnostic snapshot",
                },
                "final_fit_rows_including_trade_feedback": int(len(X_fit)),
                "class_counts": {str(int(k)): int(v) for k, v in y.value_counts().items()},
                "class_names": {"0": "SELL", "1": "BUY"},
                "cross_validation": {
                    "method": "PurgedTimeSeriesSplit",
                    "label_horizon_bars": 15,
                    "folds": int(n_splits),
                    "evaluated_folds": len(fold_metrics),
                    "fold_accuracies": [float(value) for value in accuracies],
                    "mean_accuracy": float(mean_acc),
                    "fold_metrics": fold_metrics,
                    "mean_balanced_accuracy": mean_balanced_acc,
                    "mean_brier_score_buy_probability": mean_brier,
                    "interpretation": "Это качество направления BUY/SELL по свечной разметке; оно не является вероятностью прибыльной сделки или доходностью стратегии.",
                },
                "hyperparameters": {
                    "C": 0.8, "class_weight": "balanced", "max_iter": 1000,
                    "random_state": 42,
                },
            }

            # Weekly scheduled candidates may replace live weights only after at least
            # three realized trades informed the fit and candle-only CV did not regress.
            current_cv = self.accuracies.get(symbol)
            feedback_activation = (
                not activate and len(feedback_rows) >= 3 and current_cv is not None
                and mean_acc >= float(current_cv)
            )
            should_activate = bool(activate or feedback_activation)
            self.last_training_activated[symbol] = should_activate
            training_metadata["activation_policy"] = {
                "requested_activate": bool(activate),
                "promoted_with_closed_trade_feedback": bool(feedback_activation),
                "minimum_realized_trades": 3,
                "cv_accuracy_previous_active": current_cv,
                "cv_accuracy_candidate": mean_acc,
                "note": "CV remains candle-only; realized trades shape final fitted weights and promotion requires non-regressing CV.",
            }

            # Commit the reproducible model snapshot before reporting training success.
            trained_at = datetime.now(timezone.utc).isoformat()
            snapshot_id = self.save_symbol_model(
                symbol, pipeline, mean_acc, len(X), training_metadata=training_metadata,
                trained_at=trained_at, activate=should_activate,
            )
            try:
                log_training_run(
                    samples_count=len(X), accuracy=mean_acc,
                    notes=f"Индивидуальная модель {symbol}; snapshot_id={snapshot_id}; "
                          f"status={'active' if should_activate else 'candidate'}; "
                          f"purged CV folds={len(fold_metrics)}",
                )
            except Exception as log_error:
                # The exact model artifact was already committed; a secondary summary row
                # must not turn a successful, durable training run into a reported failure.
                logger.exception("Снимок модели %s сохранён (#%s), но сводная строка обучения не записана: %s",
                                 symbol, snapshot_id, log_error)
            log_operational_event("training_succeeded", "ml_model", {
                "symbol": symbol, "snapshot_id": snapshot_id, "samples": int(len(X)),
                "snapshot_status": "active" if should_activate else "candidate",
                "realized_trade_feedback_count": len(feedback_rows),
                "promoted_with_feedback": bool(feedback_activation),
                "cv_accuracy": mean_acc, "cv_balanced_accuracy": mean_balanced_acc,
                "cv_brier_score_buy_probability": mean_brier,
                "fold_accuracies": [float(value) for value in accuracies],
                "fold_metrics": fold_metrics,
                "started_at": training_started_at, "finished_at": trained_at,
            })

            logger.info(f"[{symbol}] Обучение успешно завершено. Образцов: {len(X)}, Точность CV: {mean_acc:.1%}")
            return True

        except Exception as e:
            try:
                log_operational_event("training_failed", "ml_model", {
                    "symbol": symbol, "started_at": training_started_at,
                    "error_type": type(e).__name__, "error": str(e)[:4000],
                })
            except Exception:
                pass
            logger.error(f"[{symbol}] Ошибка при обучении ML модели: {e}", exc_info=True)
            return False

    def predict(
        self,
        symbol_or_candle,
        current_candle_features: Optional[pd.Series] = None
    ) -> Dict[str, Any]:
        """
        Прогнозирует направление для конкретного актива.
        Поддерживает оба вызова:
        - predict(symbol, candle)
        - predict(candle) — обратная совместимость
        """
        if current_candle_features is None:
            # Вызов predict(candle)
            candle = symbol_or_candle
            symbol = "XAU/USD"
        else:
            # Вызов predict(symbol, candle)
            symbol = str(symbol_or_candle)
            candle = current_candle_features

        profile = get_asset_profile(symbol)
        min_prob = profile.get("min_probability", self.default_min_prob)

        pipeline = self.models.get(symbol)
        if pipeline is None:
            return {
                "action": "HOLD",
                "probability": 0.0,
                "reason": f"[{symbol}] Индивидуальная модель еще не обучена"
            }

        try:
            features_df = pd.DataFrame([candle[FEATURE_COLUMNS]])
            if features_df.isna().any().any():
                return {
                    "action": "HOLD",
                    "probability": 0.0,
                    "reason": f"[{symbol}] В векторе признаков есть NaN (период прогрева)"
                }

            scaler = pipeline.named_steps.get("scaler")
            clf = pipeline.named_steps.get("classifier")

            # Защита от аномальных выбросов: клиппируем значения признаков диапазоном [-3.0, +3.0] сигмы
            if scaler is not None and clf is not None and hasattr(clf, "classes_"):
                scaled_matrix = np.clip(scaler.transform(features_df), -3.0, 3.0)
                classes = list(clf.classes_)
                probabilities = clf.predict_proba(scaled_matrix)[0]
            else:
                scaled_matrix = None
                classes = list(pipeline.classes_)
                probabilities = pipeline.predict_proba(features_df)[0]

            prob_map = dict(zip(classes, probabilities))
            buy_prob = float(prob_map.get(CLASS_BUY, 0.5))
            sell_prob = float(prob_map.get(CLASS_SELL, 0.5))

            # Калибровочный фильтр надежности модели
            acc = float(self.accuracies.get(symbol, self.last_accuracy))
            model_reliable = (acc >= 0.52)
            # Если модель показала слабую точность CV (<52%), ужесточаем порог входа до 72%
            effective_min_prob = min_prob if model_reliable else max(min_prob, 0.72)

            logger.debug(f"[{symbol}] ML Прогноз: BUY={buy_prob:.1%}, SELL={sell_prob:.1%}, Порог={effective_min_prob:.1%} (CV: {acc:.1%})")

            # Извлекаем веса модели и вклад каждого признака (Feature Attribution)
            feature_diagnostics: Dict[str, Any] = {}
            try:
                if scaler is not None and clf is not None and hasattr(clf, "coef_"):
                    scaled_vals = scaled_matrix[0] if scaled_matrix is not None else np.clip(scaler.transform(features_df)[0], -3.0, 3.0)
                    coefs = clf.coef_[0]
                    intercept = float(clf.intercept_[0]) if hasattr(clf, "intercept_") else 0.0
                    contributions = coefs * scaled_vals

                    feat_list = []
                    for col_name, w, s_val, cont in zip(FEATURE_COLUMNS, coefs, scaled_vals, contributions):
                        raw_v = float(candle[col_name]) if pd.notna(candle[col_name]) else 0.0
                        feat_list.append({
                            "name": col_name,
                            "raw_value": round(raw_v, 4),
                            "scaled_value": round(float(s_val), 4),
                            "weight": round(float(w), 4),
                            "contribution": round(float(cont), 4),
                            "bias": "BUY" if cont > 0 else "SELL"
                        })

                    bullish_feats = sorted([f for f in feat_list if f["contribution"] > 0], key=lambda x: x["contribution"], reverse=True)
                    bearish_feats = sorted([f for f in feat_list if f["contribution"] < 0], key=lambda x: x["contribution"])
                    primary_driver = sorted(feat_list, key=lambda x: abs(x["contribution"]), reverse=True)[0] if feat_list else None

                    feature_diagnostics = {
                        "model_accuracy": acc,
                        "model_reliable": model_reliable,
                        "samples_count": int(self.samples_counts.get(symbol, self.samples_count)),
                        "buy_probability": round(buy_prob, 4),
                        "sell_probability": round(sell_prob, 4),
                        "min_probability": round(effective_min_prob, 4),
                        "intercept": round(intercept, 4),
                        "features": feat_list,
                        "top_bullish": [f["name"] for f in bullish_feats[:3]],
                        "top_bearish": [f["name"] for f in bearish_feats[:3]],
                        "primary_driver": primary_driver["name"] if primary_driver else ""
                    }
            except Exception as ex_diag:
                logger.debug(f"[{symbol}] Ошибка извлечения весов признаков: {ex_diag}")

            # 1. Покупка BUY при превышении индивидуального порога актива
            if buy_prob >= effective_min_prob:
                reliability_note = "" if model_reliable else f" [Повышенный порог {effective_min_prob:.1%}, CV={acc:.1%}]"
                return {
                    "action": "BUY",
                    "probability": buy_prob,
                    "reason": f"Оценка направления BUY {buy_prob:.1%} >= порога {effective_min_prob:.1%}{reliability_note}",
                    "diagnostics": feature_diagnostics,
                    "model_reliable": model_reliable
                }
            # 2. Продажа SELL при превышении индивидуального порога актива
            elif sell_prob >= effective_min_prob:
                reliability_note = "" if model_reliable else f" [Повышенный порог {effective_min_prob:.1%}, CV={acc:.1%}]"
                return {
                    "action": "SELL",
                    "probability": sell_prob,
                    "reason": f"Оценка направления SELL {sell_prob:.1%} >= порога {effective_min_prob:.1%}{reliability_note}",
                    "diagnostics": feature_diagnostics,
                    "model_reliable": model_reliable
                }
            # 3. Нейтральная зона
            else:
                max_prob = float(max(buy_prob, sell_prob))
                return {
                    "action": "HOLD",
                    "probability": max_prob,
                    "reason": f"Оценка направления {max_prob:.1%} ниже порога {effective_min_prob:.1%} — сигнал не сформирован",
                    "diagnostics": feature_diagnostics,
                    "model_reliable": model_reliable
                }

        except Exception as e:
            logger.error(f"[{symbol}] Ошибка при прогнозировании: {e}")
            return {
                "action": "HOLD",
                "probability": 0.0,
                "reason": f"Исключение при прогнозировании: {e}"
            }
