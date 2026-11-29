import pandas as pd
import numpy as np
import ta
import joblib
import logging
import os

# Полный набор параметров стратегии
ATR_LEN = 14
ADX_LEN = 14
EMA_SHORT = 20
EMA_MEDIUM = 50
VOLUME_MA_LEN = 20
CANDLE_SIZE_MULT = 1.0
VOLUME_SPIKE_MULT = 1.2
IMPULSE_CANDLE_PERC = 0.003


class ImpulsePredictor:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            logging.error(f"Файл модели не найден по пути: {model_path}")
            raise FileNotFoundError(f"Файл модели не найден: {model_path}")

        logging.info(f"Загрузка модели из {model_path}...")
        self.model = joblib.load(model_path)
        self.feature_names_ = self.model.feature_name_
        logging.info("Модель успешно загружена.")

    def _calculate_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Приватный метод для расчета всех необходимых фичей.
        Теперь мы не полагаемся на `add_all_ta_features` для ключевых индикаторов.
        """
        logging.info("Расчет полного набора фичей (явный метод)...")

        df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=ATR_LEN,
                                                   fillna=True).average_true_range()
        df['volume_ma'] = df['volume'].rolling(window=VOLUME_MA_LEN).mean()
        df['volume_std'] = df['volume'].rolling(window=VOLUME_MA_LEN).std()
        df['candle_range'] = df['high'] - df['low']

        df['ema_short'] = ta.trend.EMAIndicator(close=df['close'], window=EMA_SHORT, fillna=True).ema_indicator()
        df['ema_medium'] = ta.trend.EMAIndicator(close=df['close'], window=EMA_MEDIUM, fillna=True).ema_indicator()

        adx_indicator = ta.trend.ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=ADX_LEN,
                                              fillna=True)
        df['adx'] = adx_indicator.adx()
        df['trend_adx_pos'] = adx_indicator.adx_pos()  # DI+
        df['trend_adx_neg'] = adx_indicator.adx_neg()  # DI-

        df['rsi'] = ta.momentum.RSIIndicator(close=df['close'], window=14, fillna=True).rsi()
        macd = ta.trend.MACD(close=df['close'], window_slow=26, window_fast=12, window_sign=9, fillna=True)
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()

        df = ta.add_all_ta_features(
            df, open="open", high="high", low="low", close="close", volume="volume", fillna=True,)

        # Финальная очистка данных после всех расчетов.
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

        logging.info("Полный набор фичей рассчитан.")
        return df

    def get_prediction(self, df_history: pd.DataFrame) -> (int, float):
        """
        Основной метод класса.
        """
        try:
            df_with_features = self._calculate_all_features(df_history.copy())
            last_candle = df_with_features.iloc[-1]

            is_volume_spike = last_candle['volume'] >= (
                        last_candle['volume_ma'] + VOLUME_SPIKE_MULT * last_candle.get('volume_std', 0))
            is_large_candle = last_candle['candle_range'] >= (last_candle['atr'] * CANDLE_SIZE_MULT)
            is_strong_move = abs(last_candle['close'] - last_candle['open']) / last_candle[
                'open'] >= IMPULSE_CANDLE_PERC

            is_impulse = is_volume_spike and is_large_candle and is_strong_move

            if not is_impulse:
                return 0, 0.0

            logging.warning(f"Найден импульс на свече {last_candle.name}. Проверяем моделью...")

            # Проверка на наличие фичей
            missing_features = set(self.feature_names_) - set(df_with_features.columns)
            if missing_features:
                logging.error(f"Критическая ошибка! В данных отсутствуют фичи, необходимые модели: {missing_features}")
                return 0, 0.0

            features_for_model = last_candle[self.feature_names_]
            prediction = self.model.predict(features_for_model.to_numpy().reshape(1, -1))

            if prediction[0] == 1:
                direction = np.sign(last_candle['close'] - last_candle['open'])
                entry_price = last_candle['close']
                logging.warning(
                    f"Модель одобрила сигнал! Направление: {'Лонг' if direction == 1 else 'Шорт'}, Цена: {entry_price}")
                return int(direction), entry_price
            else:
                logging.info("Модель отклонила сигнал после анализа импульса.")
                return 0, 0.0

        except Exception as e:
            logging.error(f"Ошибка в процессе предсказания: {e}", exc_info=True)
            return 0, 0.0
