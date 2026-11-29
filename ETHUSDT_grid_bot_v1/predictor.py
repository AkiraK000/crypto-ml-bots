import pandas as pd
import numpy as np
import ta
import joblib
import logging
import config

class VolatilityPredictor:
    """
    Класс-обертка для ML-моделей, предсказывающих волатильность.
    Полностью инкапсулирует логику расчета признаков и предсказания.
    """
    def __init__(self, model_path: str):
        """
        Инициализирует предсказатель, загружая обученную модель.
        :param model_path: Путь к файлу модели (.joblib).
        """
        logging.info(f"Инициализация предсказателя. Загрузка ML-модели из {model_path}...")
        try:
            self.model = joblib.load(model_path)
            # Сразу получаем список фичей, на которых обучалась модель.
            # Это защищает нас от ошибок, если мы изменим набор фичей в будущем.
            self.feature_names_ = self.model.feature_name_
            logging.info("Модель успешно загружена.")
        except FileNotFoundError:
            logging.error(f"Критическая ошибка: Файл модели не найден по пути: {model_path}")
            # Если модель не найдена, приложение не может работать. Вызываем исключение.
            raise
        except Exception as e:
            logging.error(f"Не удалось загрузить модель: {e}")
            raise

    def _calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Приватный метод для расчета всех необходимых признаков.
        Этот код должен быть максимально синхронизирован со скриптом
        для Feature Engineering.
        """
        logging.info("Расчет технических индикаторов для предсказания...")
        # Используем копию, чтобы не изменять оригинальный DataFrame
        df_features = df.copy()
        ta.add_all_ta_features(df_features, open="open", high="high", low="low", close="close", volume="volume", fillna=True)
        df_features.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_features.fillna(method='ffill', inplace=True)
        df_features.fillna(0, inplace=True)
        logging.info("Расчет индикаторов завершен.")
        return df_features

    def predict_grid_step(self, df_history: pd.DataFrame) -> float:
        """
        Основной публичный метод. Принимает исторические данные и возвращает
        предсказанный шаг сетки в процентах, прошедший все проверки.

        :param df_history: DataFrame с историческими данными (OHLCV).
        :return: Предсказанный и проверенный шаг сетки (например, 1.5 для 1.5%).
        """
        # Проверка на достаточность данных
        if len(df_history) < config.DATA_HISTORY_CANDLES:
            logging.warning(f"Недостаточно исторических данных ({len(df_history)} из {config.DATA_HISTORY_CANDLES} необходимых). Используем среднее значение шага.")
            # Возвращаем "безопасное" среднее значение из конфига (Не забыть, а то был косяк уже)
            return (config.MIN_GRID_STEP_PERCENT + config.MAX_GRID_STEP_PERCENT) / 2
        df_with_features = self._calculate_features(df_history)
        last_features = df_with_features.iloc[-1]
        try:
            features_for_prediction = last_features[self.feature_names_]
        except KeyError as e:
            logging.error(f"Ошибка! В данных отсутствуют необходимые для модели признаки: {e}")
            # В случае такой ошибки возвращаем безопасное среднее значение
            return (config.MIN_GRID_STEP_PERCENT + config.MAX_GRID_STEP_PERCENT) / 2

        # Модель предсказывает значение (например, 0.015), мы вернем его в процентах
        predicted_value = self.model.predict(features_for_prediction.to_numpy().reshape(1, -1))[0]
        predicted_percentage = predicted_value * 100

        logging.info(f"Модель предсказала сырое значение шага: {predicted_percentage:.2f}%")
        # Применяем коэффициент безопасности из конфига
        final_prediction = predicted_percentage * config.SAFETY_MULTIPLIER
        # Финальная проверка на соответствие лимитам из конфига
        # Пункт обязательный, а то иногда случаются сбои в работе прогностического модуля и их нельзя допускать в работу.
        clipped_prediction = np.clip(
            final_prediction,
            config.MIN_GRID_STEP_PERCENT,
            config.MAX_GRID_STEP_PERCENT
        )

        if clipped_prediction != final_prediction:
            logging.warning(f"Предсказание было скорректировано! Исходное: {final_prediction:.2f}%, Итоговое: {clipped_prediction:.2f}%.")

        logging.info(f"Итоговый предсказанный шаг сетки: {clipped_prediction:.2f}%")
        return clipped_prediction
