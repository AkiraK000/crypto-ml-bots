import os
import time
import logging
from datetime import datetime
import pandas as pd

from predictor import ImpulsePredictor
from data_collector import DataCollector
from trade_executor import TradeExecutor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Основные параметры бота
SYMBOL = "SOLUSDT"
TIMEFRAME_MINUTES = 60
MODEL_PATH = '../models/SOL_ai_filter_model_v1.1.0.joblib'

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

API_KEY = os.getenv("BYBIT_API_KEY")
API_SECRET = os.getenv("BYBIT_API_SECRET")
IS_TESTNET = False
LONGEST_INDICATOR_PERIOD = 200
CANDLES_TO_FETCH = LONGEST_INDICATOR_PERIOD + 50
LOOP_DELAY_SECONDS = 3600


class TradingBotOrchestrator:
    """
    Класс, управляющий жизненным циклом торгового бота.
    """
    def __init__(self):
        """
        Инициализирует все необходимые компоненты бота.
        """
        logging.info("Инициализация AI торгового бота")
        try:
            self.predictor = ImpulsePredictor(model_path=MODEL_PATH)
            self.collector = DataCollector()
            self.executor = TradeExecutor(api_key=API_KEY, api_secret=API_SECRET, testnet=IS_TESTNET)

            self.last_processed_candle_time = None

            logging.info(f"Бот успешно инициализирован. Символ: {SYMBOL}, Тестнет: {IS_TESTNET}")
        except Exception as e:
            logging.critical(f"Критическая ошибка при инициализации бота: {e}", exc_info=True)
            raise

    def run_cycle(self):
        """
        Выполняет один полный цикл проверки и анализа.
        """
        try:
            logging.info("Начало нового цикла проверки")

            df_history = self.collector.get_historical_data(
                symbol=SYMBOL,
                interval=TIMEFRAME_MINUTES,
                limit=CANDLES_TO_FETCH
            )

            if df_history is None or df_history.empty:
                logging.error("Не удалось получить данные. Пропускаем цикл.")
                return

            last_closed_candle_time = df_history.index[-1]

            if self.last_processed_candle_time and self.last_processed_candle_time == last_closed_candle_time:
                logging.info(f"Новой закрытой свечи нет. Последняя обработанная: {last_closed_candle_time}. Ожидаем...")
                return

            logging.warning(f"Обнаружена новая закрытая свеча: {last_closed_candle_time}. Начинаем анализ...")

            signal, entry_price = self.predictor.get_prediction(df_history.iloc[:-1])

            if signal != 0:
                logging.warning(f"Получен итоговый сигнал на сделку! Передача в TradeExecutor...")
                self.executor.execute_trade(
                    signal=signal,
                    entry_price=entry_price,
                    symbol=SYMBOL
                )
            else:
                logging.info("Анализ завершен. Сигнала на сделку нет.")

            self.last_processed_candle_time = last_closed_candle_time

        except Exception as e:
            logging.error(f"Произошла ошибка в рабочем цикле: {e}", exc_info=True)

    def start(self):
        """
        Запускает основной бесконечный цикл работы бота.
        """
        logging.info("Бот запущен В работу")
        while True:
            try:
                self.run_cycle()
                logging.info(f"Проверка завершена. Пауза на {LOOP_DELAY_SECONDS} секунд.")
                time.sleep(LOOP_DELAY_SECONDS)
            except KeyboardInterrupt:
                logging.info("Остановка бота по команде пользователя (Ctrl+C).")
                break
            except Exception as e:
                logging.critical(f"Произошла критическая ошибка в главном цикле: {e}", exc_info=True)
                logging.info("Попытка перезапуска через 5 минут...")
                time.sleep(5 * 60)

if __name__ == "__main__":
    if not API_KEY or not API_SECRET:
        logging.error("Задайте BYBIT_API_KEY и BYBIT_API_SECRET (например, в .env)")
    else:
        bot = TradingBotOrchestrator()
        bot.start()
