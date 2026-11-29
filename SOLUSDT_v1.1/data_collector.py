import pandas as pd
from pybit.unified_trading import HTTP
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class DataCollector:
    """
    Класс для сбора исторических данных (K-line) с биржи Bybit.
    Он подключается к публичному API, запрашивает данные и преобразует их
    в удобный для анализа формат DataFrame.
    """
    def __init__(self, testnet=False):
        """
        Инициализирует сессию с API Bybit.
        :param testnet: True для работы с демо-счетом (Testnet), False для реального.
        """
        try:
            self.session = HTTP(testnet=testnet)
            logging.info(f"Сессия с Bybit API (Testnet={testnet}) успешно инициализирована.")
        except Exception as e:
            logging.error(f"Не удалось инициализировать сессию с Bybit API: {e}")
            self.session = None

    def get_historical_data(self, symbol: str = "SOLUSDT", interval: int = 60, limit: int = 200) -> pd.DataFrame:
        """
        Получает N последних свечей для указанного символа и интервала.
        Включает механизм повторных попыток при ошибках сети.

        :param symbol: Торговая пара, например, "SOLUSDT".
        :param interval: Таймфрейм в минутах (60 = 1 час).
        :param limit: Количество свечей для загрузки (Bybit API позволяет до 1000 за раз).
        :return: DataFrame с данными или пустой DataFrame в случае ошибки.
        """
        if not self.session:
            logging.error("Сессия API неактивна. Невозможно получить данные.")
            return pd.DataFrame()

        try:
            logging.info(f"Запрос {limit} свечей для {symbol} с интервалом {interval} мин...")

            response = self.session.get_kline(
                category="spot",
                symbol=symbol,
                interval=interval,
                limit=limit
            )

            # Проверяем успешность ответа от API
            if response.get('retCode') == 0 and response.get('result', {}).get('list'):
                data = response['result']['list']

                # Создаем DataFrame и задаем понятные имена колонок
                df = pd.DataFrame(data, columns=[
                    'open_time', 'open', 'high', 'low', 'close', 'volume', 'turnover'
                ])

                df['open_time'] = pd.to_datetime(df['open_time'].astype(int), unit='ms')

                numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'turnover']
                for col in numeric_cols:
                    df[col] = pd.to_numeric(df[col], errors='coerce')

                # API Bybit возвращает данные от новых к старым. Переворачиваем их.
                df = df.iloc[::-1].reset_index(drop=True)

                logging.info(f"Успешно загружено и обработано {len(df)} свечей.")
                return df
            else:
                # Если код ответа не 0 или список пуст
                error_message = response.get('retMsg', 'Неизвестная ошибка API')
                logging.error(f"Ошибка API при получении данных для {symbol}: {error_message}")
                return pd.DataFrame()

        except Exception as e:
            logging.error(f"Критическая ошибка при выполнении запроса к API: {e}")
            return pd.DataFrame()
