import ccxt
import time
import logging
import pandas as pd
import os
import config
from predictor import VolatilityPredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logging.getLogger("urllib3").setLevel(logging.WARNING)

class AdaptiveGridBot:
    """
    Класс, реализующий логику адаптивного сеточного бота.
    """

    def __init__(self):
        """Инициализация бота, подключение к бирже и загрузка модели."""
        logging.info("Инициализация бота...")

        self.exchange = self._init_exchange()
        self.predictor = VolatilityPredictor(model_path=config.MODEL_PATH)
        # Внутренние переменные состояния бота
        self.symbol = config.SYMBOL
        self.current_grid_step = (config.MIN_GRID_STEP_PERCENT + config.MAX_GRID_STEP_PERCENT) / 2
        self.last_grid_update_cycle = -config.GRID_UPDATE_FREQUENCY  # Чтобы сетка обновилась на первом же цикле
        self.active_buy_orders = {}  # Словарь для хранения активных ордеров на покупку {order_id: order_data}
        self.positions_to_sell = {}  # Словарь для хранения позиций, для которых нужно выставить тейк-профит {buy_order_id: position_data}

        logging.info("Инициализация завершена.")

    def _init_exchange(self):
        """Создает и настраивает экземпляр ccxt для работы с биржей."""
        exchange_class = getattr(ccxt, 'binance')  # Можно легко поменять на 'bybit', 'okx' и т.д.
        exchange = exchange_class({
            'apiKey': config.API_KEY,
            'secret': config.API_SECRET,
            'options': {
                'defaultType': 'spot',  # Указываем, что работаем на спотовом рынке
            },
        })
        # Включаем режим песочницы, если это указано в конфиге
        if config.USE_SANDBOX:
            logging.warning("Бот работает в sandbox-режиме")
            exchange.set_sandbox_mode(True)

        return exchange

    def _get_historical_data(self) -> pd.DataFrame:
        """Загружает исторические данные с биржи для предсказателя."""
        logging.info(f"Загрузка {config.DATA_HISTORY_CANDLES} свечей для {self.symbol}...")
        try:
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, config.DATA_COLLECTION_INTERVAL, limit=config.DATA_HISTORY_CANDLES)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            logging.error(f"Ошибка при загрузке исторических данных: {e}")
            return pd.DataFrame()

    def _check_executed_orders(self):
        """Проверяет, какие из наших ордеров на покупку были исполнены."""
        logging.info("Проверка исполненных ордеров...")
        if not self.active_buy_orders:
            logging.info("Нет активных ордеров на покупку для проверки.")
            return
        # Создаем копию ключей, так как будем изменять словарь в цикле
        order_ids = list(self.active_buy_orders.keys())

        for order_id in order_ids:
            try:
                order_info = self.exchange.fetch_order(order_id, self.symbol)
                if order_info['status'] == 'closed':
                    logging.warning(f"Ордер на покупку {order_id} исполнен! Цена: {order_info['price']}, Количество: {order_info['filled']}")
                    # Добавляем информацию о купленной позиции в очередь на продажу
                    self.positions_to_sell[order_id] = {
                        'price': order_info['price'],
                        'amount': order_info['filled']
                    }
                    # Удаляем из списка активных ордеров
                    del self.active_buy_orders[order_id]
                elif order_info['status'] == 'canceled' or order_info['status'] == 'expired':
                    # Если ордер был отменен (например, нами в прошлом цикле), просто удаляем его
                    del self.active_buy_orders[order_id]

            except ccxt.OrderNotFound:
                logging.warning(f"Ордер {order_id} не найден на бирже. Возможно, он был исполнен и удален давно. Удаляем из нашего учета.")
                del self.active_buy_orders[order_id]
            except Exception as e:
                logging.error(f"Ошибка при проверке ордера {order_id}: {e}")

    def _place_take_profit_orders(self):
        """Размещает ордера на продажу (тейк-профит) для исполненных позиций."""
        logging.info("Размещение тейк-профит ордеров...")
        if not self.positions_to_sell:
            logging.info("Нет позиций для установки тейк-профита.")
            return

        # Создаем копию, так как будем изменять словарь
        positions_to_process = self.positions_to_sell.copy()
        self.positions_to_sell.clear()

        for buy_order_id, position in positions_to_process.items():
            try:
                # Рассчитываем цену тейк-профита
                take_profit_price = position['price'] * (1 + (self.current_grid_step * config.TAKE_PROFIT_MULTIPLIER / 100))
                amount_to_sell = position['amount']
                logging.warning(f"Выставление тейк-профита для позиции {buy_order_id}: Продажа {amount_to_sell:.6f} по цене {take_profit_price:.4f}")
                self.exchange.create_limit_sell_order(self.symbol, amount_to_sell, take_profit_price)
            except Exception as e:
                logging.error(f"Не удалось выставить тейк-профит для позиции {buy_order_id}: {e}")
                # Если не удалось, возвращаем позицию в очередь, чтобы попробовать в след. цикле
                self.positions_to_sell[buy_order_id] = position

    def _update_buy_grid(self, cycle_count: int):
        """Основная логика обновления сетки ордеров на покупку."""
        # Проверяем, нужно ли обновлять шаг и переставлять всю сетку
        if cycle_count - self.last_grid_update_cycle >= config.GRID_UPDATE_FREQUENCY:
            logging.info("ПОЛНОЕ ОБНОВЛЕНИЕ СЕТКИ...")
            self.last_grid_update_cycle = cycle_count

            # Получаем новый шаг от ML-модели
            df_history = self._get_historical_data()
            if not df_history.empty:
                self.current_grid_step = self.predictor.predict_grid_step(df_history)
            else:
                logging.error("Не удалось получить данные, обновление шага отложено.")
                return

            # Отменяем все старые ордера на покупку
            logging.info("Отмена старых ордеров на покупку...")
            for order_id in list(self.active_buy_orders.keys()):
                try:
                    self.exchange.cancel_order(order_id, self.symbol)
                except ccxt.OrderNotFound:
                    pass  # Ордер уже не существует, все в порядке
                except Exception as e:
                    logging.error(f"Ошибка при отмене ордера {order_id}: {e}")
            self.active_buy_orders.clear()
            time.sleep(2)  # Пауза после отмены

        # Доразмещаем недостающие ордера до MAX_ACTIVE_GRIDS
        needed_orders = config.MAX_ACTIVE_GRIDS - len(self.active_buy_orders)
        if needed_orders <= 0:
            logging.info("Сетка ордеров на покупку заполнена. Доразмещение не требуется.")
            return

        logging.info(f"Требуется доразместить {needed_orders} ордеров на покупку.")
        try:
            ticker = self.exchange.fetch_ticker(self.symbol)
            current_price = ticker['last']

            # Находим самый нижний из уже стоящих ордеров, чтобы ставить новые еще ниже
            lowest_price = min(
                [o['price'] for o in self.active_buy_orders.values()]) if self.active_buy_orders else current_price

            for i in range(1, needed_orders + 1):
                price_step = self.current_grid_step / 100
                # Новый ордер ставим относительно самого нижнего из существующих
                order_price = lowest_price * (1 - i * price_step)
                amount = config.DEPOSIT_PER_GRID_LEVEL / order_price

                logging.info(f"Размещение нового ордера на покупку: {amount:.6f} {self.symbol} по цене {order_price:.4f}")
                new_order = self.exchange.create_limit_buy_order(self.symbol, amount, order_price)
                self.active_buy_orders[new_order['id']] = {'price': order_price, 'amount': amount}

        except Exception as e:
            logging.error(f"Ошибка при доразмещении ордеров: {e}")

    def run(self):
        """Основной бесконечный цикл работы бота."""
        logging.info(f"Запуск адаптивного сеточного бота для {self.symbol}!")
        cycle_count = 0
        while True:
            cycle_count += 1
            logging.info(f"НАЧАЛО ЦИКЛА #{cycle_count}...")
            try:
                self._check_executed_orders()
                self._place_take_profit_orders()
                self._update_buy_grid(cycle_count)
            except Exception as e:
                logging.error(f"Критическая ошибка в основном цикле: {e}")

            logging.info(f"Цикл #{cycle_count} завершен. Пауза на {config.LOOP_DELAY_SECONDS} секунд.")
            time.sleep(config.LOOP_DELAY_SECONDS)


if __name__ == '__main__':
    try:
        bot = AdaptiveGridBot()
        bot.run()
    except KeyboardInterrupt:
        logging.info("Программа завершена пользователем.")
    except Exception as e:
        logging.critical(f"Не удалось запустить бота из-за критической ошибки при инициализации: {e}")

