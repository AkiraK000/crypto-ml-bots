from pybit.unified_trading import HTTP
import logging

# Параметры стратегии
TARGET_PERC = 0.007  # Тейк-профит +0.7%
STOP_PERC = 0.0035  # Стоп-лосс -0.35%
ORDER_SIZE_USDT = 100  # Размер позиции в USDT для теста

class TradeExecutor:
    """
    Отвечает за исполнение торговых операций на бирже:
    открытие позиций с TP/SL.
    """
    def __init__(self, api_key: str, api_secret: str, testnet=False):
        """
        Инициализирует сессию для торговли.
        :param api_key: API ключ.
        :param api_secret: API секрет.
        :param testnet: True для демо-счета.
        """
        try:
            self.session = HTTP(
                testnet=testnet,
                api_key=api_key,
                api_secret=api_secret,
            )
            logging.info(f"Сессия TradeExecutor с Bybit API (Testnet={testnet}) успешно инициализирована.")
        except Exception as e:
            logging.error(f"Не удалось инициализировать сессию TradeExecutor: {e}")
            self.session = None

    def execute_trade(self, signal: int, entry_price: float, symbol: str = "ETHUSDT"):
        """
        Выполняет торговый приказ на основе сигнала.
        :param signal: 1 для лонга, -1 для шорта.
        :param entry_price: Цена входа в сделку.
        :param symbol: Торговая пара.
        """
        if not self.session or signal == 0:
            return
        logging.warning(f"Получен сигнал на сделку! Сигнал: {signal}, Цена: {entry_price}")

        # Определяем направление и параметры ордера
        side = "Buy" if signal == 1 else "Sell"

        # Рассчитываем Take Profit и Stop Loss
        if signal == 1:  # Long
            take_profit = entry_price * (1 + TARGET_PERC)
            stop_loss = entry_price * (1 - STOP_PERC)
        else:  # Short
            take_profit = entry_price * (1 - TARGET_PERC)
            stop_loss = entry_price * (1 + STOP_PERC)

        # Рассчитываем количество актива для покупки/продажи
        qty = ORDER_SIZE_USDT / entry_price

        try:
            logging.info(f"Отправка ордера: {side} {qty:.5f} {symbol} по рынку.")
            logging.info(f"Take Profit: {take_profit:.4f}, Stop Loss: {stop_loss:.4f}")

            response = self.session.place_order(
                category="spot",
                symbol=symbol,
                side=side,
                orderType="Market",
                qty=f"{qty:.5f}",  # Bybit требует qty в виде строки
                takeProfit=f"{take_profit:.4f}",
                stopLoss=f"{stop_loss:.4f}",
            )

            if response.get('retCode') == 0:
                order_id = response['result']['orderId']
                logging.warning(f"Ордер успешно размещен! ID ордера: {order_id}")
            else:
                logging.error(f"Ошибка при размещении ордера: {response.get('retMsg', 'Неизвестная ошибка')}")

        except Exception as e:
            logging.error(f"Критическая ошибка при отправке ордера: {e}")
