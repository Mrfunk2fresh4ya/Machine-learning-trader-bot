# ML Trading Bot

A sophisticated machine learning-based trading bot for MetaTrader 5 that uses multiple ML models to generate trading signals for forex and cryptocurrency pairs.

![ML Trading Bot](https://github.com/Mrfunk2fresh4ya/Machine-learning-trader-bot/raw/main/screenshots/bot_interface.png)

## Features

- **Multi-Symbol Trading**: Supports XAUUSD, EURUSD, ETHUSD, and SOLUSD
- **Multiple Timeframes**: Analyzes 1m, 5m, 15m, 1h, 4h, and 1d charts
- **Machine Learning Models**: 
  - Random Forest Classifier
  - Gradient Boosting Classifier
  - LSTM Neural Networks (for large datasets)
- **Technical Indicators**:
  - EMA (9, 21, 50, 200)
  - RSI
  - ATR
  - Volume analysis
  - Price action patterns
- **Automated Trading**:
  - Dynamic entry/exit signals
  - Automatic stop loss and take profit
  - Position management
  - Risk management
- **Learning Mode**: Continuously trains and improves models with new market data
- **User-Friendly GUI**: Real-time visualization of signals, charts, and trading activity

## Requirements

- Python 3.7+
- MetaTrader 5 terminal with active account
- Required Python packages:
  - numpy
  - pandas
  - matplotlib
  - MetaTrader5
  - scikit-learn
  - tensorflow/keras
  - joblib
  - tkinter

## Installation

1. Clone this repository:
```bash
git clone https://github.com/Mrfunk2fresh4ya/Machine-learning-trader-bot.git
cd Machine-learning-trader-bot
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Make sure you have MetaTrader 5 installed and configured with an active account.

## Usage

1. Run the bot:
```bash
python main.py
```

2. In the GUI:
   - Enter your MetaTrader 5 terminal path and click "Connect"
   - Adjust trading parameters (lot size, risk tolerance)
   - Monitor signals and trading activity in the log window
   - Use the "Start Learning" button to begin training models with current market data

## Trading Strategy

The bot uses a combination of technical analysis and machine learning to generate trading signals:

1. **Data Collection**: Gathers historical and real-time market data across multiple timeframes
2. **Feature Engineering**: Calculates technical indicators and extracts relevant features
3. **Signal Generation**:
   - ML models predict price direction (buy, sell, neutral)
   - Confidence scores determine signal strength
   - Fallback to basic technical signals when ML models are unavailable
4. **Trade Execution**:
   - Trades only the symbol with highest win probability
   - Requires minimum confidence threshold (adjustable)
   - Sets dynamic stop loss and take profit based on ATR
5. **Position Management**:
   - Monitors open positions
   - Moves stop loss to breakeven when in profit
   - Closes positions on trend reversal signals

## Customization

You can customize the bot by modifying:

- `symbols` list to add/remove trading instruments
- `timeframes` dictionary to change analyzed timeframes
- Risk parameters and lot sizes
- ML model hyperparameters
- Technical indicators and signal generation logic

## Disclaimer

This trading bot is provided for educational and research purposes only. Trading financial markets involves significant risk of loss. Past performance is not indicative of future results. Use at your own risk.

## License

[MIT License](LICENSE)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. 