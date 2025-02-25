# ML Trading Bot - Quick Start Guide

This guide will help you get started with the ML Trading Bot quickly.

## Prerequisites

1. **MetaTrader 5 Platform**
   - Download and install MetaTrader 5 from [the official website](https://www.metatrader5.com/en/download)
   - Create a demo account if you don't have a live account
   - Log in to your account

2. **Python Environment**
   - Python 3.7 or higher
   - Required packages (installed via `pip install -r requirements.txt`)

## Installation

1. **Clone or download the repository**
   ```bash
   git clone https://github.com/Mrfunk2fresh4ya/Machine-learning-trader-bot.git
   cd Machine-learning-trader-bot
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## First Run

1. **Start MetaTrader 5**
   - Open your MetaTrader 5 platform
   - Log in to your account
   - Make sure it's running in the background

2. **Launch the ML Trading Bot**
   ```bash
   python main.py
   ```

3. **Connect to MetaTrader 5**
   - In the bot's GUI, enter the path to your MetaTrader 5 terminal executable
   - Click "Connect"
   - You should see a confirmation message that the connection was successful

## Initial Configuration

1. **Adjust Trading Parameters**
   - Set your preferred lot size (default: 0.01)
   - Adjust risk tolerance slider (default: 80%)
   - These settings determine how aggressive the bot will trade

2. **Start Learning Mode (Optional but Recommended)**
   - Click "Start Learning" to begin training ML models
   - This process will take some time (10-30 minutes)
   - You'll see progress updates in the log window
   - Models will be saved to the `models/` directory

## Monitoring Trading Activity

1. **Signal Indicators**
   - The "Market Signals" panel shows current signals for each symbol
   - Green = BUY, Red = SELL, Gray = NEUTRAL
   - The percentage shows the confidence level (winrate)

2. **Price Chart**
   - Shows the price chart for the currently selected symbol
   - Displays EMA lines and signal markers

3. **Log Window**
   - Provides detailed information about bot activities
   - Color-coded messages for different types of events

## Managing Trades

1. **Automatic Trading**
   - The bot automatically trades the symbol with the highest winrate
   - It only trades when the confidence exceeds your risk tolerance setting

2. **Manual Controls**
   - "Close All Profitable" - Closes all positions currently in profit
   - "Set Tight SL" - Moves stop loss levels closer to current price
   - "Test Buy EURUSD" - Places a test buy order for EURUSD

## Troubleshooting

1. **Connection Issues**
   - Make sure MetaTrader 5 is running and logged in
   - Verify the correct path to the terminal executable
   - Check that your account has trading permissions

2. **No Signals Generated**
   - Initial data collection takes time (5-10 minutes)
   - Models need to be trained (use "Start Learning")
   - Market conditions may not meet signal criteria

3. **Bot Not Trading**
   - Check if trading is active (should say "Trading started")
   - Verify that signal confidence exceeds risk tolerance
   - Ensure you have sufficient balance in your MT5 account

## Next Steps

1. **Customize the Bot**
   - Edit `main.py` to modify trading parameters
   - Add new symbols or timeframes
   - Adjust technical indicators or ML parameters

2. **Monitor Performance**
   - Keep track of win/loss ratio
   - Adjust risk tolerance based on performance
   - Consider retraining models periodically

3. **Move to Live Trading**
   - Only after thorough testing on a demo account
   - Start with minimal lot sizes
   - Gradually increase as you gain confidence in the system 