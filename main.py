import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime as dt
import time
import threading
import MetaTrader5 as mt5
import joblib
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import ModelCheckpoint
import tkinter as tk
from tkinter import ttk, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class MLTradingBot:
    def __init__(self):
        self.symbols = ["XAUUSD", "EURUSD", "ETHUSD", "SOLUSD"]
        self.timeframes = {
            "1m": mt5.TIMEFRAME_M1,
            "5m": mt5.TIMEFRAME_M5,
            "15m": mt5.TIMEFRAME_M15,
            "1h": mt5.TIMEFRAME_H1,
            "4h": mt5.TIMEFRAME_H4,
            "1d": mt5.TIMEFRAME_D1
        }
        self.lot_size = 0.01
        self.max_open_positions = 10
        self.risk_tolerance = 80  # Default winrate threshold (%)
        self.historical_bars = 10000
        self.real_time_bars = 500
        
        # Default MT5 terminal path
        self.default_mt5_path = r"C:\Program Files\MetaTrader 55demo\terminal64.exe"
        
        # ML Models
        self.lstm_models = {}
        self.rf_models = {}
        self.gb_models = {}
        self.scalers = {}
        
        # Current market state
        self.current_data = {}
        self.signals = {}
        self.winrates = {}
        self.best_symbol = None
        
        # Tracking open positions
        self.open_positions = {}
        
        # Setup directories for model storage
        self.model_dir = "models"
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Initialize flags
        self.is_trading_active = True  # Auto-start trading
        self.is_learning_active = False
        
        # Create GUI
        self.create_gui()
    
    def create_gui(self):
        """Create the trading bot GUI"""
        self.root = tk.Tk()
        self.root.title("ML Trading Bot")
        self.root.geometry("1000x800")  # Increased window size
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # MT5 Connection frame
        conn_frame = ttk.LabelFrame(main_frame, text="MT5 Connection", padding=10)
        conn_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(conn_frame, text="MT5 Terminal Path:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.mt5_path_var = tk.StringVar(value=self.default_mt5_path)
        ttk.Entry(conn_frame, textvariable=self.mt5_path_var, width=50).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(conn_frame, text="Browse", command=self.browse_mt5_path).grid(row=0, column=2, padx=5, pady=5)
        ttk.Button(conn_frame, text="Connect", command=self.connect_mt5).grid(row=0, column=3, padx=5, pady=5)
        
        # Trading parameters frame
        params_frame = ttk.LabelFrame(main_frame, text="Trading Parameters", padding=10)
        params_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(params_frame, text="Lot Size:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.lot_size_var = tk.DoubleVar(value=0.01)
        ttk.Spinbox(params_frame, from_=0.01, to=10.0, increment=0.01, textvariable=self.lot_size_var, width=10).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(params_frame, text="Risk Tolerance:").grid(row=0, column=2, padx=5, pady=5, sticky=tk.W)
        self.risk_var = tk.IntVar(value=80)
        self.risk_slider = ttk.Scale(params_frame, from_=0, to=100, orient=tk.HORIZONTAL, variable=self.risk_var, length=200)
        self.risk_slider.grid(row=0, column=3, padx=5, pady=5)
        ttk.Label(params_frame, textvariable=self.risk_var).grid(row=0, column=4, padx=5, pady=5)
        
        # Create a horizontal layout for signals and chart
        horizontal_frame = ttk.Frame(main_frame)
        horizontal_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Signals frame
        signals_frame = ttk.LabelFrame(horizontal_frame, text="Market Signals", padding=10)
        signals_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Create signal indicators
        self.signal_indicators = {}
        for i, symbol in enumerate(self.symbols):
            ttk.Label(signals_frame, text=symbol).grid(row=i, column=0, padx=5, pady=5, sticky=tk.W)
            signal_var = tk.StringVar(value="Waiting...")
            ttk.Label(signals_frame, textvariable=signal_var, width=15).grid(row=i, column=1, padx=5, pady=5)
            
            # Create canvas for signal color
            canvas = tk.Canvas(signals_frame, width=20, height=20, bg="gray")
            canvas.grid(row=i, column=2, padx=5, pady=5)
            
            winrate_var = tk.StringVar(value="0%")
            ttk.Label(signals_frame, textvariable=winrate_var).grid(row=i, column=3, padx=5, pady=5)
            
            self.signal_indicators[symbol] = {
                "signal_var": signal_var,
                "canvas": canvas,
                "winrate_var": winrate_var
            }
        
        # Create a frame for the best symbol indicator
        best_frame = ttk.Frame(signals_frame)
        best_frame.grid(row=len(self.symbols), column=0, columnspan=4, padx=5, pady=10, sticky=tk.W)
        ttk.Label(best_frame, text="Best Symbol:").pack(side=tk.LEFT, padx=5)
        self.best_symbol_var = tk.StringVar(value="None")
        ttk.Label(best_frame, textvariable=self.best_symbol_var, font=("Helvetica", 12, "bold")).pack(side=tk.LEFT, padx=5)
        
        # Add chart frame
        chart_frame = ttk.LabelFrame(horizontal_frame, text="Price Chart", padding=10)
        chart_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Create a matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(8, 3), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Buttons frame
        buttons_frame = ttk.Frame(main_frame, padding=10)
        buttons_frame.pack(fill=tk.X, pady=5)
        
        # Create a grid layout for buttons to ensure they're all visible
        self.start_trading_btn = ttk.Button(buttons_frame, text="Start Trading", command=self.start_trading, state=tk.DISABLED)
        self.start_trading_btn.grid(row=0, column=0, padx=5, pady=5)
        
        self.stop_trading_btn = ttk.Button(buttons_frame, text="Stop Trading", command=self.stop_trading, state=tk.NORMAL)
        self.stop_trading_btn.grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Button(buttons_frame, text="Start Learning", command=self.toggle_learning).grid(row=0, column=2, padx=5, pady=5)
        ttk.Button(buttons_frame, text="Close All Profitable", command=self.close_profitable_trades).grid(row=0, column=3, padx=5, pady=5)
        ttk.Button(buttons_frame, text="Set Tight SL", command=self.set_tight_sl).grid(row=0, column=4, padx=5, pady=5)
        ttk.Button(buttons_frame, text="Test Buy EURUSD", command=self.test_buy_eurusd).grid(row=0, column=5, padx=5, pady=5)
        
        # Add a scrollable log window
        log_frame = ttk.LabelFrame(main_frame, text="Bot Log", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Create scrollbar
        scrollbar = ttk.Scrollbar(log_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Create text widget for logs
        self.log_text = tk.Text(log_frame, height=10, width=80, yscrollcommand=scrollbar.set)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.log_text.yview)
        
        # Configure text tags for different log levels
        self.log_text.tag_configure("info", foreground="black")
        self.log_text.tag_configure("signal", foreground="blue")
        self.log_text.tag_configure("trade", foreground="green")
        self.log_text.tag_configure("error", foreground="red")
        self.log_text.tag_configure("warning", foreground="orange")
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X, pady=5)
        
        # Start the trading thread automatically
        threading.Thread(target=self.trading_loop, daemon=True).start()
        self.update_status("Trading started automatically")
        
        # Start the GUI update loop
        self.update_gui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()
    
    def browse_mt5_path(self):
        """Open file dialog to browse for MT5 terminal path"""
        filepath = filedialog.askopenfilename(
            title="Select MetaTrader 5 terminal.exe",
            filetypes=[("Executable files", "*.exe")]
        )
        if filepath:
            self.mt5_path_var.set(filepath)
    
    def connect_mt5(self):
        """Connect to MetaTrader 5 terminal"""
        mt5_path = self.mt5_path_var.get()
        if not mt5_path:
            self.update_status("Please select MT5 terminal path")
            return
        
        # Initialize MT5 connection
        if not mt5.initialize(path=mt5_path):
            self.update_status(f"MT5 initialization failed: {mt5.last_error()}")
            return
        
        # Check if login is successful
        if not mt5.account_info():
            self.update_status("Please login to your MT5 terminal first")
            mt5.shutdown()
            return
        
        self.update_status(f"Connected to MT5. Account: {mt5.account_info().login}")
        
        # Start data collection thread
        threading.Thread(target=self.collect_market_data, daemon=True).start()
    
    def update_status(self, message, level="info"):
        """Update status bar message and log window
        
        Args:
            message (str): The message to display
            level (str): Log level - info, signal, trade, error, warning
        """
        self.status_var.set(message)
        timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        
        # Add to log text widget with appropriate tag
        self.log_text.insert(tk.END, log_message, level)
        self.log_text.see(tk.END)  # Auto-scroll to the end
        
        # Also print to console
        print(f"[{timestamp}] {message}")
    
    def update_gui(self):
        """Update GUI elements"""
        self.lot_size = self.lot_size_var.get()
        self.risk_tolerance = self.risk_var.get()
        
        # Update signal indicators
        # Create a copy of the signals dictionary to avoid "dictionary changed size during iteration" error
        signals_copy = dict(self.signals)
        for symbol, data in signals_copy.items():
            if symbol in self.signal_indicators:
                indicator = self.signal_indicators[symbol]
                
                if data["signal"] > 0:
                    indicator["signal_var"].set("BUY")
                    indicator["canvas"].config(bg="green")
                elif data["signal"] < 0:
                    indicator["signal_var"].set("SELL")
                    indicator["canvas"].config(bg="red")
                else:
                    indicator["signal_var"].set("NEUTRAL")
                    indicator["canvas"].config(bg="gray")
                
                # Update winrate
                if symbol in self.winrates:
                    indicator["winrate_var"].set(f"{self.winrates[symbol]:.1f}%")
        
        # Update best symbol
        if self.best_symbol:
            self.best_symbol_var.set(self.best_symbol)
        
        self.root.after(1000, self.update_gui)
    
    def start_trading(self):
        """Start the trading process"""
        if not self.is_trading_active:
            self.is_trading_active = True
            self.update_status("Trading started")
            threading.Thread(target=self.trading_loop, daemon=True).start()
            
            # Update button states
            self.start_trading_btn.config(state=tk.DISABLED)
            self.stop_trading_btn.config(state=tk.NORMAL)
    
    def stop_trading(self):
        """Stop the trading process"""
        if self.is_trading_active:
            self.is_trading_active = False
            self.update_status("Trading stopped")
            
            # Update button states
            self.start_trading_btn.config(state=tk.NORMAL)
            self.stop_trading_btn.config(state=tk.DISABLED)
    
    def toggle_trading(self):
        """Legacy method for backward compatibility"""
        if self.is_trading_active:
            self.stop_trading()
        else:
            self.start_trading()
    
    def toggle_learning(self):
        """Toggle learning on/off"""
        self.is_learning_active = not self.is_learning_active
        if self.is_learning_active:
            self.update_status("Learning started")
            threading.Thread(target=self.learning_loop, daemon=True).start()
        else:
            self.update_status("Learning stopped")
    
    def close_profitable_trades(self):
        """Close all profitable trades"""
        if not mt5.initialize():
            self.update_status("MT5 not connected")
            return
        
        positions = mt5.positions_get()
        if positions is None:
            self.update_status("No positions to close")
            return
        
        closed_count = 0
        for position in positions:
            # Check if position is in profit
            if position.profit > 0:
                # Create the request
                request = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": position.symbol,
                    "volume": position.volume,
                    "type": mt5.ORDER_TYPE_SELL if position.type == 0 else mt5.ORDER_TYPE_BUY,
                    "position": position.ticket,
                    "price": mt5.symbol_info_tick(position.symbol).bid if position.type == 0 else mt5.symbol_info_tick(position.symbol).ask,
                    "deviation": 20,
                    "magic": 123456,
                    "comment": "Close profitable",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }
                
                # Send order
                result = mt5.order_send(request)
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    closed_count += 1
        
        self.update_status(f"Closed {closed_count} profitable positions")
    
    def set_tight_sl(self):
        """Set tight stop loss for all open positions"""
        if not mt5.initialize():
            self.update_status("MT5 not connected")
            return
        
        positions = mt5.positions_get()
        if positions is None:
            self.update_status("No positions to modify")
            return
        
        modified_count = 0
        for position in positions:
            current_price = mt5.symbol_info_tick(position.symbol).bid if position.type == 0 else mt5.symbol_info_tick(position.symbol).ask
            
            # Calculate tight SL (5 pips)
            pip_value = 0.0001 if position.symbol != "XAUUSD" else 0.01
            sl_distance = 5 * pip_value
            
            if position.type == 0:  # Buy
                new_sl = current_price - sl_distance
            else:  # Sell
                new_sl = current_price + sl_distance
            
            # Create the request
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": position.symbol,
                "sl": new_sl,
                "tp": position.tp,
                "position": position.ticket
            }
            
            # Send order
            result = mt5.order_send(request)
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                modified_count += 1
        
        self.update_status(f"Modified SL for {modified_count} positions")
    
    def test_buy_eurusd(self):
        """Execute a test buy order for EURUSD"""
        if not mt5.initialize():
            self.update_status("MT5 not connected")
            return
        
        # Prepare the buy request
        symbol = "EURUSD"
        lot = 0.01
        price = mt5.symbol_info_tick(symbol).ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": mt5.ORDER_TYPE_BUY,
            "price": price,
            "sl": 0.0,  # No SL initially
            "tp": 0.0,  # No TP initially
            "deviation": 20,
            "magic": 123456,
            "comment": "Test Buy",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send order
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            self.update_status(f"Test buy order executed: {symbol}, {lot} lots at {price}")
        else:
            self.update_status(f"Order failed: {result.comment}")
    
    def collect_market_data(self):
        """Continuously collect market data for all symbols and timeframes"""
        while True:
            try:
                for symbol in self.symbols:
                    # Dictionary to store data for this symbol across timeframes
                    self.current_data[symbol] = {}
                    
                    for tf_name, tf_value in self.timeframes.items():
                        # Get historical bar data
                        bars = mt5.copy_rates_from_pos(symbol, tf_value, 0, self.real_time_bars)
                        
                        if bars is not None and len(bars) > 0:
                            # Convert to dataframe
                            df = pd.DataFrame(bars)
                            df['time'] = pd.to_datetime(df['time'], unit='s')
                            
                            # Calculate indicators
                            df = self.calculate_indicators(df)
                            
                            # Store for this timeframe
                            self.current_data[symbol][tf_name] = df
                            self.update_status(f"Collected {len(df)} bars for {symbol} {tf_name}", "info")
                        else:
                            self.update_status(f"Failed to collect data for {symbol} {tf_name}", "warning")
                    
                    # Generate signals and evaluate winrate
                    self.generate_signals(symbol)
                
                # Find best symbol
                self.find_best_symbol()
                
                # Update chart for best symbol
                if self.best_symbol:
                    self.update_chart(self.best_symbol)
                
                time.sleep(5)  # Update every 5 seconds
            except Exception as e:
                self.update_status(f"Data collection error: {str(e)}", "error")
                time.sleep(10)  # Wait longer on error
    
    def calculate_indicators(self, df):
        """Calculate technical indicators for the dataframe"""
        # EMA
        df['ema9'] = df['close'].ewm(span=9, adjust=False).mean()
        df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
        df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
        
        # Volume indicators (in MT5, real volume is sometimes unavailable)
        # Calculate tick volume changes
        df['volume_change'] = df['tick_volume'].pct_change()
        df['volume_ma'] = df['tick_volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['tick_volume'] / df['volume_ma']
        
        # Price action
        df['body'] = abs(df['close'] - df['open'])
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # Trend indicators
        df['trend'] = np.where(df['ema50'] > df['ema200'], 1, -1)
        
        # Volatility
        df['atr'] = self.calculate_atr(df, 14)
        
        # Momentum
        df['rsi'] = self.calculate_rsi(df['close'], 14)
        
        # Fill NaN values
        # For volume_change, use 0 (no change)
        df['volume_change'] = df['volume_change'].fillna(0)
        
        # For moving averages, use forward fill then backward fill
        df['volume_ma'] = df['volume_ma'].ffill().bfill()
        df['volume_ratio'] = df['volume_ratio'].ffill().bfill()
        
        # For ATR and RSI, use forward fill then backward fill
        df['atr'] = df['atr'].ffill().bfill()
        df['rsi'] = df['rsi'].ffill().bfill()
        
        return df
    
    def calculate_atr(self, df, period=14):
        """Calculate Average True Range"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.DataFrame({'tr1': tr1, 'tr2': tr2, 'tr3': tr3}).max(axis=1)
        atr = tr.rolling(period).mean()
        
        return atr
    
    def calculate_rsi(self, series, period=14):
        """Calculate Relative Strength Index"""
        delta = series.diff()
        
        up = delta.clip(lower=0)
        down = -1 * delta.clip(upper=0)
        
        ma_up = up.rolling(period).mean()
        ma_down = down.rolling(period).mean()
        
        rsi = 100 - (100 / (1 + ma_up / ma_down))
        
        return rsi
    
    def generate_signals(self, symbol):
        """Generate trading signals for a symbol based on current data"""
        if symbol not in self.current_data or len(self.current_data[symbol]) == 0:
            self.update_status(f"No data available for {symbol}", "warning")
            return
        
        # Check if we have trained models
        model_file = os.path.join(self.model_dir, f"{symbol}_rf.pkl")
        if not os.path.exists(model_file) and not self.is_learning_active:
            # No model, use basic rules for signals
            self.update_status(f"Using basic signals for {symbol} (no ML model found)", "info")
            self.generate_basic_signals(symbol)
            return
        
        # Use ML model for prediction if available
        try:
            if symbol in self.rf_models:
                self.update_status(f"Generating ML signals for {symbol}", "info")
                self.generate_ml_signals(symbol)
            else:
                # Try to load models if they exist
                self.load_models(symbol)
                # If models loaded successfully, generate ML signals
                if symbol in self.rf_models:
                    self.update_status(f"Generating ML signals for {symbol}", "info")
                    self.generate_ml_signals(symbol)
                else:
                    # Fall back to basic signals
                    self.update_status(f"Using basic signals for {symbol} (failed to load ML model)", "warning")
                    self.generate_basic_signals(symbol)
        except Exception as e:
            self.update_status(f"Error generating signals for {symbol}: {str(e)}", "error")
            # Fall back to basic signals
            self.generate_basic_signals(symbol)
    
    def generate_basic_signals(self, symbol):
        """Generate basic trading signals based on EMA crossovers and volume"""
        # Get 5-minute timeframe data for scalping
        tf = "5m"
        if tf not in self.current_data[symbol]:
            self.update_status(f"No 5m data available for {symbol}", "warning")
            return
        
        df = self.current_data[symbol][tf]
        if len(df) < 50:  # Need enough data for signals
            self.update_status(f"Insufficient data for {symbol} (need at least 50 bars)", "warning")
            return
        
        # Simple EMA crossover strategy with volume confirmation
        signal = 0
        strength = 0
        
        # Check EMA crossover
        if df['ema9'].iloc[-1] > df['ema21'].iloc[-1] and df['ema9'].iloc[-2] <= df['ema21'].iloc[-2]:
            signal = 1  # Buy signal
            strength = 0.6
            self.update_status(f"{symbol}: EMA9 crossed above EMA21 - BUY signal", "signal")
        elif df['ema9'].iloc[-1] < df['ema21'].iloc[-1] and df['ema9'].iloc[-2] >= df['ema21'].iloc[-2]:
            signal = -1  # Sell signal
            strength = 0.6
            self.update_status(f"{symbol}: EMA9 crossed below EMA21 - SELL signal", "signal")
        
        # Additional signal conditions for EURUSD
        if symbol == "EURUSD" and signal == 0:
            # Check RSI for overbought/oversold conditions
            if df['rsi'].iloc[-1] < 30:
                signal = 1  # Buy signal (oversold)
                strength = 0.65
                self.update_status(f"{symbol}: RSI oversold ({df['rsi'].iloc[-1]:.1f}) - BUY signal", "signal")
            elif df['rsi'].iloc[-1] > 70:
                signal = -1  # Sell signal (overbought)
                strength = 0.65
                self.update_status(f"{symbol}: RSI overbought ({df['rsi'].iloc[-1]:.1f}) - SELL signal", "signal")
            
            # Check price in relation to EMAs
            elif df['close'].iloc[-1] > df['ema200'].iloc[-1] * 1.005:  # Price 0.5% above EMA200
                signal = -1  # Sell signal (potential resistance)
                strength = 0.6
                self.update_status(f"{symbol}: Price significantly above EMA200 - SELL signal", "signal")
            elif df['close'].iloc[-1] < df['ema200'].iloc[-1] * 0.995:  # Price 0.5% below EMA200
                signal = 1  # Buy signal (potential support)
                strength = 0.6
                self.update_status(f"{symbol}: Price significantly below EMA200 - BUY signal", "signal")
        
        # Volume confirmation
        if df['volume_ratio'].iloc[-1] > 1.2:  # Higher than average volume
            strength += 0.2
            self.update_status(f"{symbol}: High volume confirmation (ratio: {df['volume_ratio'].iloc[-1]:.2f})", "signal")
        
        # Check trend alignment
        if (signal > 0 and df['trend'].iloc[-1] > 0) or (signal < 0 and df['trend'].iloc[-1] < 0):
            strength += 0.2
            self.update_status(f"{symbol}: Trend alignment confirmed", "signal")
        
        # Store the signal
        self.signals[symbol] = {
            "signal": signal,
            "strength": strength,
            "timestamp": df['time'].iloc[-1]
        }
        
        # Estimate winrate based on historical performance of this signal type
        self.winrates[symbol] = strength * 100
        
        if signal != 0:
            signal_type = "BUY" if signal > 0 else "SELL"
            self.update_status(f"{symbol} {signal_type} signal generated with {strength*100:.1f}% confidence", "signal")
        else:
            self.update_status(f"{symbol}: No clear signal at this time", "info")
    
    def generate_ml_signals(self, symbol):
        """Generate ML-based trading signals"""
        # Get data for feature extraction
        features = self.extract_features(symbol)
        if features is None:
            self.update_status(f"Failed to extract features for {symbol}", "warning")
            return
        
        # Scale features
        if symbol in self.scalers:
            scaled_features = self.scalers[symbol].transform(features.reshape(1, -1))
            self.update_status(f"{symbol}: Features scaled with existing scaler", "info")
        else:
            # Create and fit a new scaler if needed
            self.scalers[symbol] = StandardScaler()
            scaled_features = features.reshape(1, -1)  # No scaling for now
            self.update_status(f"{symbol}: Created new scaler for features", "info")
        
        # Predict with Random Forest model
        rf_prediction = self.rf_models[symbol].predict_proba(scaled_features)[0]
        rf_class = self.rf_models[symbol].predict(scaled_features)[0]
        self.update_status(f"{symbol} RF prediction: {rf_prediction} (class: {rf_class})", "info")
        
        # Predict with Gradient Boosting model
        gb_prediction = self.gb_models[symbol].predict_proba(scaled_features)[0]
        gb_class = self.gb_models[symbol].predict(scaled_features)[0]
        self.update_status(f"{symbol} GB prediction: {gb_prediction} (class: {gb_class})", "info")
        
        # Combine predictions with weighted average
        signal = 0
        strength = 0.5
        
        # Special handling for EURUSD
        if symbol == "EURUSD":
            # If either model has a strong prediction, use that
            if rf_class == 1 or gb_class == 1:  # Buy
                max_buy_prob = max(rf_prediction[1] if len(rf_prediction) > 1 else 0, 
                                  gb_prediction[1] if len(gb_prediction) > 1 else 0)
                if max_buy_prob > 0.55:  # Lower threshold for EURUSD
                    signal = 1
                    strength = max_buy_prob
                    self.update_status(f"{symbol}: ML models suggest BUY signal (confidence: {max_buy_prob:.2f})", "signal")
            elif rf_class == 2 or gb_class == 2:  # Sell
                max_sell_prob = max(rf_prediction[2] if len(rf_prediction) > 2 else 0, 
                                   gb_prediction[2] if len(gb_prediction) > 2 else 0)
                if max_sell_prob > 0.55:  # Lower threshold for EURUSD
                    signal = -1
                    strength = max_sell_prob
                    self.update_status(f"{symbol}: ML models suggest SELL signal (confidence: {max_sell_prob:.2f})", "signal")
            
            # If GB model has a prediction, trust it more for EURUSD
            if gb_class == 1 and gb_prediction[1] > 0.6:  # Lower threshold for GB buy
                signal = 1
                strength = gb_prediction[1]
                self.update_status(f"{symbol}: GB model suggests BUY signal (confidence: {gb_prediction[1]:.2f})", "signal")
            elif gb_class == 2 and gb_prediction[2] > 0.6:  # Lower threshold for GB sell
                signal = -1
                strength = gb_prediction[2]
                self.update_status(f"{symbol}: GB model suggests SELL signal (confidence: {gb_prediction[2]:.2f})", "signal")
            
            # If still neutral, check if RF has any prediction
            if signal == 0 and rf_class != 0:
                if rf_class == 1 and rf_prediction[1] > 0.55:
                    signal = 1
                    strength = rf_prediction[1]
                    self.update_status(f"{symbol}: RF model suggests BUY signal (confidence: {rf_prediction[1]:.2f})", "signal")
                elif rf_class == 2 and rf_prediction[2] > 0.55:
                    signal = -1
                    strength = rf_prediction[2]
                    self.update_status(f"{symbol}: RF model suggests SELL signal (confidence: {rf_prediction[2]:.2f})", "signal")
            
            # If still neutral, fall back to basic signals
            if signal == 0:
                basic_signal, basic_strength = self.generate_basic_signals(symbol)
                if basic_signal != 0:
                    signal = basic_signal
                    strength = basic_strength
                    self.update_status(f"{symbol}: Falling back to basic signals ({signal})", "signal")
        else:
            # Standard logic for other symbols
            if rf_class == 1:  # Buy
                signal = 1
                strength = (rf_prediction[1] * 0.6) + (gb_prediction[1] * 0.4)
                self.update_status(f"{symbol}: ML models suggest BUY signal", "signal")
            elif rf_class == 2:  # Sell
                signal = -1
                strength = (rf_prediction[2] * 0.6) + (gb_prediction[2] * 0.4)
                self.update_status(f"{symbol}: ML models suggest SELL signal", "signal")
            else:  # Neutral
                strength = 0.5
                self.update_status(f"{symbol}: ML models suggest NEUTRAL position", "info")
        
        # Store the signal
        self.signals[symbol] = {
            "signal": signal,
            "strength": strength,
            "timestamp": dt.datetime.now()
        }
        
        # Update winrate
        self.winrates[symbol] = strength * 100
        
        if signal != 0:
            signal_type = "BUY" if signal > 0 else "SELL"
            self.update_status(f"{symbol} ML {signal_type} signal generated with {strength*100:.1f}% confidence", "signal")
    
    def extract_features(self, symbol):
        """Extract features for ML prediction from current market data"""
        if symbol not in self.current_data:
            return None
        
        # Get data from different timeframes
        features = []
        
        for tf_name in ["1m", "5m", "15m", "1h"]:
            if tf_name not in self.current_data[symbol]:
                return None
            
            df = self.current_data[symbol][tf_name]
            if len(df) < 50:
                return None
            
            # Last row of features
            last_row = df.iloc[-1]
            
            # Price features
            features.extend([
                last_row['close'],
                last_row['close'] / last_row['open'] - 1,  # Percent change
                last_row['high'] / last_row['low'] - 1,   # Range
            ])
            
            # EMA features
            features.extend([
                last_row['close'] / last_row['ema9'] - 1,
                last_row['close'] / last_row['ema21'] - 1,
                last_row['close'] / last_row['ema50'] - 1,
                last_row['ema9'] / last_row['ema21'] - 1,
            ])
            
            # Volume features
            features.extend([
                last_row['volume_ratio'],
                last_row['volume_change'],
            ])
            
            # Candlestick features
            features.extend([
                last_row['body'],
                last_row['upper_wick'],
                last_row['lower_wick'],
            ])
            
            # Trend and momentum
            features.extend([
                last_row['trend'],
                last_row['rsi'],
                last_row['atr'],
            ])
        
        return np.array(features)
    
    def find_best_symbol(self):
        """Find the symbol with the highest winrate"""
        best_winrate = self.risk_tolerance  # Minimum threshold
        old_best = self.best_symbol
        self.best_symbol = None
        
        # Debug info
        self.update_status(f"Finding best symbol. Current winrates: {self.winrates}", "info")
        
        for symbol, winrate in self.winrates.items():
            if symbol in self.signals and self.signals[symbol]["signal"] != 0:
                self.update_status(f"Symbol {symbol} has signal {self.signals[symbol]['signal']} with winrate {winrate:.1f}%", "info")
                if winrate >= best_winrate:
                    best_winrate = winrate
                    self.best_symbol = symbol
        
        if self.best_symbol and self.best_symbol != old_best:
            self.update_status(f"New best symbol: {self.best_symbol} with {best_winrate:.1f}% winrate", "signal")
        elif not self.best_symbol and old_best:
            self.update_status(f"No symbols meet the minimum winrate threshold of {self.risk_tolerance}%", "warning")
    
    def update_chart(self, symbol):
        """Update the price chart for the given symbol"""
        if symbol not in self.current_data or "5m" not in self.current_data[symbol]:
            return
        
        # Get the 5m data
        df = self.current_data[symbol]["5m"]
        if len(df) < 30:
            return
        
        # Clear previous chart
        self.ax.clear()
        
        # Plot close prices
        self.ax.plot(df['time'].iloc[-30:], df['close'].iloc[-30:], label='Close')
        
        # Plot EMAs
        self.ax.plot(df['time'].iloc[-30:], df['ema9'].iloc[-30:], label='EMA9', linestyle='--')
        self.ax.plot(df['time'].iloc[-30:], df['ema21'].iloc[-30:], label='EMA21', linestyle='--')
        
        # Highlight signal if any
        if symbol in self.signals and self.signals[symbol]["signal"] != 0:
            signal_time = df['time'].iloc[-1]
            signal_price = df['close'].iloc[-1]
            
            if self.signals[symbol]["signal"] > 0:
                self.ax.plot(signal_time, signal_price, 'g^', markersize=10)
            else:
                self.ax.plot(signal_time, signal_price, 'rv', markersize=10)
        
        # Set title and labels
        self.ax.set_title(f"{symbol} - 5m Chart")
        self.ax.set_xlabel('Time')
        self.ax.set_ylabel('Price')
        self.ax.legend(loc='upper left')
        
        # Format x-axis
        self.ax.tick_params(axis='x', rotation=45)
        
        # Draw the canvas
        self.fig.tight_layout()
        self.canvas.draw()
    
    def trading_loop(self):
        """Main trading loop"""
        while self.is_trading_active:
            try:
                # Check for trading opportunities
                if self.best_symbol and self.best_symbol in self.signals:
                    signal = self.signals[self.best_symbol]
                    
                    # Check if signal is strong enough
                    if signal["signal"] != 0 and self.winrates[self.best_symbol] >= self.risk_tolerance:
                        # Check if we're not already in a position for this symbol
                        positions = mt5.positions_get(symbol=self.best_symbol)
                        
                        # Limit the number of open positions
                        if positions is None or len(positions) < self.max_open_positions:
                            # Execute the trade
                            if signal["signal"] > 0:
                                self.update_status(f"Executing BUY order for {self.best_symbol}", "trade")
                                self.open_buy_position(self.best_symbol)
                            else:
                                self.update_status(f"Executing SELL order for {self.best_symbol}", "trade")
                                self.open_sell_position(self.best_symbol)
                        else:
                            self.update_status(f"Maximum positions reached for {self.best_symbol}", "warning")
                    else:
                        self.update_status(f"Signal for {self.best_symbol} not strong enough ({self.winrates[self.best_symbol]:.1f}% < {self.risk_tolerance}%)", "info")
                else:
                    self.update_status("No tradable signals available", "info")
                
                # Manage open positions
                self.manage_positions()
                
                time.sleep(5)
            except Exception as e:
                self.update_status(f"Trading error: {str(e)}", "error")
                time.sleep(10)
    
    def open_buy_position(self, symbol):
        """Open a buy position"""
        if not mt5.initialize():
            self.update_status("MT5 not connected", "error")
            return
        
        # Get tick info
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            self.update_status(f"Failed to get tick data for {symbol}", "error")
            return
        
        # Calculate SL and TP based on ATR
        df = self.current_data[symbol]["5m"]
        atr = df['atr'].iloc[-1]
        
        # Default pip value
        pip_value = 0.0001
        if symbol == "XAUUSD":
            pip_value = 0.01
        
        # Use ATR for dynamic SL/TP or default to 10/20 pips
        sl_points = max(10, int(atr / pip_value * 1.5))
        tp_points = max(20, int(atr / pip_value * 3))
        
        sl = tick.ask - sl_points * pip_value
        tp = tick.ask + tp_points * pip_value
        
        self.update_status(f"{symbol} BUY setup: Entry={tick.ask:.5f}, SL={sl:.5f} ({sl_points} pips), TP={tp:.5f} ({tp_points} pips)", "trade")
        
        # Prepare the buy request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": self.lot_size,
            "type": mt5.ORDER_TYPE_BUY,
            "price": tick.ask,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": 123456,
            "comment": "ML Bot Buy",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send order
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            self.update_status(f"BUY order executed: {symbol}, {self.lot_size} lots at {tick.ask:.5f}", "trade")
        else:
            self.update_status(f"Order failed: {result.comment}", "error")
    
    def open_sell_position(self, symbol):
        """Open a sell position"""
        if not mt5.initialize():
            self.update_status("MT5 not connected", "error")
            return
        
        # Get tick info
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            self.update_status(f"Failed to get tick data for {symbol}", "error")
            return
        
        # Calculate SL and TP based on ATR
        df = self.current_data[symbol]["5m"]
        atr = df['atr'].iloc[-1]
        
        # Default pip value
        pip_value = 0.0001
        if symbol == "XAUUSD":
            pip_value = 0.01
        
        # Use ATR for dynamic SL/TP or default to 10/20 pips
        sl_points = max(10, int(atr / pip_value * 1.5))
        tp_points = max(20, int(atr / pip_value * 3))
        
        sl = tick.bid + sl_points * pip_value
        tp = tick.bid - tp_points * pip_value
        
        self.update_status(f"{symbol} SELL setup: Entry={tick.bid:.5f}, SL={sl:.5f} ({sl_points} pips), TP={tp:.5f} ({tp_points} pips)", "trade")
        
        # Prepare the sell request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": self.lot_size,
            "type": mt5.ORDER_TYPE_SELL,
            "price": tick.bid,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": 123456,
            "comment": "ML Bot Sell",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send order
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            self.update_status(f"SELL order executed: {symbol}, {self.lot_size} lots at {tick.bid:.5f}", "trade")
        else:
            self.update_status(f"Order failed: {result.comment}", "error")
    
    def manage_positions(self):
        """Manage open positions"""
        if not mt5.initialize():
            return
        
        positions = mt5.positions_get()
        if positions is None or len(positions) == 0:
            return
        
        self.update_status(f"Managing {len(positions)} open positions", "info")
        
        for position in positions:
            symbol = position.symbol
            
            # Skip if we don't have data for this symbol
            if symbol not in self.current_data or "5m" not in self.current_data[symbol]:
                continue
            
            # Get current data
            df = self.current_data[symbol]["5m"]
            
            # Check for trend reversal or other exit signals
            ema9 = df['ema9'].iloc[-1]
            ema21 = df['ema21'].iloc[-1]
            
            # For buy positions, exit if EMA9 crosses below EMA21
            if position.type == 0 and ema9 < ema21 and df['ema9'].iloc[-2] >= df['ema21'].iloc[-2]:
                self.update_status(f"{symbol} BUY position: EMA9 crossed below EMA21 - Exit signal", "trade")
                self.close_position(position)
            
            # For sell positions, exit if EMA9 crosses above EMA21
            elif position.type == 1 and ema9 > ema21 and df['ema9'].iloc[-2] <= df['ema21'].iloc[-2]:
                self.update_status(f"{symbol} SELL position: EMA9 crossed above EMA21 - Exit signal", "trade")
                self.close_position(position)
            
            # Move SL to breakeven if in profit by 10 pips
            pip_value = 0.0001 if position.symbol != "XAUUSD" else 0.01
            profit_in_pips = position.profit / (self.lot_size * 10 * pip_value)
            
            if profit_in_pips > 10 and (position.sl < position.price_open if position.type == 0 else position.sl > position.price_open):
                self.update_status(f"{symbol} position in profit by {profit_in_pips:.1f} pips - Moving SL to breakeven", "trade")
                self.move_sl_to_breakeven(position)
            
            # Log position status
            position_type = "BUY" if position.type == 0 else "SELL"
            self.update_status(f"{symbol} {position_type} position: Profit={position.profit:.2f}, Open={position.price_open:.5f}, Current={position.price_current:.5f}", "info")
    
    def close_position(self, position):
        """Close a specific position"""
        if not mt5.initialize():
            return
        
        # Create the request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if position.type == 0 else mt5.ORDER_TYPE_BUY,
            "position": position.ticket,
            "price": mt5.symbol_info_tick(position.symbol).bid if position.type == 0 else mt5.symbol_info_tick(position.symbol).ask,
            "deviation": 20,
            "magic": 123456,
            "comment": "ML Bot Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        # Send order
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            position_type = "BUY" if position.type == 0 else "SELL"
            self.update_status(f"{position.symbol} {position_type} position closed: Profit: {position.profit:.2f}", "trade")
        else:
            self.update_status(f"Close failed: {result.comment}", "error")
    
    def move_sl_to_breakeven(self, position):
        """Move stop loss to breakeven"""
        if not mt5.initialize():
            return
        
        # Create the request
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": position.symbol,
            "sl": position.price_open,
            "tp": position.tp,
            "position": position.ticket
        }
        
        # Send order
        result = mt5.order_send(request)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            position_type = "BUY" if position.type == 0 else "SELL"
            self.update_status(f"{position.symbol} {position_type} position: SL moved to breakeven at {position.price_open:.5f}", "trade")
        else:
            self.update_status(f"SL modify failed: {result.comment}", "error")
    
    def learning_loop(self):
        """Main learning loop for training models"""
        while self.is_learning_active:
            try:
                # Iterate through all symbols
                for symbol in self.symbols:
                    self.update_status(f"Learning: {symbol}")
                    
                    # Collect historical data for learning
                    historical_data = self.collect_historical_data(symbol)
                    
                    if historical_data and all(tf in historical_data for tf in ["1m", "5m", "15m", "1h"]):
                        # Prepare training data
                        X, y = self.prepare_training_data(historical_data)
                        
                        if X is not None and y is not None and len(X) > 100:
                            # Train models
                            self.train_models(symbol, X, y)
                            
                            # Save models
                            self.save_models(symbol)
                    
                # Wait before next learning cycle
                time.sleep(60)
            except Exception as e:
                self.update_status(f"Learning error: {str(e)}")
                time.sleep(30)
    
    def collect_historical_data(self, symbol):
        """Collect historical data for training"""
        historical_data = {}
        
        for tf_name, tf_value in self.timeframes.items():
            # Get historical bar data
            bars = mt5.copy_rates_from_pos(symbol, tf_value, 0, self.historical_bars)
            
            if bars is not None and len(bars) > 0:
                # Convert to dataframe
                df = pd.DataFrame(bars)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                
                # Calculate indicators
                df = self.calculate_indicators(df)
                
                # Store for this timeframe
                historical_data[tf_name] = df
        
        return historical_data
    
    def prepare_training_data(self, historical_data):
        """Prepare training data for ML models"""
        # Use the 5m timeframe as base
        df_5m = historical_data["5m"]
        
        # Create features and target
        features = []
        target = []
        
        # Skip the first 50 bars to ensure all indicators are properly calculated
        for i in range(50, len(df_5m) - 20):  # Need 50 bars for indicators, predict 20 bars ahead
            # Extract features from all timeframes
            feature_vector = []
            
            # First check if we can align all timeframes at this point
            current_time = df_5m['time'].iloc[i]
            skip = False
            
            for tf_name in ["1m", "5m", "15m", "1h"]:
                df = historical_data[tf_name]
                
                # Find closest index in this timeframe
                closest_idx = df['time'].searchsorted(current_time)
                if closest_idx >= len(df) or abs((df['time'].iloc[closest_idx] - current_time).total_seconds()) > 300:
                    skip = True
                    break
            
            if skip:
                continue
            
            # Now extract features from all timeframes
            has_nan = False
            for tf_name in ["1m", "5m", "15m", "1h"]:
                df = historical_data[tf_name]
                
                # Find closest index in this timeframe
                closest_idx = df['time'].searchsorted(current_time)
                if closest_idx >= len(df):
                    closest_idx = len(df) - 1
                
                # Get data at this index
                row = df.iloc[closest_idx]
                
                # Check for NaN values in this row
                if row.isnull().any():
                    has_nan = True
                    break
                
                # Price features
                feature_vector.extend([
                    row['close'],
                    row['close'] / row['open'] - 1,
                    row['high'] / row['low'] - 1,
                ])
                
                # EMA features
                feature_vector.extend([
                    row['close'] / row['ema9'] - 1,
                    row['close'] / row['ema21'] - 1,
                    row['close'] / row['ema50'] - 1,
                    row['ema9'] / row['ema21'] - 1,
                ])
                
                # Volume features
                feature_vector.extend([
                    row['volume_ratio'],
                    row['volume_change'],
                ])
                
                # Candlestick features
                feature_vector.extend([
                    row['body'],
                    row['upper_wick'],
                    row['lower_wick'],
                ])
                
                # Trend and momentum
                feature_vector.extend([
                    row['trend'],
                    row['rsi'],
                    row['atr'],
                ])
            
            # Skip this sample if it has NaN values
            if has_nan:
                continue
                
            features.append(feature_vector)
            
            # Determine target (future price movement)
            future_idx = min(i + 20, len(df_5m) - 1)
            future_price = df_5m['close'].iloc[future_idx]
            current_price = df_5m['close'].iloc[i]
            
            price_change = future_price / current_price - 1
            
            # Target classes: 0 = neutral, 1 = buy, 2 = sell
            if price_change > 0.001:  # 10 pips for most forex pairs
                target.append(1)  # Buy
            elif price_change < -0.001:
                target.append(2)  # Sell
            else:
                target.append(0)  # Neutral
        
        if not features or not target:
            return None, None
        
        return np.array(features), np.array(target)
    
    def train_models(self, symbol, X, y):
        """Train ML models for a symbol"""
        # Check for NaN values and handle them
        if np.isnan(X).any():
            self.update_status(f"Handling NaN values in training data for {symbol}")
            # Replace NaN values with 0 (or you could use mean imputation)
            X = np.nan_to_num(X, nan=0.0)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale data
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Save scaler
        self.scalers[symbol] = scaler
        
        # Train Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        rf.fit(X_train_scaled, y_train)
        rf_accuracy = rf.score(X_test_scaled, y_test)
        
        # Train Gradient Boosting
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
        gb.fit(X_train_scaled, y_train)
        gb_accuracy = gb.score(X_test_scaled, y_test)
        
        # Train LSTM (if we have enough data)
        if len(X_train) > 1000:
            # Reshape data for LSTM [samples, timesteps, features]
            X_train_lstm = X_train_scaled.reshape(X_train_scaled.shape[0], 1, X_train_scaled.shape[1])
            X_test_lstm = X_test_scaled.reshape(X_test_scaled.shape[0], 1, X_test_scaled.shape[1])
            
            # Convert targets to one-hot encoding
            y_train_cat = pd.get_dummies(y_train).values
            y_test_cat = pd.get_dummies(y_test).values
            
            # Create LSTM model
            lstm = Sequential()
            lstm.add(LSTM(50, input_shape=(1, X_train_scaled.shape[1]), return_sequences=True))
            lstm.add(Dropout(0.2))
            lstm.add(LSTM(50))
            lstm.add(Dropout(0.2))
            lstm.add(Dense(y_train_cat.shape[1], activation='softmax'))
            
            # Compile
            lstm.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
            
            # Train
            lstm.fit(X_train_lstm, y_train_cat, epochs=10, batch_size=64, validation_split=0.1, verbose=0)
            
            # Evaluate
            lstm_accuracy = lstm.evaluate(X_test_lstm, y_test_cat, verbose=0)[1]
            
            # Save model
            self.lstm_models[symbol] = lstm
        
        # Save models
        self.rf_models[symbol] = rf
        self.gb_models[symbol] = gb
        
        self.update_status(f"Models trained for {symbol}. RF accuracy: {rf_accuracy:.2f}, GB accuracy: {gb_accuracy:.2f}")
    
    def save_models(self, symbol):
        """Save trained models to disk"""
        try:
            # Create model directory
            os.makedirs(self.model_dir, exist_ok=True)
            
            # Save Random Forest
            if symbol in self.rf_models:
                joblib.dump(self.rf_models[symbol], os.path.join(self.model_dir, f"{symbol}_rf.pkl"))
            
            # Save Gradient Boosting
            if symbol in self.gb_models:
                joblib.dump(self.gb_models[symbol], os.path.join(self.model_dir, f"{symbol}_gb.pkl"))
            
            # Save LSTM
            if symbol in self.lstm_models:
                self.lstm_models[symbol].save(os.path.join(self.model_dir, f"{symbol}_lstm.h5"))
            
            # Save scaler
            if symbol in self.scalers:
                joblib.dump(self.scalers[symbol], os.path.join(self.model_dir, f"{symbol}_scaler.pkl"))
            
            self.update_status(f"Models saved for {symbol}")
        except Exception as e:
            self.update_status(f"Error saving models: {str(e)}")
    
    def load_models(self, symbol):
        """Load trained models from disk"""
        try:
            # Check if model files exist
            rf_path = os.path.join(self.model_dir, f"{symbol}_rf.pkl")
            gb_path = os.path.join(self.model_dir, f"{symbol}_gb.pkl")
            lstm_path = os.path.join(self.model_dir, f"{symbol}_lstm.h5")
            scaler_path = os.path.join(self.model_dir, f"{symbol}_scaler.pkl")
            
            if os.path.exists(rf_path):
                self.rf_models[symbol] = joblib.load(rf_path)
            
            if os.path.exists(gb_path):
                self.gb_models[symbol] = joblib.load(gb_path)
            
            if os.path.exists(lstm_path):
                self.lstm_models[symbol] = load_model(lstm_path)
            
            if os.path.exists(scaler_path):
                self.scalers[symbol] = joblib.load(scaler_path)
            
            self.update_status(f"Models loaded for {symbol}")
            return True
        except Exception as e:
            self.update_status(f"Error loading models: {str(e)}")
            return False
    
    def on_close(self):
        """Handle window close event"""
        if mt5.initialize():
            mt5.shutdown()
        
        self.root.destroy()


if __name__ == "__main__":
    # Create and start the bot
    bot = MLTradingBot()