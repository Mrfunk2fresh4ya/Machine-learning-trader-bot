"""Tkinter front end. Runs only on the main thread; talks to the engine via queues."""
from __future__ import annotations

import dataclasses
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .config import BotConfig
from .engine import SignalState, TradingEngine

MAX_LOG_LINES = 2000


class App:
    def __init__(self, root: tk.Tk, engine: TradingEngine, cfg: BotConfig, config_path: str):
        self.root = root
        self.engine = engine
        self.cfg = cfg
        self.config_path = config_path
        self.account: Optional[dict] = None
        self.trading = False
        self.training = False
        self.charts: Dict[str, pd.DataFrame] = {}
        self.chart_symbol: Optional[str] = cfg.symbols[0] if cfg.symbols else None

        root.title("ML Trading Bot")
        root.geometry("1100x800")
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(200, self.poll)

    # ----------------------------------------------------------------- layout
    def _build(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        conn = ttk.LabelFrame(main, text="MetaTrader 5", padding=8)
        conn.pack(fill=tk.X)
        ttk.Label(conn, text="Terminal path (optional):").grid(row=0, column=0, sticky=tk.W)
        self.path_var = tk.StringVar(value=self.cfg.mt5_path)
        ttk.Entry(conn, textvariable=self.path_var, width=60).grid(row=0, column=1, padx=4)
        ttk.Button(conn, text="Browse", command=self.browse).grid(row=0, column=2, padx=4)
        ttk.Button(conn, text="Connect", command=self.connect).grid(row=0, column=3, padx=4)
        self.account_var = tk.StringVar(value="Not connected")
        self.account_label = tk.Label(conn, textvariable=self.account_var, font=("Segoe UI", 10, "bold"))
        self.account_label.grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(6, 0))

        ctrl = ttk.LabelFrame(main, text="Trading", padding=8)
        ctrl.pack(fill=tk.X, pady=6)
        ttk.Label(ctrl, text="Lots/contracts:").grid(row=0, column=0)
        self.lot_var = tk.DoubleVar(value=self.cfg.lot_size)
        lot_box = ttk.Spinbox(ctrl, from_=0.01, to=100, increment=0.01, textvariable=self.lot_var, width=8,
                              command=self.push_settings)
        lot_box.grid(row=0, column=1, padx=4)
        lot_box.bind("<Return>", lambda _e: self.push_settings())
        lot_box.bind("<FocusOut>", lambda _e: self.push_settings())
        self.paper_var = tk.BooleanVar(value=self.cfg.paper_mode)
        ttk.Checkbutton(ctrl, text="Paper mode (log trades, send nothing)", variable=self.paper_var,
                        command=self.push_settings).grid(row=0, column=2, padx=10)
        self.trade_btn = ttk.Button(ctrl, text="Start auto-trading", command=self.toggle_trading, state=tk.DISABLED)
        self.trade_btn.grid(row=0, column=3, padx=4)
        self.train_btn = ttk.Button(ctrl, text="Train models", command=self.train, state=tk.DISABLED)
        self.train_btn.grid(row=0, column=4, padx=4)
        self.close_profit_btn = ttk.Button(ctrl, text="Close bot's profitable", state=tk.DISABLED,
                                           command=lambda: self.confirm_close(True))
        self.close_profit_btn.grid(row=0, column=5, padx=4)
        self.close_all_btn = ttk.Button(ctrl, text="Close all bot positions", state=tk.DISABLED,
                                        command=lambda: self.confirm_close(False))
        self.close_all_btn.grid(row=0, column=6, padx=4)

        mid = ttk.Frame(main)
        mid.pack(fill=tk.BOTH, expand=True)
        sig = ttk.LabelFrame(mid, text="Signals (last closed bar)", padding=6)
        sig.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        cols = ("contract", "signal", "prob", "validated", "source", "tradable", "bar", "note")
        self.tree = ttk.Treeview(sig, columns=cols, show="tree headings", height=8)
        self.tree.heading("#0", text="Symbol")
        self.tree.column("#0", width=80)
        for c, title, w in zip(cols, ["Trades", "Signal", "Prob.", "Validated win %", "Source", "Tradable", "Bar (UTC)", "Note"],
                               [75, 55, 50, 100, 55, 60, 110, 220]):
            self.tree.heading(c, text=title)
            self.tree.column(c, width=w, anchor=tk.W)
        for s in self.cfg.symbols:
            self.tree.insert("", tk.END, iid=s, text=s, values=("", "...", "", "", "", "", "", ""))
        self.tree.tag_configure("buy", foreground="#0a7d2c")
        self.tree.tag_configure("sell", foreground="#b3261e")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        self.tree.pack(fill=tk.BOTH, expand=True)

        chart = ttk.LabelFrame(mid, text="Chart", padding=6)
        chart.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(6, 0))
        self.fig = Figure(figsize=(6, 3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        logf = ttk.LabelFrame(main, text="Log", padding=6)
        logf.pack(fill=tk.BOTH, expand=True, pady=6)
        sb = ttk.Scrollbar(logf)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text = tk.Text(logf, height=12, yscrollcommand=sb.set, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        sb.config(command=self.log_text.yview)
        for tag, color in {"info": "black", "signal": "#1a57c4", "trade": "#0a7d2c",
                           "error": "#b3261e", "warning": "#b26a00"}.items():
            self.log_text.tag_configure(tag, foreground=color)

    # ---------------------------------------------------------------- actions
    def browse(self) -> None:
        path = filedialog.askopenfilename(title="Select terminal64.exe", filetypes=[("Executable", "*.exe")])
        if path:
            self.path_var.set(path)

    def connect(self) -> None:
        path = self.path_var.get().strip()
        if path != self.cfg.mt5_path:
            self.cfg.mt5_path = path
            self.save_config()
        self.engine.submit("connect", path)

    def push_settings(self) -> None:
        try:
            lot = float(self.lot_var.get())
        except (tk.TclError, ValueError):
            self.lot_var.set(self.cfg.lot_size)
            return
        if lot == self.cfg.lot_size and bool(self.paper_var.get()) == self.cfg.paper_mode:
            return
        paper = bool(self.paper_var.get())
        if not paper and self.trading and not self.confirm_live():
            self.paper_var.set(True)
            paper = True
        self.cfg.lot_size, self.cfg.paper_mode = lot, paper
        self.engine.submit("update_config", {"lot_size": lot, "paper_mode": paper})
        self.save_config()

    def confirm_live(self) -> bool:
        acct = self.account or {}
        real = not acct.get("is_demo", False)
        text = (
            f"Send REAL orders to account {acct.get('login', '?')} on {acct.get('server', '?')}?\n\n"
            f"Lot size {self.lot_var.get()}, up to {self.cfg.max_total_positions} positions at once."
        )
        if real:
            text = "THIS IS A REAL-MONEY ACCOUNT.\n\n" + text
        return messagebox.askyesno("Live trading", text, icon="warning", default="no")

    def toggle_trading(self) -> None:
        if not self.trading and not self.paper_var.get() and not self.confirm_live():
            return
        self.push_settings()
        self.engine.submit("set_trading", not self.trading)

    def train(self) -> None:
        self.training = True
        self.train_btn.config(state=tk.DISABLED, text="Training...")
        self.engine.submit("train", list(self.cfg.symbols))

    def confirm_close(self, only_profitable: bool) -> None:
        what = "all profitable bot positions" if only_profitable else "ALL bot positions"
        if messagebox.askyesno("Close positions", f"Close {what} now? Manual trades are not touched.", default="no"):
            self.engine.submit("close_profitable" if only_profitable else "close_all")

    def on_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if sel:
            self.chart_symbol = sel[0]
            self.draw_chart()

    def save_config(self) -> None:
        try:
            self.cfg.save(self.config_path)
        except OSError as exc:
            self.write_log("warning", f"Could not save config: {exc}")

    def on_close(self) -> None:
        self.engine.stop()
        self.root.destroy()

    # ------------------------------------------------------------ event pump
    def poll(self) -> None:
        for _ in range(500):
            try:
                event = self.engine.events.get_nowait()
            except queue.Empty:
                break
            self.handle_event(event)
        self.root.after(200, self.poll)

    def handle_event(self, event: tuple) -> None:
        kind = event[0]
        if kind == "log":
            if event[1] != "debug":
                self.write_log(event[1], event[2])
        elif kind == "account":
            self.account = event[1]
            demo = event[1]["is_demo"]
            self.account_var.set(
                f"{event[1]['server']} #{event[1]['login']}  {event[1]['balance']:.2f} {event[1]['currency']}  "
                + ("DEMO" if demo else "REAL MONEY")
            )
            self.account_label.config(fg="#0a7d2c" if demo else "#b3261e")
            for b in (self.trade_btn, self.close_profit_btn, self.close_all_btn):
                b.config(state=tk.NORMAL)
            if not self.training:
                self.train_btn.config(state=tk.NORMAL)
        elif kind == "trained":
            self.training = False
            self.train_btn.config(state=tk.NORMAL, text="Train models")
        elif kind == "config":
            self.cfg.lot_size = event[1]["lot_size"]
            self.cfg.paper_mode = event[1]["paper_mode"]
            self.lot_var.set(self.cfg.lot_size)
            self.paper_var.set(self.cfg.paper_mode)
        elif kind == "trading":
            self.trading = event[1]
            self.trade_btn.config(text="Stop auto-trading" if self.trading else "Start auto-trading")
        elif kind == "signal":
            self.show_signal(event[1])
        elif kind == "chart":
            self.charts[event[1]] = event[2]
            if event[1] == self.chart_symbol:
                self.draw_chart()

    def show_signal(self, s: SignalState) -> None:
        if not self.tree.exists(s.symbol):
            return
        name = {1: "BUY", -1: "SELL", 0: "-"}[s.side]
        self.tree.item(
            s.symbol,
            values=(
                s.contract,
                name,
                f"{s.confidence:.2f}" if s.confidence is not None else "",
                f"{s.validated_winrate:.0%}" if s.validated_winrate is not None else "",
                s.source,
                "yes" if s.tradable and s.side else "",
                str(s.bar_time)[:16] if s.bar_time is not None else "",
                s.note,
            ),
            tags=("buy",) if s.side == 1 else ("sell",) if s.side == -1 else (),
        )

    def draw_chart(self) -> None:
        df = self.charts.get(self.chart_symbol or "")
        self.ax.clear()
        if df is not None and len(df):
            self.ax.plot(df["time"], df["close"], label="Close", linewidth=1.2)
            self.ax.plot(df["time"], df["ema9"], label="EMA9", linestyle="--", linewidth=0.9)
            self.ax.plot(df["time"], df["ema21"], label="EMA21", linestyle="--", linewidth=0.9)
            self.ax.legend(loc="upper left", fontsize=8)
            self.ax.set_title(f"{self.chart_symbol} {self.cfg.base_timeframe}", fontsize=10)
            self.ax.tick_params(axis="x", rotation=30, labelsize=7)
            self.ax.tick_params(axis="y", labelsize=7)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def write_log(self, level: str, message: str) -> None:
        stamp = pd.Timestamp.now().strftime("%H:%M:%S")
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{stamp}] {message}\n", level)
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > MAX_LOG_LINES:
            self.log_text.delete("1.0", f"{lines - MAX_LOG_LINES}.0")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)


def run_gui(cfg: BotConfig, engine: TradingEngine, config_path: str) -> None:
    root = tk.Tk()
    # The GUI keeps its own copy; the engine only changes settings via commands.
    App(root, engine, dataclasses.replace(cfg), config_path)
    engine.start()
    root.mainloop()
