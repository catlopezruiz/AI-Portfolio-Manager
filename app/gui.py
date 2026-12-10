"""Tkinter desktop interface for the complete stock-trader pipeline."""

from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app.pipeline import export_results, parse_hidden_layers, run_full_pipeline
from prediction.stock_features import PROJECT_DIR

GREEN = "#005030"
DEEP_GREEN = "#003A23"
GOLD = "#FFB81C"
TEAL = "#00838A"
CARD = "#F7F5F1"
BORDER = "#D8D3C9"
INK = "#1A1A16"
MUTED = "#5E685F"
WINDOW_BG = "#E9EEE9"
ROW_ALT = "#F1F6F2"


def _enable_high_dpi():
    """Make Tk and screen captures use native pixels on Windows."""
    if sys.platform != "win32":
        return
    try:
        # Per-monitor V2 awareness on current Windows versions.
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass


_enable_high_dpi()


def _format_value(column, value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    if isinstance(value, (list, tuple)):
        return "; ".join(map(str, value))
    if isinstance(value, (bool, np.bool_)):
        return "Yes" if value else "No"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        lower = column.lower()
        if "accuracy" in lower or "allocation_percent" in lower:
            return f"{float(value):.2%}" if "accuracy" in lower else f"{float(value):.2f}%"
        if column in {"Predicted_Return", "Average_Predicted_Return"}:
            return f"{float(value):+.2%}"
        if any(word in lower for word in ["price", "cost", "cash", "fee", "budget", "gross", "spent"]):
            return f"${float(value):,.2f}"
        if any(word in lower for word in ["score", "sentiment", "r2"]):
            return f"{float(value):+.3f}"
        return f"{float(value):.6f}"
    return str(value)


class DataFrameTable(ttk.Frame):
    def __init__(self, parent, height=12):
        super().__init__(parent)
        self.tree = ttk.Treeview(self, show="headings", height=height)
        x_scroll = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        y_scroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        self.tree.tag_configure("even", background="#FFFFFF")
        self.tree.tag_configure("odd", background=ROW_ALT)
        self.tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def set_frame(self, frame: pd.DataFrame, columns=None):
        frame = frame.copy()
        if columns is not None:
            columns = [column for column in columns if column in frame.columns]
            frame = frame[columns]
        columns = list(frame.columns)
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = columns

        for column in columns:
            self.tree.heading(column, text=column.replace("_", " "))
            sample = [len(column)] + [
                len(_format_value(column, value))
                for value in frame[column].head(30)
            ]
            width = min(420, max(105, max(sample, default=10) * 9 + 24))
            anchor = "e" if pd.api.types.is_numeric_dtype(frame[column]) else "w"
            self.tree.column(column, width=width, minwidth=80, anchor=anchor)

        for row_number, (_, row) in enumerate(frame.iterrows()):
            self.tree.insert(
                "",
                "end",
                values=[_format_value(column, row[column]) for column in columns],
                tags=("even" if row_number % 2 == 0 else "odd",),
            )


class PortfolioManagerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Portfolio Manager — CS 4200 Stock Trader")
        self.root.configure(background=WINDOW_BG)
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = min(2400, max(1500, int(screen_width * 0.94)))
        window_height = min(1320, max(900, int(screen_height * 0.90)))
        position_x = max(0, (screen_width - window_width) // 2)
        position_y = max(0, (screen_height - window_height) // 3)
        self.root.geometry(
            f"{window_width}x{window_height}+{position_x}+{position_y}"
        )
        self.root.minsize(1400, 820)
        self.results = None
        self.running = False
        self.training_epochs = []
        self.training_losses = []
        self.validation_losses = []

        self._configure_style()
        self._build_header()
        self._build_layout()

    def _configure_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background="white")
        style.configure(
            "Card.TFrame", background=CARD, relief="solid", borderwidth=1
        )
        style.configure(
            "Header.TLabel",
            background=GREEN,
            foreground="white",
            font=("Segoe UI", 23, "bold"),
        )
        style.configure(
            "SubHeader.TLabel",
            background=GREEN,
            foreground="#D4E2D9",
            font=("Segoe UI", 11),
        )
        style.configure(
            "Title.TLabel",
            background="white",
            foreground=GREEN,
            font=("Segoe UI", 14, "bold"),
        )
        style.configure(
            "Section.TLabel",
            background=CARD,
            foreground=TEAL,
            font=("Segoe UI", 10, "bold"),
        )
        style.configure("TLabel", font=("Segoe UI", 10))
        style.configure("TEntry", padding=(7, 6), font=("Segoe UI", 10))
        style.configure("TButton", padding=(11, 8), font=("Segoe UI", 10))
        style.configure("TCheckbutton", font=("Segoe UI", 10), background=CARD)
        style.configure(
            "Primary.TButton",
            background=GREEN,
            foreground="white",
            font=("Segoe UI", 11, "bold"),
            padding=(12, 11),
        )
        style.map(
            "Primary.TButton",
            background=[("active", DEEP_GREEN), ("disabled", "#9BA9A1")],
        )
        style.configure(
            "Treeview",
            rowheight=34,
            font=("Segoe UI", 10),
            background="white",
            fieldbackground="white",
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
        )
        style.configure(
            "Treeview.Heading",
            foreground=TEAL,
            background="#E9EEE9",
            font=("Segoe UI", 10, "bold"),
            padding=(8, 8),
        )
        style.map("Treeview.Heading", background=[("active", "#DCE7DE")])
        style.configure(
            "TNotebook", background=WINDOW_BG, borderwidth=0, tabmargins=(0, 0, 0, 0)
        )
        style.configure(
            "TNotebook.Tab",
            padding=(16, 10),
            font=("Segoe UI", 10, "bold"),
            background="#DDE4DE",
            foreground="#38423B",
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "white"), ("active", "#EEF3EF")],
            foreground=[("selected", GREEN)],
        )

    def _build_header(self):
        band = tk.Frame(self.root, bg=GREEN, height=112)
        band.pack(fill="x")
        band.pack_propagate(False)

        title_block = tk.Frame(band, bg=GREEN)
        title_block.pack(side="left", fill="y", padx=28, pady=(9, 7))
        tk.Label(
            title_block,
            text="AI Portfolio Manager",
            bg=GREEN,
            fg="white",
            font=("Segoe UI", 23, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text=(
                "Expected returns  •  LLM news sentiment  •  equal-dollar "
                "portfolio  •  minimum-fee trade plan"
            ),
            bg=GREEN,
            fg="#D4E2D9",
            font=("Segoe UI", 11),
        ).pack(anchor="w", pady=(3, 0))

        badges = tk.Frame(band, bg=GREEN)
        badges.pack(side="right", padx=28, pady=27)
        for text in ["OFFLINE READY", "LEAKAGE SAFE", "WHOLE SHARES"]:
            tk.Label(
                badges,
                text=text,
                bg=DEEP_GREEN,
                fg=GOLD,
                font=("Segoe UI", 9, "bold"),
                padx=12,
                pady=7,
            ).pack(side="left", padx=4)

    def _build_layout(self):
        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=10)

        controls_outer = ttk.Frame(body, style="Card.TFrame", width=400)
        results_outer = ttk.Frame(body)
        body.add(controls_outer, weight=0)
        body.add(results_outer, weight=1)
        self.root.after_idle(lambda: body.sashpos(0, 400))

        self._build_controls(controls_outer)
        self._build_results(results_outer)

    def _build_controls(self, parent):
        canvas = tk.Canvas(parent, bg=CARD, highlightthickness=0, width=390)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        controls = ttk.Frame(canvas, style="Card.TFrame")
        controls.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        window = canvas.create_window((0, 0), window=controls, anchor="nw", width=380)
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        ttk.Label(controls, text="RUN SETTINGS", style="Section.TLabel").pack(anchor="w", padx=14, pady=(14, 8))

        self.price_var = tk.StringVar(value=str(Path("data") / "stock_history.csv"))
        self.news_var = tk.StringVar(value=str(Path("data") / "news_headlines.csv"))
        self.validation_var = tk.StringVar(value="2025-01-01")
        self.test_var = tk.StringVar(value="2026-01-01")
        self.layers_var = tk.StringVar(value="32,16")
        self.learning_rate_var = tk.StringVar(value="0.001")
        self.epochs_var = tk.StringVar(value="100")
        self.patience_var = tk.StringVar(value="15")
        self.sentiment_weight_var = tk.StringVar(value="0.20")
        self.top_n_var = tk.StringVar(value="4")
        self.cash_var = tk.StringVar(value="25000")
        self.fee_var = tk.StringVar(value="5.00")
        self.llm_var = tk.BooleanVar(value=False)

        self._file_control(controls, "Price history CSV", self.price_var)
        self._file_control(controls, "News/headline CSV", self.news_var)
        self._entry_control(controls, "Validation start", self.validation_var)
        self._entry_control(controls, "Test start", self.test_var)
        self._entry_control(controls, "Hidden layers", self.layers_var, "Comma-separated, e.g. 32,16")
        self._entry_control(controls, "Learning rate", self.learning_rate_var)
        self._entry_control(controls, "Maximum epochs", self.epochs_var)
        self._entry_control(controls, "Early-stop patience", self.patience_var)
        self._entry_control(controls, "Sentiment weight (0–1)", self.sentiment_weight_var)
        self._entry_control(controls, "Number of stocks", self.top_n_var)
        self._entry_control(controls, "Available cash", self.cash_var)
        self._entry_control(controls, "Fee per trade", self.fee_var)

        ttk.Checkbutton(
            controls,
            text="Use LLM (falls back safely if unavailable)",
            variable=self.llm_var,
        ).pack(anchor="w", padx=14, pady=(7, 12))

        self.run_button = ttk.Button(
            controls, text="Run Complete Pipeline", style="Primary.TButton", command=self.run
        )
        self.run_button.pack(fill="x", padx=14, pady=(2, 7))
        self.export_button = ttk.Button(
            controls, text="Export Current Results", command=self.export, state="disabled"
        )
        self.export_button.pack(fill="x", padx=14, pady=3)

        self.progress = ttk.Progressbar(controls, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=14, pady=(14, 4))
        self.status_var = tk.StringVar(value="Ready. LLM is off by default for safe offline runs.")
        tk.Label(
            controls,
            textvariable=self.status_var,
            bg=CARD,
            fg=MUTED,
            justify="left",
            wraplength=350,
            font=("Segoe UI", 10),
        ).pack(fill="x", padx=14, pady=(2, 14))

    def _entry_control(self, parent, label, variable, help_text=None):
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(fill="x", padx=14, pady=3)
        ttk.Label(frame, text=label, style="Section.TLabel").pack(anchor="w")
        ttk.Entry(frame, textvariable=variable).pack(fill="x", pady=(2, 0))
        if help_text:
            tk.Label(frame, text=help_text, bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")

    def _file_control(self, parent, label, variable):
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(fill="x", padx=14, pady=3)
        ttk.Label(frame, text=label, style="Section.TLabel").pack(anchor="w")
        row = ttk.Frame(frame, style="Card.TFrame")
        row.pack(fill="x", pady=(2, 0))
        ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True)
        ttk.Button(
            row,
            text="Browse",
            command=lambda: self._browse_csv(variable),
        ).pack(side="left", padx=(5, 0))

    def _browse_csv(self, variable):
        path = filedialog.askopenfilename(
            title="Select CSV file", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if path:
            variable.set(path)

    def _build_results(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill="both", expand=True, padx=2, pady=2)
        self.tabs = {}

        self.overview_text = self._text_tab("Overview")
        training_tab = self._new_tab("Training Loss")
        self._build_training_tab(training_tab)

        comparison_tab = self._new_tab("Model Comparison")
        self.comparison_table = DataFrameTable(comparison_tab)
        self.comparison_table.pack(fill="both", expand=True, padx=8, pady=8)

        prediction_tab = self._new_tab("Predictions + Sentiment")
        formula = (
            "Final score = (1 − weight) × normalized return score + weight × sentiment. "
            "Rank change compares this with sentiment zeroed out."
        )
        tk.Label(prediction_tab, text=formula, bg="white", fg=MUTED, anchor="w").pack(fill="x", padx=9, pady=(8, 2))
        self.prediction_table = DataFrameTable(prediction_tab, height=13)
        self.prediction_table.pack(fill="both", expand=True, padx=8, pady=4)
        ttk.Label(prediction_tab, text="Required sentiment ablation", style="Title.TLabel").pack(anchor="w", padx=9, pady=(7, 0))
        self.ablation_table = DataFrameTable(prediction_tab, height=3)
        self.ablation_table.pack(fill="x", padx=8, pady=(3, 8))

        portfolio_tab = self._new_tab("Goal Portfolio")
        self.portfolio_summary_var = tk.StringVar(value="Run the pipeline to create a portfolio.")
        tk.Label(portfolio_tab, textvariable=self.portfolio_summary_var, bg="white", fg=MUTED, anchor="w").pack(fill="x", padx=9, pady=(8, 2))
        self.portfolio_table = DataFrameTable(portfolio_tab)
        self.portfolio_table.pack(fill="both", expand=True, padx=8, pady=8)

        trades_tab = self._new_tab("Trade Plan")
        self.trade_summary_var = tk.StringVar(value="Run the pipeline to plan trades.")
        tk.Label(trades_tab, textvariable=self.trade_summary_var, bg="white", fg=MUTED, anchor="w").pack(fill="x", padx=9, pady=(8, 2))
        self.trade_table = DataFrameTable(trades_tab)
        self.trade_table.pack(fill="both", expand=True, padx=8, pady=8)

        explanation_tab = self._new_tab("Explanation")
        self._build_explanation_tab(explanation_tab)
        self.log_text = self._text_tab("Run Log")

    def _new_tab(self, name):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=name)
        self.tabs[name] = frame
        return frame

    def _text_tab(self, name):
        frame = self._new_tab(name)
        text = ScrolledText(
            frame,
            wrap="word",
            font=("Cascadia Mono", 11),
            bg="white",
            fg=INK,
            relief="flat",
            padx=14,
            pady=12,
        )
        text.pack(fill="both", expand=True, padx=8, pady=8)
        text.configure(state="disabled")
        return text

    def _build_training_tab(self, parent):
        self.training_summary_var = tk.StringVar(value="Loss curves will update while the ANN trains.")
        tk.Label(parent, textvariable=self.training_summary_var, bg="white", fg=MUTED, anchor="w").pack(fill="x", padx=9, pady=(8, 0))
        self.figure = Figure(figsize=(11, 6.5), dpi=120, facecolor="white")
        self.axis = self.figure.add_subplot(111)
        self.axis.set_title("Training and validation MSE", fontsize=16, pad=18)
        self.axis.set_xlabel("Epoch", fontsize=12)
        self.axis.set_ylabel("Mean squared error", fontsize=12)
        self.axis.tick_params(labelsize=10)
        self.axis.grid(True, alpha=0.22, linewidth=0.9)
        (self.train_line,) = self.axis.plot(
            [], [], label="Training loss", color=GREEN, linewidth=2.6
        )
        (self.val_line,) = self.axis.plot(
            [], [], label="Validation loss", color=TEAL, linewidth=2.6
        )
        self.axis.legend(fontsize=11, frameon=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    def _build_explanation_tab(self, parent):
        self.explanation_status_var = tk.StringVar(value="Run the pipeline to generate an explanation.")
        tk.Label(parent, textvariable=self.explanation_status_var, bg="white", fg=MUTED, anchor="w").pack(fill="x", padx=9, pady=(8, 3))
        pane = ttk.Panedwindow(parent, orient="horizontal")
        pane.pack(fill="both", expand=True, padx=8, pady=8)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=1)
        pane.add(right, weight=1)
        ttk.Label(left, text="Raw prompt supplied to the LLM", style="Title.TLabel").pack(anchor="w")
        self.prompt_text = ScrolledText(
            left,
            wrap="word",
            font=("Cascadia Mono", 10),
            bg="#FAFCFA",
            fg=INK,
            padx=12,
            pady=10,
        )
        self.prompt_text.pack(fill="both", expand=True, pady=(5, 0))
        ttk.Label(right, text="Written plan", style="Title.TLabel").pack(anchor="w")
        self.explanation_text = ScrolledText(
            right,
            wrap="word",
            font=("Segoe UI", 12),
            bg="#FAFCFA",
            fg=INK,
            padx=14,
            pady=10,
            spacing1=2,
            spacing3=6,
        )
        self.explanation_text.pack(fill="both", expand=True, pady=(5, 0))

    def _settings(self):
        price = Path(self.price_var.get().strip())
        news = Path(self.news_var.get().strip())
        if not price.is_absolute():
            price = PROJECT_DIR / price
        if not news.is_absolute():
            news = PROJECT_DIR / news
        if not price.is_file():
            raise ValueError(f"Price history does not exist: {price}")
        if not news.is_file():
            raise ValueError(f"News source does not exist: {news}")
        return {
            "price_path": price,
            "news_path": news,
            "validation_start": self.validation_var.get().strip(),
            "test_start": self.test_var.get().strip(),
            "hidden_layers": parse_hidden_layers(self.layers_var.get()),
            "learning_rate": float(self.learning_rate_var.get()),
            "epochs": int(self.epochs_var.get()),
            "patience": int(self.patience_var.get()),
            "sentiment_weight": float(self.sentiment_weight_var.get()),
            "top_n": int(self.top_n_var.get()),
            "cash": float(self.cash_var.get()),
            "fee": float(self.fee_var.get()),
            "use_llm": self.llm_var.get(),
        }

    def run(self):
        if self.running:
            return
        try:
            settings = self._settings()
        except Exception as error:  # noqa: BLE001 - GUI error boundary
            messagebox.showerror("Invalid settings", str(error), parent=self.root)
            return

        self.running = True
        self.results = None
        self.training_epochs.clear()
        self.training_losses.clear()
        self.validation_losses.clear()
        self._update_loss_plot()
        self._set_text(self.log_text, "")
        self.progress["value"] = 0
        self.status_var.set("Starting pipeline...")
        self.run_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self._log("Pipeline started.")

        thread = threading.Thread(target=self._worker, args=(settings,), daemon=True)
        thread.start()

    def _worker(self, settings):
        try:
            max_epochs = settings["epochs"]

            def training_callback(epoch, train_loss, val_loss):
                self.root.after(0, self._on_epoch, epoch, train_loss, val_loss, max_epochs)

            def sentiment_callback(index, total, result):
                message = f"Sentiment {index}/{total}: {result['Ticker']} ({result['Sentiment_Mode']})"
                progress = 48 + (index / max(total, 1)) * 19
                self.root.after(0, self._set_progress, progress, message)

            def stage_callback(stage, message, progress):
                self.root.after(0, self._set_progress, progress * 100, message)
                self.root.after(0, self._log, f"{stage.title()}: {message}")

            results = run_full_pipeline(
                **settings,
                training_callback=training_callback,
                sentiment_callback=sentiment_callback,
                stage_callback=stage_callback,
                verbose=False,
            )
            self.root.after(0, self._complete, results)
        except Exception as error:  # noqa: BLE001 - GUI error boundary
            details = traceback.format_exc()
            self.root.after(0, self._failed, error, details)

    def _on_epoch(self, epoch, train_loss, val_loss, max_epochs):
        self.training_epochs.append(epoch)
        self.training_losses.append(train_loss)
        self.validation_losses.append(val_loss)
        self._update_loss_plot()
        progress = 5 + (epoch / max(max_epochs, 1)) * 40
        self._set_progress(progress, f"Training ANN: epoch {epoch}/{max_epochs}")

    def _update_loss_plot(self):
        self.train_line.set_data(self.training_epochs, self.training_losses)
        self.val_line.set_data(self.training_epochs, self.validation_losses)
        if self.training_epochs:
            self.axis.relim()
            self.axis.autoscale_view()
        self.canvas.draw_idle()

    def _set_progress(self, value, message):
        self.progress["value"] = max(0, min(100, value))
        self.status_var.set(message)

    def _complete(self, results):
        self.results = results
        self.running = False
        self.progress["value"] = 100
        self.status_var.set("Complete. Review each result tab or export the run.")
        self.run_button.configure(state="normal")
        self.export_button.configure(state="normal")
        self._populate_results(results)
        self._log("Pipeline completed successfully.")

    def _failed(self, error, details):
        self.running = False
        self.run_button.configure(state="normal")
        self.status_var.set(f"Failed: {error}")
        self._log(details)
        messagebox.showerror("Pipeline failed", str(error), parent=self.root)

    def _populate_results(self, results):
        prediction = results["prediction"]
        price = prediction["price_summary"]
        news = results["sentiment"]["news_summary"]
        prepared = prediction["prepared_data"]
        explanation = results["explanation"]

        overview = [
            "COMPLETED END-TO-END RUN",
            "=" * 78,
            f"Decision date: {pd.Timestamp(results['decision_date']).date()}",
            f"LLM requested: {results['settings']['use_llm']}",
            f"LLM available/used for scoring: {results['sentiment']['llm_used']}",
            "",
            "PRICE HISTORY",
            f"Rows: {price['rows']:,} | Symbols: {price['stocks']} | Range: {price['start'].date()} to {price['end'].date()}",
            "",
            "NEWS SOURCE",
            f"Headlines: {news['total_headlines']:,} | Symbols: {news['stocks']} | Range: {news['start']} to {news['end']}",
            "",
            "CHRONOLOGICAL SPLITS WITH 20-TRADING-DAY EMBARGO",
            prepared["split_summary"].to_string(index=False),
            "",
            "TRAINING-ONLY NORMALIZATION",
            prepared["normalization_summary"].to_string(index=False),
            "",
            "SENTIMENT FORMULA",
            "Final_Score = (1 - weight) * Return_Score + weight * Sentiment_Score",
            f"Weight used: {results['settings']['sentiment_weight']:.2f}",
            "Return_Score is min-max scaled to [-1, 1] across current candidates.",
            "",
            "NEWS COUNTS BY SYMBOL",
            news["per_stock"].to_string(index=False),
        ]
        self._set_text(self.overview_text, "\n".join(overview))

        self.training_summary_var.set(
            f"Stopped at epoch {prediction['stopped_epoch']}; restored best epoch "
            f"{prediction['best_epoch']}. Early stopping: {prediction['early_stopped']}."
        )
        self.comparison_table.set_frame(prediction["model_comparison"])

        prediction_columns = [
            "Ticker", "Predicted_Return", "Sentiment_Score", "Sentiment_Reason",
            "Final_Score", "Rank_With_Sentiment", "Rank_Without_Sentiment",
            "Rank_Change", "Selected", "Latest_Price", "Return_Score",
            "Headline_Count", "Sentiment_Mode", "Date",
        ]
        self.prediction_table.set_frame(results["ranked_stocks"], prediction_columns)
        self.ablation_table.set_frame(results["sentiment_ablation"])

        allocation = results["allocation"]
        self.portfolio_summary_var.set(
            f"Equal-dollar whole shares | Position cost ${allocation['total_position_cost']:,.2f} | "
            f"Fees ${allocation['total_fee']:,.2f} | Cash left ${allocation['cash_left']:,.2f}"
        )
        self.portfolio_table.set_frame(results["portfolio"])

        plan = results["trade_plan"]
        self.trade_summary_var.set(
            f"{len(plan['trades'])} trades | Minimum total fee ${plan['total_fee']:,.2f} | "
            f"Final cash ${plan['cash_left']:,.2f} | {plan['strategy']} | "
            f"{plan['expanded_states']} search states expanded"
        )
        self.trade_table.set_frame(plan["trades"])

        invented = explanation["invented_numbers"]
        warning = "none" if not invented else ", ".join(map(str, invented))
        self.explanation_status_var.set(
            f"Mode: {explanation['mode']} | Numbers not present in prompt: {warning}"
        )
        self._set_editable_text(self.prompt_text, explanation["prompt"])
        self._set_editable_text(self.explanation_text, explanation["text"])

    def _set_text(self, widget, value):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _set_editable_text(self, widget, value):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _log(self, message):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def export(self):
        if self.results is None:
            return
        directory = filedialog.askdirectory(title="Choose output folder")
        if not directory:
            return
        try:
            output = export_results(self.results, directory)
            messagebox.showinfo("Export complete", f"Results saved to:\n{output}", parent=self.root)
        except Exception as error:  # noqa: BLE001 - GUI error boundary
            messagebox.showerror("Export failed", str(error), parent=self.root)

def main():
    parser = argparse.ArgumentParser(description="Launch the AI Portfolio Manager GUI.")
    parser.add_argument("--demo", action="store_true", help="Run automatically with bundled data.")
    parser.add_argument("--llm", action="store_true", help="Enable the LLM for an automatic demo.")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    root = tk.Tk()
    native_scaling = float(root.tk.call("tk", "scaling"))
    root.tk.call("tk", "scaling", min(1.70, max(1.33, native_scaling)))
    app = PortfolioManagerGUI(root)
    app.epochs_var.set(str(args.epochs))
    app.llm_var.set(args.llm)
    if args.demo:
        root.after(500, app.run)
    root.mainloop()


if __name__ == "__main__":
    main()
