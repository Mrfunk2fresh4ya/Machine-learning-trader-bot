"""Per-symbol signal model with honest, time-ordered validation."""
from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

FORMAT_VERSION = 2


class ModelLoadError(Exception):
    pass


@dataclass
class ModelReport:
    threshold: float
    n_train: int
    n_test: int
    long_signals: int
    long_precision: float  # share of long signals whose trade hit TP before SL
    short_signals: int
    short_precision: float
    base_rate_long: float  # share of all test bars where a long would have won
    base_rate_short: float

    def precision(self, side: int) -> Optional[float]:
        if side == 1:
            return self.long_precision if self.long_signals else None
        if side == -1:
            return self.short_precision if self.short_signals else None
        return None

    def signals(self, side: int) -> int:
        return self.long_signals if side == 1 else self.short_signals if side == -1 else 0


class SignalModel:
    def __init__(
        self,
        symbol: str,
        columns: Sequence[str],
        estimator: HistGradientBoostingClassifier,
        report: ModelReport,
        trained_at: str,
    ):
        self.symbol = symbol
        self.columns = list(columns)
        self.estimator = estimator
        self.report = report
        self.trained_at = trained_at

    # ------------------------------------------------------------------ training
    @classmethod
    def train(
        cls,
        symbol: str,
        X: pd.DataFrame,
        y: pd.Series,
        columns: Sequence[str],
        *,
        horizon: int,
        threshold: float,
        test_fraction: float = 0.25,
        min_rows: int = 500,
    ) -> "SignalModel":
        """Train on the oldest data and validate on the newest.

        A gap of ``horizon`` rows between train and test stops labels that
        look into the test period from leaking into training.
        """
        data = X[list(columns)].copy()
        data["label"] = y
        data = data.dropna()
        n = len(data)
        if n < min_rows:
            raise ValueError(f"{symbol}: only {n} usable rows, need at least {min_rows}")
        split = int(n * (1 - test_fraction))
        train = data.iloc[: max(split - horizon, 0)]
        test = data.iloc[split:]
        if train["label"].nunique() < 2:
            raise ValueError(f"{symbol}: training labels have a single class")

        est = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42,
        )
        est.fit(train[list(columns)], train["label"].astype(int))
        model = cls(symbol, columns, est, None, dt.datetime.now().isoformat(timespec="seconds"))  # type: ignore[arg-type]
        model.report = model._evaluate(test, threshold, n_train=len(train))
        return model

    def _evaluate(self, test: pd.DataFrame, threshold: float, n_train: int) -> ModelReport:
        y = test["label"].to_numpy(int)
        probs = self._proba(test[self.columns])
        p_long, p_short = probs[1], probs[-1]
        long_mask = (p_long >= threshold) & (p_long > p_short)
        short_mask = (p_short >= threshold) & (p_short > p_long)
        return ModelReport(
            threshold=threshold,
            n_train=n_train,
            n_test=len(test),
            long_signals=int(long_mask.sum()),
            long_precision=float((y[long_mask] == 1).mean()) if long_mask.any() else 0.0,
            short_signals=int(short_mask.sum()),
            short_precision=float((y[short_mask] == -1).mean()) if short_mask.any() else 0.0,
            base_rate_long=float((y == 1).mean()) if len(y) else 0.0,
            base_rate_short=float((y == -1).mean()) if len(y) else 0.0,
        )

    # ---------------------------------------------------------------- inference
    def _proba(self, X: pd.DataFrame) -> Dict[int, np.ndarray]:
        raw = self.estimator.predict_proba(X[self.columns])
        out = {c: np.zeros(len(X)) for c in (-1, 0, 1)}
        for idx, cls in enumerate(self.estimator.classes_):
            out[int(cls)] = raw[:, idx]
        return out

    def signals(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised: (side per row, probability of that side or the larger one)."""
        probs = self._proba(X)
        p_long, p_short = probs[1], probs[-1]
        t = self.report.threshold
        sides = np.where((p_long >= t) & (p_long > p_short), 1, np.where((p_short >= t) & (p_short > p_long), -1, 0))
        conf = np.where(sides == -1, p_short, np.where(sides == 1, p_long, np.maximum(p_long, p_short)))
        return sides, conf

    def signal(self, row: pd.DataFrame) -> Tuple[int, float]:
        """Return (side, probability) for the last row of ``row``; side 0 = no trade."""
        sides, conf = self.signals(row.iloc[[-1]])
        return int(sides[0]), float(conf[0])

    def is_trusted(self, side: int, breakeven: float, min_edge: float, min_signals: int) -> bool:
        """Only trade a side whose out-of-sample win rate clears break-even plus a margin."""
        precision = self.report.precision(side)
        return (
            precision is not None
            and self.report.signals(side) >= min_signals
            and precision >= breakeven + min_edge
        )

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format": FORMAT_VERSION,
                "sklearn": sklearn.__version__,
                "symbol": self.symbol,
                "columns": self.columns,
                "report": asdict(self.report),
                "trained_at": self.trained_at,
                "estimator": self.estimator,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, expected_columns: List[str]) -> "SignalModel":
        """Load a model saved by :meth:`save`.

        joblib files can run code when loaded: only load files you created.
        """
        try:
            blob = joblib.load(path)
        except Exception as exc:  # corrupt file, incompatible library version, ...
            raise ModelLoadError(f"{path}: {exc}") from exc
        if not isinstance(blob, dict) or blob.get("format") != FORMAT_VERSION:
            raise ModelLoadError(f"{path}: not a model saved by this version of the bot; retrain it")
        if blob["columns"] != list(expected_columns):
            raise ModelLoadError(f"{path}: trained with different features or timeframes; retrain it")
        if blob["sklearn"] != sklearn.__version__:
            raise ModelLoadError(
                f"{path}: saved with scikit-learn {blob['sklearn']}, running {sklearn.__version__}; retrain it"
            )
        return cls(blob["symbol"], blob["columns"], blob["estimator"], ModelReport(**blob["report"]), blob["trained_at"])
