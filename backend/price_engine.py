import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

MODEL_DIR = Path(__file__).parent.parent / "model"
FEATURE_COLS = ["lag_1", "lag_2", "lag_3", "lag_7", "roll_mean_3", "roll_mean_7",
                "roll_std_7", "price_diff_1", "day_of_week", "day_of_month", "month"]

class PriceEngine:
    def __init__(self):
        self.models = joblib.load(MODEL_DIR / "models_bundle.pkl")
        with open(MODEL_DIR / "combos.json") as f:
            self.combos = json.load(f)
        hist = pd.read_csv(MODEL_DIR / "history_bundle.csv", parse_dates=["Price Date"])
        self.history = {k: g.sort_values("Price Date") for k, g in hist.groupby("combo_key")}
        print(f"PriceEngine loaded: {len(self.combos)} combos, {len(self.models)} trained models")

    def list_combos(self):
        """Upgrade #2 — every valid crop/district pair, for the frontend dropdown."""
        return sorted({(v["commodity"], v["district"]) for v in self.combos.values()})

    def _find_key(self, commodity: str, district: str):
        commodity_norm = commodity.strip().title()
        district_norm = district.strip().lower()
        key = f"{commodity_norm}||{district_norm}"
        return key if key in self.combos else None

    def validate_combo(self, commodity: str, district: str):
        """Upgrade #2/#4 — reject requests for crop/district pairs we don't have enough data for,
        with a helpful message instead of a silent bad forecast."""
        key = self._find_key(commodity, district)
        if key is None:
            available_districts = sorted({v["district"] for v in self.combos.values()
                                           if v["commodity"].lower() == commodity.strip().lower()})
            if available_districts:
                raise ValueError(
                    f"No reliable data for {commodity} in {district}. "
                    f"Districts with enough data for {commodity}: {', '.join(available_districts[:10])}"
                    + (f" (+{len(available_districts)-10} more)" if len(available_districts) > 10 else "")
                )
            raise ValueError(f"'{commodity}' is not one of the crops we have data for.")
        return key

    def forecast(self, commodity: str, district: str, horizon: int = 7):
        """Upgrade #9 — dates are generated from TODAY, not from wherever the training data ends.
        Upgrade #5 — this function ONLY predicts numbers. It makes no sell/hold decision."""
        key = self.validate_combo(commodity, district)
        meta = self.combos[key]
        hist = self.history[key]

        if len(hist) < 10:
            raise ValueError(f"Insufficient recent price history for {commodity} in {district}.")

        prices = hist["Modal_Price"].tolist()
        current_price = prices[-1]
        method = meta["method"]
        low_bound, high_bound = meta["valid_price_range"]

        today = datetime.now().date()
        forecast_points = []

        if method == "xgboost":
            model = self.models[key]
            sim_prices = list(prices)
            for step in range(1, horizon + 1):
                fdate = today + timedelta(days=step)
                fdate_ts = pd.Timestamp(fdate)
                row = pd.DataFrame([{
                    "lag_1": sim_prices[-1], "lag_2": sim_prices[-2], "lag_3": sim_prices[-3],
                    "lag_7": sim_prices[-7] if len(sim_prices) >= 7 else sim_prices[0],
                    "roll_mean_3": np.mean(sim_prices[-3:]),
                    "roll_mean_7": np.mean(sim_prices[-7:]) if len(sim_prices) >= 7 else np.mean(sim_prices),
                    "roll_std_7": np.std(sim_prices[-7:]) if len(sim_prices) >= 7 else 0.0,
                    "price_diff_1": sim_prices[-1] - sim_prices[-2],
                    "day_of_week": fdate_ts.dayofweek, "day_of_month": fdate_ts.day, "month": fdate_ts.month,
                }])[FEATURE_COLS]
                raw_pred = float(model.predict(row)[0])
                # Upgrade #4 — VALIDATION: clip impossible predictions instead of trusting them blindly
                pred = self._validate_prediction(raw_pred, sim_prices[-1], low_bound, high_bound)
                forecast_points.append({"date": fdate.isoformat(), "predicted_price": round(pred, 2)})
                sim_prices.append(pred)  # recursive: feed forward for the next step
        else:
            # method is "naive" or "moving_average" — the backtest found this more reliable for this combo
            flat_value = prices[-1] if method == "naive" else float(np.mean(prices[-7:]))
            flat_value = self._validate_prediction(flat_value, prices[-1], low_bound, high_bound)
            for step in range(1, horizon + 1):
                fdate = today + timedelta(days=step)
                forecast_points.append({"date": fdate.isoformat(), "predicted_price": round(flat_value, 2)})

        return {
            "commodity": meta["commodity"], "district": meta["district"],
            "current_price": round(current_price, 2),
            "method_used": method,
            "backtest_mae": meta["backtest_mae"],
            "forecast": forecast_points,
        }

    @staticmethod
    def _validate_prediction(pred: float, last_known: float, low_bound: float, high_bound: float) -> float:
        """Upgrade #4 — no negative prices, no wild extrapolation. If the model goes off the
        rails, fall back to the last known real price rather than showing garbage."""
        if pred is None or np.isnan(pred) or pred <= 0:
            return last_known
        if pred < low_bound or pred > high_bound:
            return last_known
        # also cap single-step jump to +/-50% of last known, even within bounds — sanity guard
        if abs(pred - last_known) > 0.5 * last_known:
            return last_known + np.sign(pred - last_known) * 0.5 * last_known
        return pred


price_engine = PriceEngine()  # loaded ONCE, reused across all requests (see app.py)