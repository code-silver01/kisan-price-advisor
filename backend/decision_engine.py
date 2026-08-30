# Deterministic rules — NOT an LLM. Given the same numbers, this always gives the same
# decision. Gemini (in gemini_explainer.py) explains this decision in words; it never makes it.

RISE_THRESHOLD_PCT = 5.0
FALL_THRESHOLD_PCT = -5.0

def decide(forecast_result: dict, is_perishable: bool) -> dict:
    current = forecast_result["current_price"]
    future = forecast_result["forecast"][-1]["predicted_price"]
    pct_change = ((future - current) / current) * 100

    if is_perishable and abs(pct_change) < RISE_THRESHOLD_PCT:
        decision, reason_code = "SELL_NOW", "PERISHABLE_LOW_CONFIDENCE_MOVE"
    elif pct_change <= FALL_THRESHOLD_PCT:
        decision, reason_code = "SELL_NOW", "PRICE_FALLING"
    elif pct_change >= RISE_THRESHOLD_PCT:
        decision, reason_code = "HOLD", "PRICE_RISING"
    else:
        decision, reason_code = "HOLD", "STABLE_NO_URGENCY"

    return {
        "decision": decision,
        "reason_code": reason_code,
        "pct_change_7day": round(pct_change, 1),
        "current_price": current,
        "predicted_price_day7": future,
        "method_used": forecast_result["method_used"],
        "model_confidence_note": (
            "high" if forecast_result["method_used"] == "xgboost" else
            "moderate (simple trend-based method — this combo's own backtest found it more reliable than ML here)"
        ),
    }