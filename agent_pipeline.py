import os
import pandas as pd
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ---------- AGENT 1: Price Analyst ----------
def price_analyst(forecast_csv_path: str) -> dict:
    """Reads the trained model's forecast and summarizes the trend."""
    df = pd.read_csv(forecast_csv_path)
    start_price = df.iloc[0]['yhat']
    end_price = df.iloc[-1]['yhat']
    percent_change = ((end_price - start_price) / start_price) * 100

    if percent_change > 3:
        trend = "rising"
    elif percent_change < -3:
        trend = "falling"
    else:
        trend = "stable"

    return {
        "trend": trend,
        "percent_change": round(percent_change, 1),
        "start_price": round(start_price, 2),
        "end_price": round(end_price, 2),
    }


# ---------- AGENT 2: Risk Advisor ----------
def risk_advisor(price_summary: dict, crop_is_perishable: bool) -> dict:
    """Decides sell-now vs hold based on trend + spoilage risk."""
    trend = price_summary["trend"]

    if crop_is_perishable and trend != "rising":
        decision = "SELL_NOW"
        reason = "Crop spoils quickly and price is not rising enough to justify the risk of waiting."
    elif trend == "rising":
        decision = "HOLD"
        reason = f"Price is trending up ({price_summary['percent_change']}% over 7 days) — waiting a few days may fetch a better price."
    elif trend == "falling":
        decision = "SELL_NOW"
        reason = f"Price is trending down ({price_summary['percent_change']}% over 7 days) — selling now avoids further loss."
    else:
        decision = "SELL_NOW"
        reason = "Price is expected to stay flat — no benefit to waiting."

    return {"decision": decision, "reason": reason}


# ---------- AGENT 3: Communicator (uses Gemini) ----------
def communicator(crop: str, district: str, price_summary: dict, risk_result: dict) -> str:
    """Turns the technical decision into a short, farmer-friendly SMS."""
    model = genai.GenerativeModel("gemini-3.6-flash")

    prompt = f"""
You are writing a very short SMS (under 300 characters) for a farmer in India.
Crop: {crop}
District: {district}
Current price: Rs.{price_summary['start_price']} per quintal
Predicted price in 7 days: Rs.{price_summary['end_price']} per quintal
Decision: {risk_result['decision']}
Reason: {risk_result['reason']}

Write the SMS in simple, plain English (a translation step to the local language would
happen separately). Be direct and encouraging. Include the decision clearly at the start.
Do not use jargon like "trend" or "percent change" — speak like you're talking to a person, not a report.
"""
    response = model.generate_content(prompt)
    return response.text.strip()


# ---------- Run the full pipeline ----------
if __name__ == "__main__":
    CROP = "tomato"
    DISTRICT = "Nashik"
    IS_PERISHABLE = True  # set False for grains/pulses that store well

    summary = price_analyst("model/forecast_output.csv")
    print("Agent 1 output:", summary)

    risk = risk_advisor(summary, crop_is_perishable=IS_PERISHABLE)
    print("Agent 2 output:", risk)

    sms = communicator(CROP, DISTRICT, summary, risk)
    print("\n--- FINAL SMS TO FARMER ---")
    print(sms) ;   from store_advisory import save_advisory
    save_advisory(CROP, DISTRICT, risk["decision"], sms)