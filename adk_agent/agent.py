from google.adk.agents import Agent
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))
from price_engine import price_engine
from decision_engine import decide

def get_sell_hold_recommendation(commodity: str, district: str, is_perishable: bool) -> dict:
    """Returns a structured sell/hold recommendation for a crop in a district.

    Args:
        commodity: crop name, e.g. 'Potato', 'Onion', 'Wheat', 'Tomato', 'Rice'
        district: district name, e.g. 'nashik', 'pune'
        is_perishable: True for crops that spoil quickly (tomato), False for storable ones (wheat)

    Returns:
        dict with decision, pct_change_7day, current_price, predicted_price_day7,
        method_used, and model_confidence_note — all computed deterministically, not guessed.
    """
    try:
        forecast = price_engine.forecast(commodity, district)
        return decide(forecast, is_perishable)
    except ValueError as e:
        return {"error": str(e)}

def list_available_crops_and_districts() -> dict:
    """Returns every crop/district combination the system has enough data to forecast for."""
    combos = price_engine.list_combos()
    by_crop = {}
    for crop, district in combos:
        by_crop.setdefault(crop, []).append(district)
    return by_crop

root_agent = Agent(
    name="kisan_price_advisor",
    model="gemini-3.6-flash",
    description="Advises Indian farmers whether to sell a crop now or hold, using a trained price forecast for their specific crop and district.",
    instruction=(
        "You help farmers decide whether to sell now or wait. Always call "
        "get_sell_hold_recommendation with the farmer's crop and district. If they don't "
        "specify whether the crop is perishable, use your judgement (tomato/onion=perishable, "
        "wheat/rice=not) but state your assumption. If the tool returns an error, use "
        "list_available_crops_and_districts to suggest what IS available. Never invent a "
        "price or decision yourself — only report what the tool returns, in plain language."
    ),
    tools=[get_sell_hold_recommendation, list_available_crops_and_districts],
)