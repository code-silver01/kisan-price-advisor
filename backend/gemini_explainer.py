

import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def explain_decision(decision_result: dict) -> str:
    """Gemini's ONLY job: turn the already-decided numbers into a plain-language message.
    It does not see raw data and cannot override the decision — it just phrases it."""
    prompt = f"""
Write a short SMS (under 300 characters) for an Indian farmer.
Decision (already made, do not change it): {decision_result['decision']}
Current price: Rs.{decision_result['current_price']} per quintal
Predicted price in 7 days: Rs.{decision_result['predicted_price_day7']} per quintal
Change: {decision_result['pct_change_7day']}%
Confidence: {decision_result['model_confidence_note']}

Rules: state the decision first in plain words (sell now / wait a few days). Be direct,
encouraging, no jargon like "percent change" or "model". If confidence is not "high",
gently note that this is based on recent price trends, not a guarantee.
"""
    response = client.models.generate_content(model="gemini-3.6-flash", contents=prompt)
    return response.text.strip()