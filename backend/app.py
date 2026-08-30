from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from price_engine import price_engine   # loaded ONCE at import time, not per-request
from decision_engine import decide
from gemini_explainer import explain_decision
from firestore_logger import save_advisory



app = FastAPI(title="Kisan Price Advisor API")

# Allow your frontend (Vercel/Netlify) to call this backend (Render) — tighten this list
# to your actual deployed frontend URL once you have it, instead of "*"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://kisan-price-advisor.vercel.app",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AdvisoryRequest(BaseModel):
    commodity: str
    district: str
    is_perishable: bool = True

@app.get("/health")
def health():
    return {"status": "ok", "combos_loaded": len(price_engine.combos)}

@app.get("/combos")
def get_combos():
    """Upgrade #2 — frontend uses this to populate crop/district dropdowns."""
    combos = price_engine.list_combos()
    by_crop = {}
    for crop, district in combos:
        by_crop.setdefault(crop, []).append(district)
    return by_crop

@app.post("/advisory")
def advisory(req: AdvisoryRequest):
    try:
        forecast = price_engine.forecast(req.commodity, req.district)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    decision = decide(forecast, req.is_perishable)
    message = explain_decision(decision)

    try:
        save_advisory(req.commodity, req.district, decision["decision"], message)
    except Exception as e:
        print(f"Firestore logging failed (non-fatal): {e}")

    return {
        "commodity": forecast["commodity"], "district": forecast["district"],
        "decision": decision["decision"], "message": message,
        "forecast": forecast["forecast"], "current_price": forecast["current_price"],
        "method_used": forecast["method_used"], "confidence": decision["model_confidence_note"],
    }