# 🌾 Kisan Price Advisor

**AI-powered sell-or-hold price advisory for Indian farmers.**

**🔗 Live app:** [kisan-price-advisor.vercel.app](https://kisan-price-advisor.vercel.app/)

---

## What it does

Farmers often sell crops at a loss simply because they don't know whether tomorrow's mandi price will be better or worse than today's. Kisan Price Advisor answers that one question directly:

1. Pick a crop and district from the dropdown.
2. A trained model forecasts prices for the next 7 days.
3. A deterministic rules engine decides **SELL_NOW** or **HOLD**, factoring in the forecast trend and whether the crop is perishable.
4. Gemini turns that decision into a short, plain-language message a farmer could receive by SMS.
5. The recommendation is logged to Firestore, building a queryable history over time.

---

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| **Forecasting model** | XGBoost (per commodity-district combo) | Predicts the next 7 days of modal price from lagged/rolling price features |
| **Baseline evaluation** | Naive persistence, 7-day Moving Average | Every combo's XGBoost model is backtested against both; whichever wins for that specific crop-district pair is what actually runs in production |
| **Training environment** | Kaggle Notebooks (free tier, CPU) | 667 crop-district models trained end-to-end in ~90 seconds |
| **Generative AI** | Google Gemini API (`google-genai` SDK, `gemini-2.5-flash`) | Converts the already-decided SELL_NOW/HOLD verdict into a farmer-facing message — it explains the decision, it does not make it |
| **Agentic layer** | Google Agent Development Kit (ADK) | A tool-using agent (`kisan_price_advisor`) that calls the forecasting + decision pipeline as a structured tool and answers natural-language queries (e.g. "should I sell potatoes in Nashik?") |
| **Backend API** | FastAPI (Python) | Loads all 667 models once at startup; exposes `/combos` and `/advisory` |
| **Data store** | Firebase Firestore | Logs every advisory issued, for auditability and trend analysis |
| **Frontend** | Static HTML/CSS/JS (no build step) | Mobile-first dashboard — crop/district dropdowns, colour-coded verdict card, 7-day price table |
| **Deployment** | Backend on Render, frontend on Vercel | Public, live, no local setup required to demo |
| **Source data** | Indian mandi price records (commodity, district, market, min/max/modal price, date) | 737K+ raw rows, 5 commodities, 373 districts |

---

## Techniques worth knowing about

- **Leakage-safe feature engineering.** Every lag/rolling-average feature at time *t* is built strictly from `shift(1)` or earlier. The model never has indirect access to the value it's predicting.
- **Chronological, not random, train/test splits.** Time series shuffled randomly gives falsely optimistic scores; this uses a strict last-N-days holdout.
- **Baseline-anchored evaluation, honestly reported.** XGBoost is backtested per combo against Naive and Moving-Average baselines using the exact recursive 7-day simulation the app runs in production. Result, across all 667 combos: XGBoost won on 53, Naive on 94, and Moving Average on 511. Commodity prices are frequently close to a random walk at short horizons, and the system is built to exploit that finding rather than pretend XGBoost always wins — it automatically uses whichever method backtests best for each specific crop-district pair.
- **Dynamic, real-time-anchored forecasting.** Forecast dates are generated from the actual current date via recursive multi-step prediction, not extrapolated from wherever the training data happens to end.
- **Prediction validation.** Predictions are clipped against each combo's historical price bounds and per-step jump limits, with automatic fallback to the last known real price if a prediction is invalid (negative, NaN, or an unrealistic jump).
- **Separation of concerns between ML and LLM.** XGBoost predicts numbers. A deterministic threshold engine decides the verdict. Gemini only explains that verdict in natural language. The recommendation is reproducible and auditable — it can't silently change because an LLM was creative that day.

---

## Scale

- 5 commodities, 373 districts in the source data; **667 crop-district pairs currently modelled** (any combo with ≥200 real price reports) — not a single hardcoded crop/district demo.
- Adding a new region or crop is a data-pipeline exercise (feed in more price-record rows in the same format), not a code rewrite — the training notebook is fully parameterised over `(Commodity, District)`.
- The dashboard is a thin client over the API; the same backend could serve an SMS/IVR gateway or a WhatsApp bot without changing the forecasting or decision logic.

---

## Repository structure

```
kisan-price-advisor/
├── model/
│   ├── models_bundle.pkl       # trained XGBoost models, one per crop-district combo
│   ├── history_bundle.csv      # recent real price history per combo (seeds forecasting)
│   └── combos.json             # every valid combo + winning method + backtest scores
├── backend/
│   ├── price_engine.py         # feature engineering, recursive forecasting, validation
│   ├── decision_engine.py      # deterministic SELL_NOW / HOLD rules
│   ├── gemini_explainer.py     # Gemini API — explanation only, no decision-making
│   ├── firestore_logger.py     # advisory history logging
│   ├── app.py                  # FastAPI backend
│   └── requirements.txt
├── adk_agent/
│   └── agent.py                # Google ADK tool-using conversational agent
├── frontend/
│   └── index.html              # farmer-facing dashboard
└── README.md
```

---

## Running it locally

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn app:app --reload --port 8000

# Frontend — just open frontend/index.html in a browser
# (point API_BASE in index.html at http://127.0.0.1:8000 for local testing)

# Conversational agent
cd adk_agent
adk web
```

Model training happens separately in a Kaggle notebook. The exported artifacts in `/model` are already included, so you don't need to retrain to run the app.

---

## What's next

- Voice/SMS delivery channel (currently the explanation text is generated but delivery is via the web dashboard, not a live telephony gateway).
- Weather and satellite-derived signals to extend forecasting beyond price alone.
- Multi-region data-sharing hooks so the same pipeline can serve more than one dataset source at once.
