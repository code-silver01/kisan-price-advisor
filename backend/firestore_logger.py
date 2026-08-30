import os
import json
from pathlib import Path

import firebase_admin
from firebase_admin import credentials, firestore
from dotenv import load_dotenv


# Project root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Load .env from project root
load_dotenv(ROOT_DIR / ".env")


# Use FIREBASE_KEY_JSON on Render/production.
# Use local firebase-key.json during development.
key_json = os.getenv("FIREBASE_KEY_JSON")

if key_json:
    cred = credentials.Certificate(json.loads(key_json))
else:
    firebase_key_path = ROOT_DIR / "firebase-key.json"

    if not firebase_key_path.exists():
        raise FileNotFoundError(
            f"Firebase key not found at: {firebase_key_path}"
        )

    cred = credentials.Certificate(str(firebase_key_path))


# Initialize Firebase only once
if not firebase_admin._apps:
    firebase_admin.initialize_app(cred)


# Firestore client
db = firestore.client()


def save_advisory(crop, district, decision, sms_text):
    """Save a farmer advisory to Firestore."""

    db.collection("advisories").document().set({
        "crop": crop,
        "district": district,
        "decision": decision,
        "message": sms_text,
        "timestamp": firestore.SERVER_TIMESTAMP,
    })