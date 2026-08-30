import firebase_admin
from firebase_admin import credentials, firestore
from datetime import datetime

cred = credentials.Certificate("firebase-key.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

def save_advisory(crop, district, decision, sms_text):
    doc_ref = db.collection("advisories").document()
    doc_ref.set({
        "crop": crop,
        "district": district,
        "decision": decision,
        "message": sms_text,
        "timestamp": datetime.utcnow().isoformat(),
    })
    print("Saved to Firestore!")