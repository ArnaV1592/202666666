import os
from pathlib import Path
import firebase_admin
from firebase_admin import credentials, firestore

# Path to your service account key file
# You will need to place 'serviceAccountKey.json' in this backend/ folder!
KEY_PATH = Path(__file__).resolve().parent / "serviceAccountKey.json"

db = None

def init_firebase():
    global db
    if not KEY_PATH.exists():
        print(f"[Firebase] WARNING: {KEY_PATH.name} not found. Cannot connect to Firestore.")
        return False
        
    try:
        # Avoid initializing the app twice which throws an error
        if not firebase_admin._apps:
            cred = credentials.Certificate(str(KEY_PATH))
            firebase_admin.initialize_app(cred)
            print("[Firebase] Admin SDK initialized correctly.")
        
        db = firestore.client()
        return True
    except Exception as e:
        print(f"[Firebase] Initialization failed: {e}")
        return False

def get_db():
    return db
