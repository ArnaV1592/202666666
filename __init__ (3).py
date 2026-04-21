import os
import uuid
import tempfile
import time
from datetime import datetime, timezone
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Optional
from backend.firebase_config import get_db

router = APIRouter()

class FeedbackPayload(BaseModel):
    clinician_agrees: bool
    actual_diagnosis: Optional[str] = None
    notes: Optional[str] = None

@router.post("/predict")
async def analyze_audio(
    file: UploadFile = File(...),
    patient_id: str = Form("anonymous"),
):
    """
    1. Receives audio file
    2. Runs it through VoiceMind model
    3. Saves prediction to Firestore
    4. Deletes audio (skipping storage as requested)
    """
    db = get_db()
    
    # Needs the VM instance from main
    from backend.main import vm_instance
    if vm_instance is None:
        raise HTTPException(status_code=503, detail="Model is still loading or failed to load")

    # 1. Save upload to temporary file
    ext = os.path.splitext(file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # 2. Run prediction (blocking call wrapped loosely - fast execution usually)
        # In a high-traffic production app, use `asyncio.to_thread` here.
        import asyncio
        result = await asyncio.to_thread(vm_instance.predict, Path(tmp_path))
    except Exception as e:
        os.remove(tmp_path)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        from pathlib import Path
        # 3. Clean up the audio file immediately
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if result.get("error"):
        if result["prediction"] == "SKIP":
             raise HTTPException(status_code=400, detail=result["error"])
        raise HTTPException(status_code=500, detail=result.get("error"))

    # 4. Save to Firestore
    prediction_id = str(uuid.uuid4())
    doc_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": getattr(file, "filename", "audio_file"),
        "patient_id": patient_id,
        "prediction": result.get("prediction"),
        "confidence": result.get("confidence"),
        "P_Control": result.get("P_Control"),
        "P_Dementia": result.get("P_Dementia"),
        "referral_recommended": result.get("referral_recommended"),
        "language_detected": result.get("language_detected"),
        "asr_provider": result.get("asr_provider"),
        "audio_duration_s": result.get("audio_duration_s"),
        "transcript": result.get("transcript"),
        "feedback": {
            "provided": False,
            "clinician_agrees": None,
            "actual_diagnosis": None,
            "notes": None
        }
    }

    if db:
        try:
            db.collection("patients").document(patient_id).collection("predictions").document(prediction_id).set(doc_data)
        except Exception as e:
            print(f"Warning: Failed to save to Firestore ({e})")
    
    return {
        "prediction_id": prediction_id,
        "result": result
    }

@router.post("/predictions/{patient_id}/{prediction_id}/feedback")
async def submit_feedback(patient_id: str, prediction_id: str, feedback: FeedbackPayload):
    """
    Saves feedback from the clinician to fuel the Data Flywheel.
    """
    db = get_db()
    if not db:
        raise HTTPException(status_code=503, detail="Database not connected")
        
    doc_ref = db.collection("patients").document(patient_id).collection("predictions").document(prediction_id)
    doc = doc_ref.get()
    
    if not doc.exists:
        raise HTTPException(status_code=404, detail="Prediction not found")
        
    doc_ref.update({
        "feedback": {
            "provided": True,
            "clinician_agrees": feedback.clinician_agrees,
            "actual_diagnosis": feedback.actual_diagnosis,
            "notes": feedback.notes
        }
    })
    
    return {"status": "success", "message": "Feedback recorded."}

@router.get("/patients/{patient_id}/history")
async def get_patient_history(patient_id: str):
    """
    Gets all past screening scores for a given patient.
    """
    db = get_db()
    if not db:
        raise HTTPException(status_code=503, detail="Database not connected")
        
    docs = db.collection("patients").document(patient_id).collection("predictions").order_by("timestamp", direction="DESCENDING").stream()
    
    history = []
    for d in docs:
        data = d.to_dict()
        data["prediction_id"] = d.id
        history.append(data)
        
    return {"patient_id": patient_id, "history": history}
