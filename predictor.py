# VoiceMind-V1 Backend API

This folder contains the FastAPI backend for the VoiceMind-V1 Dementia Screening tool.

## 1. Environment Requirements
The VoiceMind backend relies heavily on large machine learning libraries for inference (PyTorch, Whisper, WavLM, XLM-R).

If you are setting this up in a brand new virtual environment (`venv` or `conda`), you **MUST** install the heavy ML libraries first before the server will run.

### Install the Core ML Libraries:
```bash
pip install torch transformers librosa openai-whisper soundfile httpx numpy
```
*(Note for Windows users: If you have an NVIDIA GPU, installing `torch` directly via pip installs the CPU version. To get the GPU version for much faster processing, visit [pytorch.org](https://pytorch.org/) to get the correct installation command for your system).*

### Install the API Dependencies:
Once the ML libraries are installed, install the FastAPI backend tools:
```bash
cd backend
pip install -r requirements.txt
```

---

## 2. Firebase Configuration
The backend uses **Firebase Cloud Firestore** to securely save patients' predictions and clinician feedback (forming a Data Flywheel).

1. Go to your Firebase Console -> Project Settings -> Service Accounts.
2. Click **Generate new private key**.
3. Download the JSON file, rename it to exactly **`serviceAccountKey.json`**.
4. Place it inside this `backend/` folder.

*(Note: Do NOT upload `serviceAccountKey.json` to GitHub!)*

---

## 3. How to Run the Server
Once your environment has all the ML packages and the `serviceAccountKey.json` is in place, you can start the server simply by running:

```bash
cd backend
python main.py
```

The console will indicate that it is securely loading the WavLM, XLM-R, and Whisper models into memory. Once it says `[Server] VoiceMind Models Loaded Successfully!`, the API is ready to accept predictions.

---

## 4. How to Use the API (Testing)
FastAPI automatically generates a user-friendly web interface for you to test your endpoints without writing any frontend code.

Open this link in your web browser:
**➡️ http://localhost:8000/docs**

### Endpoints Available:
- **`GET /health`**: Tests if the server is alive, the ML models are loaded, and the Firebase Database is connected.
- **`POST /api/predict`**: Upload an audio file directly from the browser UI. It will pass it through the ASR -> WavLM -> XLM-R pipeline, generate the Dementia probability, and save the result into a `patients/{anonymous}/predictions/{id}` collection in Firestore.
- **`POST /api/predictions/{patient_id}/{prediction_id}/feedback`**: Allows doctors to click "Agree" or "Disagree", adding valuable feedback directly into the Firestore database for future fine-tuning.
