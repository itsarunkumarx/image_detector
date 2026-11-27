# Veritas — AI-Powered Image Forensics, Compliance Verification & Cybercrime Assistance

Final-year B.E. Computer Science & Engineering (AIML) capstone project implementing an explainable, privacy-first, multi-label image forensics web platform.

## Architecture Overview

- **`ml/`** — PyTorch multi-label deep learning pipeline (`EfficientNet-B0/B2` & `ResNet-50` with independent sigmoid heads for `ai_generated`, `face_swapped`, `manipulated`, temperature-scaling calibration, real PyTorch Grad-CAM, dHash deduplication, leakage-free group splitting, and degradation robustness benchmarking).
- **`backend/`** — FastAPI REST service featuring:
  - Deterministic forensic suite (`app/forensics/engine.py`): Error Level Analysis (ELA), EXIF & C2PA Content Credentials marker inspection, 2D FFT frequency spectrum, high-pass noise residual mapping, OpenCV Haar face boundary analysis, and quality gating.
  - Honest dual-mode inference (`app/models/inference.py`): automatically loads your trained `weights/forensic_multilabel.pt` checkpoint + PyTorch Grad-CAM when present, or runs transparently in `forensic_signal_fusion` mode with zero fabricated random scores.
  - Downloadable ReportLab PDF Forensic Reports (`app/reports/pdf_generator.py`) marked clearly as AI-assisted screening (not certified legal forensics).
  - Privacy-first security (`app/core/security.py`): magic-byte validation, 10 MB limit, decompression-bomb guard, ephemeral temp-file wiping, rate limiting, and metadata-only MongoDB Atlas / SQLite history.
  - India-aligned Image-Based Abuse & Cybercrime Assistance (`app/api/cybercrime.py`) with evidence preservation checklists, `StopNCII.org` on-device hashing guidance, and `cybercrime.gov.in` / `1930` resources.
- **`frontend/`** — Responsive React 18 + Vite + Tailwind CSS dashboard.
- **`tests/`** — Automated end-to-end API and PDF report verification suite.

## Quick Start (Local Demo)

### 1. Run the FastAPI Backend
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
API docs open at `http://127.0.0.1:8000/docs`.

### 2. Run the React + Vite Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 3. Optional: Connect MongoDB Atlas (Free M0 Tier)
Set `MONGODB_URI` before starting Uvicorn:
```bash
export MONGODB_URI="mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority"
```
If `MONGODB_URI` is unset, the backend automatically uses a local SQLite metadata database (`data/analysis_history.db`). Raw images are never stored permanently in either mode.

## Training the PyTorch Multi-Label Model (Kaggle Notebooks / Google Colab Free T4)

1. Prepare a JSON manifest (`data/manifest.json`) listing images from verified datasets (`FaceForensics++ c23`, `CASIA v2.0`, stratified `GenImage` subset) with `source_group` IDs to guarantee zero train/test leakage:
   ```json
   [
     {"path": "data/ffpp/001_f1.jpg", "source_group": "ffpp_001", "ai_generated": 0, "face_swapped": 1, "manipulated": 1}
   ]
   ```
2. Install ML dependencies and train:
   ```bash
   pip install -r ml/requirements-ml.txt
   python ml/train.py --manifest data/manifest.json --arch efficientnet_b0 --epochs 12 --batch-size 32 --output-dir weights
   ```
3. Run robustness evaluation (clean, JPEG Q70, JPEG Q50, 128px downscale, 75% crop):
   ```bash
   python ml/evaluate.py --checkpoint weights/forensic_multilabel.pt --splits weights/splits.json
   ```
4. Copy `weights/forensic_multilabel.pt` into `backend/weights/forensic_multilabel.pt` and restart FastAPI. `/api/model-info` will automatically switch to `pytorch_multilabel_cnn` with native PyTorch Grad-CAM.

## Free Deployment

- **Backend**: Deploy `Dockerfile` to Hugging Face Spaces (Docker SDK, CPU Basic 2 vCPU / 16 GB RAM).
- **Frontend**: Deploy `frontend/` to Vercel or Netlify and set `VITE_API_BASE` to your Hugging Face Space URL.
- **Database**: MongoDB Atlas Free (M0, 512 MB).
