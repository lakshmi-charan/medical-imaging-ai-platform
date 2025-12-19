# Medical Imaging Diagnosis System (CNN + FastAPI)

End-to-end medical imaging ML system using transfer learning (ResNet50) to classify chest X-rays as **NORMAL** vs **PNEUMONIA**, with real-time inference via **FastAPI**.

> **Disclaimer:** This project is for educational/demo purposes only and is **not** a medical device. Do not use for clinical diagnosis.

---

## Highlights
- ✅ Transfer learning with **ResNet50**
- ✅ Train/val/test pipeline using `torchvision.datasets.ImageFolder`
- ✅ Metrics: Accuracy, F1, ROC-AUC + confusion matrix summary
- ✅ Saved model artifact: `artifacts/best_model.pt`
- ✅ Single-image inference via CLI: `python -m src.infer --image ...`
- ✅ REST API with FastAPI: upload image → JSON prediction

---

## Project Structure
medical-imaging-cnn/
api/
app.py # FastAPI inference service
src/
data.py # dataloaders + transforms
models.py # ResNet50 classifier
train.py # training loop + evaluation
infer.py # single image prediction
artifacts/
best_model.pt # best checkpoint (saved during training)
history.json # training history
data/
raw/ # dataset download location (ignored)



---

## Setup (Windows / VS Code)
### 1) Create and activate venv
```powershell
cd C:\Projects\medical-imaging-cnn
py -3.11 -m venv venv
venv\Scripts\activate
python --version


2) Install dependencies
pip install --upgrade pip
pip install -r requirements.txt


Dataset

This project uses the Kaggle dataset:
Chest X-Ray Images (Pneumonia) (train/val/test split).

Expected local structure:
data/raw/chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/

Train the Model
python -m src.train


Outputs:

artifacts/best_model.pt
artifacts/history.json


Run CLI Inference
python -m src.infer --image "data\raw\chest_xray\test\NORMAL\IM-0001-0001.jpeg"
python -m src.infer --image "data\raw\chest_xray\test\PNEUMONIA\person100_bacteria_475.jpeg"


Run the API (FastAPI)
Start server

uvicorn api.app:app --reload

Open Swagger UI

http://127.0.0.1:8000/docs

Endpoints:

GET /health

POST /predict (multipart upload)

API Response Example
{
  "pred_label": "NORMAL",
  "confidence": 0.99,
  "positive_prob": 0.01,
  "decision": "NEGATIVE",
  "all_probs": {
    "NORMAL": 0.99,
    "PNEUMONIA": 0.01
  }
}


Next Enhancements

 Add MRI Brain Tumor dataset as an additional imaging task

 Add calibration (Platt/Isotonic) for better probability reliability

 Add Grad-CAM for explainability

 Containerize with Docker for reproducible deployment



 STEP A3 — Architecture Diagram 
 ## Architecture

[Dataset: Chest X-ray Images]
          |
          v
   src/data.py (transforms + DataLoader)
          |
          v
   src/train.py (ResNet50 fine-tune)
          |
          v
 artifacts/best_model.pt  +  artifacts/history.json
          |
          v
  src/infer.py (CLI inference)     api/app.py (FastAPI)
          |                               |
          v                               v
 Local prediction dict              /predict (image upload -> JSON)

How to run (Docker)

## Run with Docker (Recommended)

### Build
```powershell
docker build -t medical-imaging-cnn:latest .
Run
docker rm -f medcnn
docker run -d --name medcnn -p 8000:8000 medical-imaging-cnn:latest

Health check
curl -UseBasicParsing http://localhost:8000/health

Predict (X-ray Pneumonia)

Use Swagger:

http://localhost:8000/docs

POST /predict

task: xray_pneumonia

upload a chest X-ray

Predict (MRI Brain Tumor)

Swagger:

POST /predict

task: mri_brain_tumor

upload an MRI image