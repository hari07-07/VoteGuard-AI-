# VoteGuard-AI Election Intelligence API

VoteGuard-AI is a FastAPI-based prototype that uses **Pandas + scikit-learn KMeans**
to classify election areas into:

- **Strong Support**
- **Swing Area**
- **Weak Support**

It provides a lightweight API that campaign teams can use to inspect area trends,
analyze new areas, and feed data into a heatmap UI.

---

## Features

- Synthetic election dataset generation for quick demo usage.
- Data preprocessing with `StandardScaler`.
- KMeans clustering for support-level classification.
- Support-level recommendations for campaign actions.
- Heatmap-friendly endpoint payload.

---

## Project Files

- `app.py` - FastAPI server and ML logic.
- `requirements.txt` - Python dependencies.
- `README.md` - setup and deployment instructions.

---

## API Endpoints

### `GET /`
Returns API status and run command.

### `GET /areas`
Returns all sample areas with support classification and recommendation.

### `POST /analyze`
Analyzes a single area based on input features.

**Request body example**:

```json
{
  "area_name": "Ward21",
  "vote_share": 54,
  "youth_population": 260,
  "farmer_population": 140,
  "business_population": 90,
  "sentiment_score": 0.28
}
```

### `GET /heatmap`
Returns summarized support distribution and heatmap data rows.

---

## Local Setup

### 1) Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Run the API server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### 4) Open docs

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## Deployment Guide

You can deploy this API to any platform that supports Python ASGI apps.

### Option A: Docker deployment

Create a `Dockerfile`:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:

```bash
docker build -t voteguard-ai .
docker run -p 8000:8000 voteguard-ai
```

### Option B: Cloud platforms (Render/Railway/Fly.io/Azure/AWS)

Use:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn app:app --host 0.0.0.0 --port 8000`

Set environment variables as needed by your platform. This prototype currently uses
in-memory synthetic data and does not require a database.

---

## Notes

- The dataset is synthetic and generated at startup.
- Cluster-to-label mapping is based on learned vote-share cluster centers.
- For production, replace synthetic data with real booth-level datasets and add
  persistence, authentication, logging, and monitoring.
