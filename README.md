# Movie Recommendation System

Content-based movie recommendation using TF-IDF + cosine similarity with hybrid scoring, and NLP sentiment analysis on reviews. Built with FastAPI backend + Vite/React frontend.

## Architecture

```
Backend (FastAPI)          Frontend (Vite/React)
┌──────────────┐          ┌──────────────────┐
│  api.py      │◄────────►│  Dashboard       │
│  /api/health │  REST    │  Recommend       │
│  /api/recommend         │  Sentiment       │
│  /api/sentiment         │  Analytics       │
│  /api/movies            │                  │
│  /api/genres            │  lucide-react    │
│  /api/stats             │  react-router    │
└──────────────┘          └──────────────────┘
```

## Folder Structure

| Path | Purpose |
|------|---------|
| `config/config.yaml` | Single source of truth for all settings |
| `src/movie_recommender/` | ML package (config, data, train, predict, utils) |
| `api.py` | FastAPI REST backend |
| `main.py` | CLI with argparse subcommands |
| `frontend/` | Vite + React frontend |
| `frontend/src/api/` | API client layer |
| `frontend/src/pages/` | Dashboard, Recommend, Sentiment, Analytics |
| `tests/` | 24 pytest tests |
| `notebooks/` | EDA + Training notebooks |
| `template.py` | Project scaffold generator |

## Quick Start

```bash
# 1. Install Python dependencies
pip install fastapi uvicorn numpy pandas scikit-learn scipy nltk joblib pyyaml matplotlib seaborn

# 2. Train models
python3 main.py train

# 3. Start backend
python3 api.py
# Server runs at http://localhost:8000

# 4. Start frontend (separate terminal)
cd frontend
npm install
npm run dev
# App runs at http://localhost:3000

# 5. Open http://localhost:3000
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check + model status |
| GET | `/api/stats` | Dataset + model metrics |
| GET | `/api/movies?q=` | Autocomplete movie search |
| POST | `/api/recommend` | Get recommendations (hybrid/content/genre) |
| POST | `/api/sentiment` | Analyze review sentiment + confidence |
| GET | `/api/genres` | Genre distribution for charts |

## Recommendation Strategies

| Strategy | Description |
|----------|-------------|
| **hybrid** | 60% content similarity + 40% genre overlap |
| **content** | Pure TF-IDF cosine similarity |
| **genre** | 30% content + 70% genre overlap |

## CLI Usage

```bash
python3 main.py train              # Train both pipelines
python3 main.py train --tune       # Train with hyperparameter tuning
python3 main.py predict --text "awesome movie"
python3 main.py recommend --title "avatar"
python3 main.py eda
python3 main.py all
```

## Testing

```bash
pytest tests/ -v          # 24 unit tests
```

## Interview Highlights

- **Config-driven design**: zero magic numbers, all from config.yaml
- **Hybrid recommendation**: content + genre overlap scoring with explanations
- **Multiple strategies**: content, genre, hybrid -- compare approaches
- **Sentiment confidence**: decision function / predict_proba for confidence scores
- **Proper ML practice**: train/test split, multi-model comparison, hyperparameter tuning
- **Production-ready**: FastAPI with CORS, Vite proxy, Docker multi-stage build, health checks
