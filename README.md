# LinguaLive — Real-Time Multilingual Speech-to-Text Application

LinguaLive is a full-stack, production-oriented SaaS web application for near-real-time multilingual speech-to-text transcription, designed specifically to preserve **Hindi-English mixed speech (code-switching)** without forced translation.

Built with **React, TypeScript, Vite, Tailwind CSS, FastAPI, WebSockets, PostgreSQL, Alembic, and self-hosted Faster-Whisper**.

---

## Table of Contents

- [Features](#features)
- [Technology Stack](#technology-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Environment Configuration](#environment-configuration)
- [Database Setup & Migrations](#database-setup--migrations)
- [AI Model Setup (Faster-Whisper)](#ai-model-setup-faster-whisper)
- [Running Locally](#running-locally)
- [Testing & Validation](#testing--validation)
- [Deployment (Vercel + Render + Neon)](#deployment-vercel--render--neon)
- [Screenshots](#screenshots)

---

## Features

- **Live Microphone Speech Recognition**: Captures browser audio with the `MediaRecorder` API and streams binary chunks over authenticated WebSockets to FastAPI.
- **Multilingual & Code-Switching Preservation**: Uses multilingual Faster-Whisper (`task="transcribe"`) with automatic language detection (`Auto-Detect`, plus optional `hi` / `en` hints) to preserve mixed Hindi (`हिन्दी`) and English words side-by-side without translating.
- **Sliding-Window Stabilization**: Uses Silero VAD (`vad_filter=True`) and segment-boundary confirmation (`confirmed_text` + live `interim_text`) so words are not dropped or duplicated across chunk boundaries.
- **Studio Controls & Resilience**: Start, Pause, Resume, Stop, accurate active-duration timer, Web Audio API live waveform canvas, microphone permission diagnostics, WebSocket heartbeat, automatic exponential-backoff reconnection, and single-save idempotency.
- **Full CRUD & History Management**: Save transcriptions to PostgreSQL, view dashboard activity metrics, search by title or transcript content, filter by detected language, sort, paginate, edit inline, copy, and delete.
- **JWT Authentication & Data Isolation**: Passwords hashed with `bcrypt`, stateless JWT Bearer authentication, and strict user ownership enforcement on every REST and WebSocket endpoint.
- **Modern Responsive UI**: Clean SaaS workspace with light, dark, and system themes across desktop, tablet, and mobile viewports.

---

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, React Router v6, Lucide React |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, WebSockets, SQLAlchemy 2.0, Pydantic v2 |
| **AI Speech Engine** | Faster-Whisper (CTranslate2 `int8`), Silero VAD (ONNX Runtime), PyAV (`av`) |
| **Database & Migrations** | PostgreSQL, psycopg3, Alembic |
| **Authentication** | JWT (`PyJWT`), `bcrypt` password hashing |
| **Deployment Targets** | Vercel (Frontend), Render (Backend), Neon (Managed PostgreSQL) |

---

## Architecture

```text
+-------------------------------------------------------------------+
|                      React + TypeScript Client                    |
|  MediaRecorder (1s WebM/Opus chunks) + Web Audio AnalyserNode     |
+---------------------------------+---------------------------------+
                                  |
            Binary Audio Chunks   |  JSON Control (auth/pause/resume/stop)
            WSS /api/ws/transcribe (first-frame JWT auth)
                                  v
+-------------------------------------------------------------------+
|                         FastAPI Backend                           |
|  1. Validate JWT & open StreamingTranscriptionSession             |
|  2. Incremental WebM/Opus -> 16kHz Mono Float32 PCM via PyAV      |
|  3. Bounded ThreadPoolExecutor runs Faster-Whisper + Silero VAD   |
|  4. Segment-boundary confirmation emits confirmed + interim text  |
+---------------------------------+---------------------------------+
                                  |
             REST CRUD (/api/auth/*, /api/transcriptions/*)
                                  v
+-------------------------------------------------------------------+
|                   PostgreSQL (Local or Neon SSL)                  |
|         users (id, name, email, password_hash, ...)               |
|         transcriptions (id, user_id, title, transcript, ...)      |
+-------------------------------------------------------------------+
```

### Why Chunk-Based Sliding-Window Streaming?

Faster-Whisper is an encoder-decoder model rather than a frame-by-frame transducer. Sending isolated 1-second chunks blindly cuts words at chunk boundaries and drops sentence context. LinguaLive decodes the growing WebM/Opus stream via PyAV, processes an active sliding window `[window_start_sec : end]` with `vad_filter=True`, commits completed segments at natural boundaries once stabilized across passes, and executes a final unclipped pass on `stop`.

---

## Project Structure

```text
Procucev-AI-Assignment/
├── .env.example
├── .gitignore
├── render.yaml
├── README.md
├── backend/
│   ├── alembic/
│   │   ├── env.py
│   │   ├── script.py.mako
│   │   └── versions/
│   │       └── 20261209_0001_initial_schema.py
│   ├── app/
│   │   ├── api/
│   │   │   ├── deps.py
│   │   │   └── routes/
│   │   │       ├── auth.py
│   │   │       ├── health.py
│   │   │       ├── transcriptions.py
│   │   │       └── ws.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   ├── database.py
│   │   │   └── security.py
│   │   ├── models/
│   │   │   ├── transcription.py
│   │   │   └── user.py
│   │   ├── schemas/
│   │   │   ├── auth.py
│   │   │   ├── health.py
│   │   │   └── transcription.py
│   │   ├── services/
│   │   │   ├── audio_decoder.py
│   │   │   ├── auth_service.py
│   │   │   ├── speech_service.py
│   │   │   └── transcription_service.py
│   │   └── main.py
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_auth.py
│   │   ├── test_transcriptions.py
│   │   └── test_websocket_and_audio.py
│   ├── alembic.ini
│   ├── Dockerfile
│   ├── pytest.ini
│   ├── requirements.txt
│   └── requirements-dev.txt
└── frontend/
    ├── src/
    │   ├── api/
    │   │   └── client.ts
    │   ├── components/
    │   │   ├── layout/
    │   │   ├── transcription/
    │   │   └── ui/
    │   ├── context/
    │   ├── pages/
    │   ├── types/
    │   ├── utils/
    │   ├── App.tsx
    │   └── main.tsx
    ├── index.html
    ├── package.json
    ├── tailwind.config.js
    ├── tsconfig.json
    ├── vercel.json
    └── vite.config.ts
```

---

## Prerequisites

- **Python**: 3.11 or newer
- **Node.js**: 20+ (with `npm`)
- **PostgreSQL**: 15+ (local PostgreSQL or a managed Neon PostgreSQL database)
- **Note on FFmpeg**: No separate system FFmpeg binary is required because `av` (PyAV) bundles FFmpeg audio codecs directly.

---

## Environment Configuration

1. Copy `.env.example` into `backend/.env`:

   ```bash
   cp .env.example backend/.env
   ```

2. Generate a secure JWT signing key:

   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```

3. Update `backend/.env` with your PostgreSQL connection string (`DATABASE_URL`), `JWT_SECRET_KEY`, and allowed `CORS_ORIGINS`.

> **Security Note**: Never commit `.env` files, database passwords, or JWT secrets. In production (`APP_ENV=production`), the backend refuses to start if `JWT_SECRET_KEY` is missing or left as a placeholder.

---

## Database Setup & Migrations

Ensure PostgreSQL is running and create the database:

```sql
CREATE DATABASE lingualive;
```

Run Alembic migrations from `backend/`:

```bash
cd backend
alembic upgrade head
```

`app/core/config.py` and `alembic/env.py` automatically normalize `postgres://` and `postgresql://` connection strings to `postgresql+psycopg://` for SQLAlchemy + psycopg3 compatibility.

---

## AI Model Setup (Faster-Whisper)

Faster-Whisper automatically downloads and caches the configured multilingual model from HuggingFace into `WHISPER_CACHE_DIR` on first startup (when `WHISPER_PRELOAD_ON_STARTUP=true`).

### Selecting the Right Model for Hosting Resources

Measured local process memory footprints on Python 3.11 (`int8` quantization):

| Model Size | Compute Type | Loaded RSS (Model Only) | Measured Peak Working Set | Recommended Hosting Tier |
| --- | --- | --- | --- | --- |
| `base` | `int8` | ~186 MB | ~327 MB (+ ~94 MB FastAPI baseline) | Minimum 512 MB–1 GB RAM (single-user low concurrency; not verified on Render 0.1 CPU Free tier) |
| `small` | `int8` | ~324 MB | ~669 MB (+ ~94 MB FastAPI baseline) | **Recommended: Render Standard (2 GB RAM, 1 CPU)** or local dev — strongest Hindi-English code-switching |
| `medium` | `int8` | ~1.0 GB+ | ~1.8 GB+ | 4 GB+ RAM CPU or GPU servers |

> **Important Hosting Note**: Do **not** deploy `small` (`int8`) on a 512 MB RAM tier (its ~669 MB peak working set will exceed 512 MB and trigger OOM). The included `render.yaml` Blueprint is configured with `plan: standard` and `WHISPER_MODEL_SIZE=base`. Render Free (`0.1 CPU`, `512 MB RAM`) is a constrained testing environment and has not been verified for real-time Faster-Whisper WebSocket transcription. Although `base` has a lower memory footprint, limited CPU resources may affect transcription speed and responsiveness.

### Model Configuration Defaults

The model defaults differ by environment:

- **Local development (`.env.example`)**: `WHISPER_MODEL_SIZE=small`.
- **Render Blueprint (`render.yaml`)**: `WHISPER_MODEL_SIZE=base`, `WHISPER_DEVICE=cpu`, and `WHISPER_COMPUTE_TYPE=int8`.
- **Free-tier testing**: `base` has a lower memory footprint than `small`, but available CPU resources can still limit real-time inference performance.

The actual environment variables configured in your hosting provider take precedence over the example defaults.

---

## Running Locally

### 1. Backend

```bash
cd backend
python -m venv .venv

# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

pip install -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs are available at `http://localhost:8000/docs` and health status at `http://localhost:8000/api/health`.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. In local development, Vite proxies `/api` HTTP and WebSocket requests directly to `http://127.0.0.1:8000`.

---

## Testing & Validation

### Backend Tests

```bash
cd backend
pytest -v
```

Covers:

- User registration, bcrypt password hashing, login, JWT validation, and profile updates.
- Transcription CRUD, search, language filtering, sorting, pagination, dashboard stats, and single-save idempotency.
- Strict cross-user data isolation (HTTP `404` on foreign records).
- WebSocket authentication enforcement, chunked WebM/Opus decoding via PyAV, sliding-window prefix stabilization, pause/resume/stop lifecycle, and corrupt/empty audio error handling.

### Frontend Type Check & Production Build

```bash
cd frontend
npm run build
```

---

## Deployment (Vercel + Render + Neon)

### 1. Database on Neon PostgreSQL

1. Create a free PostgreSQL project on [Neon](https://neon.tech).
2. Copy the pooled or direct connection string (`postgresql://USER:PASSWORD@HOST/DB?sslmode=require`).

### 2. Backend on Render

1. Connect your GitHub repository to [Render](https://render.com). You can use the included `render.yaml` Blueprint or configure a Web Service manually with Root Directory `backend`.
2. Set Build Command: `pip install -r requirements.txt`.
3. Set Start Command: `alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
4. Set Health Check Path: `/api/health`.
5. Configure the following environment variables:

   - `APP_ENV=production`
   - `DATABASE_URL=<Neon connection string>`
   - `JWT_SECRET_KEY=<generated 48+ character random secret>`
   - `CORS_ORIGINS=https://your-app.vercel.app`
   - `WHISPER_MODEL_SIZE=base` (matches the included `render.yaml` Blueprint).
   - `WHISPER_DEVICE=cpu`
   - `WHISPER_COMPUTE_TYPE=int8`
   - `WHISPER_CPU_THREADS=2`
   - `WHISPER_PRELOAD_ON_STARTUP=true`
   - `WHISPER_CACHE_DIR=/tmp/whisper_models`

**Hosting plan considerations:**

- The included Blueprint specifies `plan: standard`. Check the current Render pricing and resource allocation before deploying it.
- If using Render Free, select the `base` model and understand that the available CPU and memory may not provide reliable real-time transcription performance.
- Do not select `small` on a 512 MB RAM instance because its measured peak memory requirement exceeds that limit.
- Model selection, CPU allocation, memory availability, and concurrent users all affect transcription performance.

### 3. Frontend on Vercel

1. Import the repository into [Vercel](https://vercel.com) with Root Directory set to `frontend`.
2. `frontend/vercel.json` is included to handle client-side React Router rewrites.
3. Add the following environment variables:

   - `VITE_API_URL=https://your-lingualive-backend.onrender.com`
   - `VITE_WS_URL=wss://your-lingualive-backend.onrender.com`

4. Deploy and update `CORS_ORIGINS` on Render to match your exact Vercel domain.

---

## Screenshots

Replace these placeholders with actual captured screenshots after deploying or running locally.

| View | Preview |
| --- | --- |
| **Landing Page** | ![Landing Page](docs/screenshots/landing-page.png) |
| **Dashboard Overview** | ![Dashboard](docs/screenshots/dashboard.png) |
| **Live Transcription Studio** | ![Live Transcription](docs/screenshots/live-transcription.png) |
| **Transcription History** | ![Transcription History](docs/screenshots/history.png) |
| **Transcription Details & Editor** | ![Transcription Details](docs/screenshots/details.png) |
| **Dark Theme Settings** | ![Settings Dark Mode](docs/screenshots/settings-dark.png) |
