# Deploying Sasya

Sasya is split into two deployable pieces:

| Piece | What | Where |
|-------|------|-------|
| **Frontend** | Static dashboard + landing (`sasya/web/`) | **Vercel** (static) |
| **Backend** | FastAPI API + EfficientNet-B4 model + Earth Engine | **A container host** (Hugging Face Spaces / Render / Railway / Fly.io) |

> **Why not the backend on Vercel?** Vercel serverless functions cap around 250 MB and have
> no persistent GPU/model storage. PyTorch + the 68 MB model exceed that. Use a container host.

The frontend calls the backend cross-origin. The backend already sends
`Access-Control-Allow-Origin: *` (no credentials), so no CORS changes are needed.

---

## 1 · Host the model weights (once)

The trained checkpoints are **not** in git (168 MB). Put `efficientnet_b4_plantvillage.pth`
somewhere the backend can download it at startup:

- Easiest: **GitHub Release** — go to the repo → Releases → draft a release → attach
  `sasya/models/efficientnet_b4_plantvillage.pth` → copy the asset download URL.
- Or a Hugging Face model repo (also gives a direct file URL).

You'll pass this URL to the backend as `MODEL_URL`. (Skip this and the app still runs —
the leaf scanner just reports "not enabled"; risk/recommend/economics/advisory/chat all work.)

---

## 2 · Deploy the backend

### Option A — Render (easiest for this monorepo)
1. render.com → New → **Web Service** → connect the GitHub repo.
2. **Root Directory:** `sasya`  ·  **Runtime:** Docker (it auto-detects `sasya/Dockerfile`).
3. Instance: at least **1 GB RAM** (torch needs headroom; free 512 MB is too small).
4. Environment variables (all optional):
   - `MODEL_URL` = the weights URL from step 1 (enables the leaf scanner)
   - `GEMINI_API_KEY` = enables the multilingual advisory + chatbot
   - `DATAGOV_API_KEY` = live Agmarknet mandi prices (else falls back to real MSP)
5. Deploy. Your API is at `https://<service>.onrender.com`. Check `/health` and `/docs`.

### Option B — Hugging Face Spaces (great for ML demos, free CPU)
1. huggingface.co → New Space → **SDK: Docker**.
2. Push the **contents of `sasya/`** into the Space repo (the `Dockerfile` must be at the
   Space root). Add this frontmatter to the Space `README.md`:
   ```
   ---
   title: Sasya API
   sdk: docker
   app_port: 7860
   ---
   ```
3. Space → Settings → **Secrets**: add `MODEL_URL`, `GEMINI_API_KEY`, `DATAGOV_API_KEY` as needed.
4. Your API is at `https://<user>-<space>.hf.space`.

Both hosts inject `$PORT` (HF uses 7860); the Dockerfile honors it.

### Live Sentinel-2 NDVI / SoilGrids soil (optional, advanced)
On a server there's no `gcloud` login, so use a **service account**:
- Create a GCP service account with Earth Engine access, download its JSON key.
- Add the JSON as a secret file on the host, then set:
  `EE_PROJECT=<your-ee-project>` and `EE_SERVICE_ACCOUNT_JSON=/path/to/key.json`.
- Without these, NDVI/soil gracefully fall back to a deterministic mock (the app never breaks).

---

## 3 · Deploy the frontend on Vercel

1. Point the frontend at your backend: edit **`sasya/web/config.js`**:
   ```js
   window.SASYA_API_BASE = "https://<your-backend-url>";   // Render or HF URL, no trailing slash
   ```
   Commit and push.
2. vercel.com → New Project → import the GitHub repo.
3. **Root Directory:** `sasya/web`  ·  **Framework Preset:** Other  ·  no build command.
4. Deploy. Your site is at `https://<project>.vercel.app` (landing at `/`, dashboard at `/app.html`).

That's it — the Vercel frontend now talks to your container backend.

---

## Environment variables (backend)

| Var | Purpose | If unset |
|-----|---------|----------|
| `MODEL_URL` | download EfficientNet-B4 weights at startup | leaf scanner disabled (rest works) |
| `GEMINI_API_KEY` | multilingual advisory + chatbot | rule-based offline fallback |
| `DATAGOV_API_KEY` | live Agmarknet mandi prices | falls back to real MSP 2024-25 |
| `EE_PROJECT` + `EE_SERVICE_ACCOUNT_JSON` | live Sentinel-2 NDVI + SoilGrids soil | deterministic mock fallback |
| `PORT` | listen port | injected by host (7860 default) |

## Quick local Docker test
```bash
cd sasya
docker build -t sasya .
docker run -p 7860:7860 -e MODEL_URL="<weights-url>" -e GEMINI_API_KEY="<key>" sasya
# open http://localhost:7860/  (backend also serves the UI at /ui)
```

## Single-host alternative (no Vercel)
The backend image includes `web/`, so the container already serves the full UI at `/ui`.
If you don't want a separate frontend, just deploy the backend and share its URL —
`config.js` stays empty (same-origin) and everything works from one host.
