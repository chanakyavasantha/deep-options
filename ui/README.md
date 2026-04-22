# DeepOptions Next.js Dashboard (Deliverable 3)

This dashboard is the primary D3 interface and now uses live FastAPI data.

## Run

1. Start backend:

```bash
cd ../backend
uvicorn main:app --reload --port 8000
```

2. Start dashboard:

```bash
npm install
npm run dev
```

3. Open `http://localhost:3000`.

## Live Data Endpoints

- `GET /api/training/status`
- `POST /api/training/start`
- `POST /api/training/stop`
- `GET /api/portfolio/metrics`
- `GET /api/portfolio/equity`
- `GET /api/portfolio/trades`

## UX Improvements in D3

- Replaced placeholder metrics/chart/trades with real API data.
- Added training controls in Config tab.
- Added loading/error/empty states.
- Added polling-based status badge (`idle/running/done/error`).
