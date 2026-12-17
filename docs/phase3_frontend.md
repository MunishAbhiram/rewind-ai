# Rewind AI — Phase 3: Frontend

*Status: complete. Tested in a browser against the real backend and models: upload, restore, compare, zoom, damage map, manual marking, colorize retry, download, history, delete, error and offline states, and the mobile layout.*

**Stack:** React 19, TypeScript, Vite 8, Tailwind CSS 4. Fonts are self-hosted (Inter and Cormorant Garamond via `@fontsource`), so the app makes no external font requests. There is no router or icon library dependency; both are a few lines of code in the project.

## 1. Files

| File | Purpose |
|---|---|
| `src/App.tsx` | Header (branding and backend status) and page switching |
| `src/index.css` | Theme: charcoal and near-black, muted gold, warm ivory; panels, buttons, animations |
| `src/lib/api.ts` | Typed API client; `VITE_API_URL` for a separately hosted frontend |
| `src/lib/hooks.ts` | `useHealth` (backend/model status polling) and `useProject` (progress polling while restoring) |
| `src/lib/router.ts` | Hash routing: `#/` is the dashboard, `#/p/<id>` is the editor (works on any static host) |
| `src/lib/presets.ts` | The five quick-access tools, each a preset of restoration options |
| `src/pages/Dashboard.tsx` | Welcome, drag-and-drop upload, tools, recent restorations |
| `src/pages/Editor.tsx` | Viewer on the left; restore/download/reset, steps, settings and photo info on the right |
| `src/components/Viewer.tsx` | Comparison slider, zoom/pan, damage-map overlay, manual damage brush, scanning effect |
| `src/components/Controls.tsx` | Toggle, segmented control, step list, cards |
| `src/components/Dropzone.tsx`, `BackendStatus.tsx`, `StatusChip.tsx`, `Banner.tsx`, `Icon.tsx` | Smaller pieces |

## 2. Features

**Dashboard**
- Drag-and-drop or click-to-browse upload. The allowed formats and size limit come from `/api/health`.
- Five tool cards (Full restoration, Damage repair, Face restoration, Enhance & upscale, Colorize). Each one opens the file picker and pre-sets the editor's options.
- Recent restorations as cards with the restored thumbnail, status, size and age. You can delete one project or clear all history. Cards of running jobs refresh themselves.

**Editor**
- **View tabs:** Compare, Original, Restored, Damage map, Mark damage.
- **Comparison slider:** drag anywhere (or the handle) when not zoomed; the arrow keys also work on the handle.
- **Zoom and pan:** the mouse wheel zooms around the cursor, from 1× to 10× of the fitted size. Drag to pan, double-click or the fit button to reset. All layers share one transform, so the original, restored, mask and brush always line up.
- **Damage map:** the detector's mask is shown as a tinted overlay on the original.
- **Manual damage marking:** a brush and eraser with an adjustable size, and Clear. Hold Space to pan while painting. Marked areas are exported as a black-and-white mask at up to 2048 px and sent with the next restore. They are always repaired, even if automatic repair is turned off.
- **Settings:** Repair damage, Fix fading, Restore faces (with strength), Enhance detail (same size or 2×), Colorize (fast or high quality; the second shows "not downloaded" when its weights are missing). It warns you when you ask to colourise a photo that already has colour.
- **Progress:** a live percentage, a per-step status with what each step did and how long it took, and a scanning effect over the photo while it processes. It switches to Compare automatically when the restoration finishes.
- **Download** (`<name>_restored.png`), **Restore again** (retry with new settings), **Reset** (default settings and cleared marks), **Delete project**.
- **Photograph info:** original size, format and file size, black-and-white or colour, restored size, processing device, upload time.

**States handled:** backend offline (status pill, disabled upload, instructions), models loading or missing, upload rejected (the backend's message is shown), restoration failed or partially failed (error and warnings), project not found or expired, and reduced-motion preference.

## 3. Bugs found during browser testing and fixed

| Problem | Fix |
|---|---|
| The status pill stayed on "Loading models" forever, because it waited for the CPU-only upscaler, which never loads on a GPU | `/api/health` now returns the list of `required` models, and the frontend waits only for those |
| The page went blank when a newer frontend talked to an older backend without that field | The check tolerates the missing field |
| Settings switches had no accessible name (read as "on") | Added `role="switch"` and `aria-label` |
| Tailwind 4 refused `@apply` of the custom `btn` class | Component styles are declared with `@utility` |

## 4. Run

The backend must be running first (`cd backend && .venv/bin/python app.py`).

```bash
cd rewind-ai/frontend
npm install
npm run dev            # http://localhost:5173 (proxies /api to the backend on port 5050)
```

Production build: `npm run build` creates static files in `frontend/dist/`. If the frontend is served from a different origin than the backend, build it with `VITE_API_URL=https://<backend-address> npm run build`. The backend already allows cross-origin requests (`REWIND_CORS_ORIGINS`).

## 5. Limitations

- Pinch-to-zoom on touch screens isn't implemented; the zoom buttons work on mobile. Desktop was the priority.
- The browser test used a synthetic damaged portrait. Real scanned photographs come in Phase 4/5.
