# Rewind AI — frontend

React 19 + TypeScript + Vite + Tailwind CSS 4.

```bash
npm install
npm run dev      # http://localhost:5173 — start the backend first (port 5050)
npm run build    # static files in dist/
```

The API address defaults to the same origin (`/api`, proxied by Vite in development).
For separate hosting, build with `VITE_API_URL=https://your-backend npm run build`.

Details: [../docs/phase3_frontend.md](../docs/phase3_frontend.md).
