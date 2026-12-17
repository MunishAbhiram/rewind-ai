import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// In development, /api is proxied to the Flask backend, so no CORS setup is needed.
// For a separately hosted frontend, set VITE_API_URL at build time (see src/lib/api.ts).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { '/api': { target: 'http://127.0.0.1:5050', changeOrigin: true } },
  },
})
