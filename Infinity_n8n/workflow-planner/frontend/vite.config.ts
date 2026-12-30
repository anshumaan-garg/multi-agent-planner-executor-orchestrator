import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The socket is proxied in development so the browser sees one origin and CORS
// never enters the picture. In production FastAPI serves the built bundle, so
// there is only ever one origin anyway.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/socket.io': { target: 'http://127.0.0.1:8001', ws: true },
      '/health': 'http://127.0.0.1:8001',
      '/agents': 'http://127.0.0.1:8001',
      '/workflows': 'http://127.0.0.1:8001',
    },
  },
  build: { outDir: 'dist', sourcemap: true },
})
