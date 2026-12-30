import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// No socket.io here. The executor has no socket layer -- this UI polls
// GET /runs/{id}, which returns the whole run, and diffs it.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5174,
    proxy: {
      '/agents': 'http://127.0.0.1:8002',
      '/runs': 'http://127.0.0.1:8002',
      '/workflows': 'http://127.0.0.1:8002',
      '/health': 'http://127.0.0.1:8002',
    },
  },
  build: { outDir: 'dist', sourcemap: true },
})
