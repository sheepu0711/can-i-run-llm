import { defineConfig } from 'vite';

export default defineConfig({
  build: {
    outDir: 'dist',
  },
  server: {
    port: 5173,
    // Khi chạy `npm run local` song song, /api/hardware sẽ được proxy sang server.js
    proxy: {
      '/api': 'http://localhost:3456',
    },
  },
});
