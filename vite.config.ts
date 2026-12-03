import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api/lhm': {
        target: 'http://127.0.0.1:30021',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api\/lhm/, ''),
      },
      '/ws/lhm': {
        target: 'ws://127.0.0.1:30021',
        ws: true,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/ws\/lhm/, '/ws/render'),
      },
    },
  },
});
