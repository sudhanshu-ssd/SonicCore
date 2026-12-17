import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const BACKEND_HTTP = process.env.SONICCORE_BACKEND_URL || "http://127.0.0.1:8000";
const BACKEND_WS = BACKEND_HTTP.replace(/^http/i, "ws");

export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          livekit: ["livekit-client"],
          react: ["react", "react-dom", "lucide-react"],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: BACKEND_HTTP,
        changeOrigin: true,
      },
      "/health": {
        target: BACKEND_HTTP,
        changeOrigin: true,
      },
      "/ws": {
        target: BACKEND_WS,
        ws: true,
        changeOrigin: true,
      },
    },
  },
});
