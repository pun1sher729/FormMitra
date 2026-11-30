import { defineConfig } from "vite";

// The UI calls relative /api/* URLs. In dev, forward them to the FastAPI
// backend (uvicorn on port 7860). In production the backend serves dist/.
export default defineConfig({
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:7860",
        changeOrigin: true,
      },
    },
  },
});
