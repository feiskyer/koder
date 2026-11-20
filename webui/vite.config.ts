import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The built client ships inside the Python package; `koder web` serves it.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../koder_agent/web/static",
    emptyOutDir: true,
    sourcemap: false,
    target: "es2022",
    chunkSizeWarningLimit: 900,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:7654", ws: true, changeOrigin: false },
    },
  },
});
