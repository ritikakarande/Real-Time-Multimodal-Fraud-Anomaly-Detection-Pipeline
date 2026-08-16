import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
  },
  build: {
    // Recharts is a large single dependency; this keeps the build output clean.
    chunkSizeWarningLimit: 900,
  },
});
