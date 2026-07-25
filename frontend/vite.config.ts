/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

/**
 * Vite configuration.
 *
 * The dev server binds `127.0.0.1` rather than Vite's default `localhost`
 * for the same reason `scripts/run_backend.sh` does: this interface sends the
 * user's unsanitized text to the API on every keystroke, and neither half of
 * the pair should be reachable from the local network by default. The port is
 * fixed at 5173 and `strictPort` refuses to drift to 5174, because the API's
 * `CORS_ORIGINS` names 5173 explicitly -- a silent port bump would produce a
 * CORS failure that looks like a bug in the backend.
 *
 * There is deliberately no proxy to the API. Talking to it cross-origin is what
 * exercises the real CORS policy in development, so a misconfigured origin list
 * fails here rather than on the first machine that runs the two apart.
 */
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
  },
  test: {
    environment: "jsdom",
    setupFiles: ["./vitest.setup.ts"],
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
    restoreMocks: true,
  },
});
