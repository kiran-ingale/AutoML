import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The proxy keeps browser requests same-origin, so the backend needs no CORS change.
const proxy = { "/api": { target: "http://127.0.0.1:8000", rewrite: (p: string) => p.replace(/^\/api/, "") } };
export default defineConfig({ plugins: [react()], server: { proxy }, preview: { proxy } });
