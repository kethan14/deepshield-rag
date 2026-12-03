// @lovable.dev/vite-tanstack-config already includes the following — do NOT add them manually
// or the app will break with duplicate plugins:
//   - TanStack devtools (dev-only, first), tanstackStart, viteReact, tailwindcss, tsConfigPaths,
//     nitro (build-only using cloudflare as a default target), VITE_* env injection, @ path alias,
//     React/TanStack dedupe, error logger plugins, and sandbox detection (port/host/strictPort).
// You can pass additional config via defineConfig({ vite: { ... }, etc... }) if needed.
import { defineConfig } from "@lovable.dev/vite-tanstack-config";
import type { IncomingMessage } from "node:http";
import type { ConfigEnv } from "vite";

export default (env: ConfigEnv) => {
  const assistantDemo = env.command === "serve" && !env.isPreview && env.mode === "assistant-demo";

  return defineConfig({
    tanstackStart: {
      // Use src/server.ts as the SSR entry, including for Nitro builds.
      server: { entry: "server" },
    },
    ...(assistantDemo && {
      vite: {
        server: {
          cors: false,
          proxy: {
            "^/api/v1/assistant/query/c1$": {
              target: "http://127.0.0.1:8000",
              changeOrigin: true,
              bypass(request: IncomingMessage) {
                if (
                  request.method !== "POST" ||
                  request.headers.origin !== "http://127.0.0.1:5173" ||
                  request.headers["content-type"] !== "application/json"
                ) {
                  return false;
                }
                return undefined;
              },
            },
          },
        },
      },
    }),
  })(env);
};
