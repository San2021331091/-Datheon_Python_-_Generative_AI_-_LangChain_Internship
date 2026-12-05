import tailwindcss from "@tailwindcss/vite";

const BACKEND_URL = process.env.BACKEND_URL || "http://127.0.0.1:8000";

export default defineNuxtConfig({
  compatibilityDate: "2025-07-15",
  devtools: { enabled: false },
  modules: ["shadcn-nuxt"],
  css: ["~/assets/css/tailwind.css"],
  vite: {
    plugins: [tailwindcss()],
  },
  shadcn: {
    prefix: "",
    componentDir: "@/components/ui",
  },
  routeRules: {
    "/backend-api/**": {
      proxy: `${BACKEND_URL}/api/**`,
    },
  },
  app: {
    head: {
      title: "DocuMind RAG Workbench — Document Question Answering",
      meta: [
        {
          name: "description",
          content:
            "Upload PDF and plain-text documents, build vector embeddings with ChromaDB or local vector search, and ask grounded questions with source citations.",
        },
      ],
    },
  },
});
