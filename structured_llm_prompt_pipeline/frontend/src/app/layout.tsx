import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DocuSchema AI — Structured LLM Document Analysis",
  description:
    "AI-powered invoice and resume extraction using Google Gemini, OpenRouter, parameterized prompts, FastAPI, and Pydantic v2.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col font-sans">{children}</body>
    </html>
  );
}
