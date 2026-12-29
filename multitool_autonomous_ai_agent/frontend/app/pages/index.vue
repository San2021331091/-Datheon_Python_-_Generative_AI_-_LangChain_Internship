<script setup lang="ts">
const question = ref("");
const answer = ref("");
const trace = ref<string[]>([]);
const errorMessage = ref("");
const isSending = ref(false);
const apiBase = useRuntimeConfig().public.apiBase.replace(/\/+$/, "");

const examples = [
  "What is 125 * 8?",
  "Read sample.txt and tell me when the garden opens.",
  "Search the web for the latest Python release and cite sources.",
];

async function askAgent(value = question.value) {
  const prompt = value.trim();
  if (!prompt || isSending.value) return;

  question.value = prompt;
  answer.value = "";
  trace.value = [];
  errorMessage.value = "";
  isSending.value = true;

  try {
    const response = await fetch(`${apiBase}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: prompt }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || `Request failed (${response.status}).`);
    }
    answer.value = payload.answer;
    trace.value = payload.trace;
  } catch (error) {
    errorMessage.value =
      error instanceof Error ? error.message : "The request could not be completed.";
  } finally {
    isSending.value = false;
  }
}
</script>

<template>
  <main class="page-shell">
    <header class="topbar">
      <a class="brand" href="/">
        <span class="brand-mark">R</span>
        <span>Research Agent</span>
      </a>
      <span class="status"><i /> OpenRouter · Tool calling</span>
    </header>

    <section class="hero">
      <p class="eyebrow">YOUR DOCUMENTS, THE WEB, AND THE RIGHT TOOLS</p>
      <h1>Ask. Explore. <span>Get grounded answers.</span></h1>
      <p class="intro">
        Search the web, run calculations, or ask questions about files in the
        read-only workspace.
      </p>

      <form class="composer" @submit.prevent="askAgent()">
        <textarea
          v-model="question"
          aria-label="Your question"
          placeholder="What would you like to find out?"
          rows="3"
          :disabled="isSending"
          @keydown.ctrl.enter.prevent="askAgent()"
          @keydown.meta.enter.prevent="askAgent()"
        />
        <div class="composer-footer">
          <span>Ctrl/⌘ + Enter to ask</span>
          <button type="submit" :disabled="!question.trim() || isSending">
            {{ isSending ? "Working…" : "Ask agent" }}
            <span aria-hidden="true">↗</span>
          </button>
        </div>
      </form>

      <div class="examples">
        <span>TRY</span>
        <button
          v-for="example in examples"
          :key="example"
          type="button"
          :disabled="isSending"
          @click="askAgent(example)"
        >
          {{ example }}
        </button>
      </div>

      <p v-if="errorMessage" class="error" role="alert">{{ errorMessage }}</p>
      <p v-if="isSending" class="loading" role="status">
        The agent is working through your request…
      </p>

      <section v-if="answer" class="answer-card" aria-live="polite">
        <div class="section-label"><span class="spark">✦</span> ANSWER</div>
        <p class="answer-text">{{ answer }}</p>
      </section>

      <section v-if="trace.length" class="trace-card">
        <div class="section-label">TOOL ACTIVITY</div>
        <div v-for="(event, index) in trace" :key="index" class="trace-event">
          <pre>{{ event }}</pre>
        </div>
      </section>
    </section>

    <footer>
      <span>Responses are grounded in tool results where available.</span>
      <span>Private model reasoning is never displayed.</span>
    </footer>
  </main>
</template>

<style>
:root {
  color-scheme: dark;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: radial-gradient(900px 450px at 15% -10%,rgba(34,197,94,.16),transparent),radial-gradient(700px 350px at 90% 0,rgba(59,130,246,.14),transparent),#0c0f12;
  color: #eef1f0;
  font-synthesis: none;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  min-width: 320px;
  min-height: 100vh;
  background:
    radial-gradient(ellipse at 50% 20%, rgba(45, 98, 79, 0.13), transparent 43%),
    #0c0f12;
}

button, textarea { font: inherit; }
button { cursor: pointer; }

.page-shell { min-height: 100vh; display: flex; flex-direction: column; }
.topbar {
  height: 72px;
  width: min(1120px, calc(100% - 48px));
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid #202724;
}
.brand { display: flex; gap: 10px; align-items: center; color: #edf2ef; font-weight: 650; text-decoration: none; }
.brand-mark {
  display: grid;
  place-items: center;
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: #b7f36a;
  color: #152014;
  font-weight: 800;
}
.status { color: #a4b0aa; font-size: 13px; display: flex; gap: 8px; align-items: center; }
.status i { width: 7px; height: 7px; border-radius: 50%; background: #a8ed69; box-shadow: 0 0 12px #a8ed6980; }
.hero { width: min(800px, calc(100% - 40px)); margin: 98px auto 80px; flex: 1; }
.eyebrow, .section-label { color: #a7e976; font-size: 11px; font-weight: 750; letter-spacing: 0.14em; }
h1 { margin: 20px 0 14px; font-size: clamp(36px, 6vw, 58px); letter-spacing: -0.055em; line-height: 1.08; }
h1 span { color: #a8ed69; }
.intro { color: #a1aaa5; line-height: 1.7; max-width: 590px; font-size: 16px; }
.composer {
  margin-top: 34px;
  padding: 14px;
  border: 1px solid #343d37;
  border-radius: 16px;
  background: rgba(20, 25, 23, 0.95);
  box-shadow: 0 18px 70px #00000035;
}
.composer:focus-within { border-color: #8dbd61; }
.composer textarea { width: 100%; resize: vertical; min-height: 72px; border: 0; outline: 0; background: transparent; color: #eef1f0; line-height: 1.6; padding: 8px; }
.composer textarea::placeholder { color: #6f7a73; }
.composer-footer { display: flex; align-items: center; justify-content: space-between; padding: 8px 4px 0 8px; color: #77827a; font-size: 12px; }
.composer-footer button {
  border: 0;
  border-radius: 10px;
  padding: 11px 15px;
  color: #172011;
  background: #b7f36a;
  font-weight: 750;
}
.composer-footer button:disabled { opacity: 0.45; cursor: not-allowed; }
.composer-footer button span { margin-left: 8px; }
.examples { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; align-items: center; }
.examples > span { color: #69756e; letter-spacing: 0.1em; font-size: 10px; font-weight: 700; margin-right: 3px; }
.examples button { color: #aeb8b1; background: #131816; border: 1px solid #29312d; border-radius: 999px; padding: 8px 11px; font-size: 11px; }
.examples button:hover:not(:disabled) { border-color: #789a5b; color: #d7e5d8; }
.examples button:disabled { opacity: 0.5; cursor: wait; }
.answer-card, .trace-card { margin-top: 28px; padding: 22px; background: #141916; border: 1px solid #29332d; border-radius: 15px; }
.section-label { color: #9bab9f; }
.spark { color: #b7f36a; font-size: 16px; margin-right: 5px; }
.answer-text { white-space: pre-wrap; line-height: 1.75; color: #e3e9e4; margin: 16px 0 0; }
.trace-event { margin-top: 14px; padding: 13px 15px; background: #0e1210; border: 1px solid #222b25; border-radius: 10px; }
.trace-event pre { white-space: pre-wrap; overflow-wrap: anywhere; color: #b6c2b9; font: 12px/1.65 ui-monospace, SFMono-Regular, Consolas, monospace; margin: 0; }
.error { margin-top: 20px; padding: 13px 15px; border: 1px solid #703c3c; border-radius: 10px; color: #ffb8ae; background: #251615; }
.loading { color: #a8ed69; font-size: 13px; margin-top: 20px; }
footer {
  display: flex;
  justify-content: space-between;
  gap: 20px;
  width: min(1120px, calc(100% - 48px));
  margin: 0 auto;
  padding: 20px 0 26px;
  border-top: 1px solid #202724;
  color: #657069;
  font-size: 11px;
}

@media (max-width: 640px) {
  .topbar, footer { width: calc(100% - 32px); }
  .hero { margin-top: 66px; width: calc(100% - 32px); }
  .status { font-size: 11px; }
  footer { flex-direction: column; }
  .examples { align-items: flex-start; }
}
</style>
