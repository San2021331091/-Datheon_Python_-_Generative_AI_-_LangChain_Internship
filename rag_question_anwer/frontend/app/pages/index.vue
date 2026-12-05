<script setup lang="ts">
import { computed, nextTick, onMounted, ref } from "vue";
import {
  ArrowDown,
  ArrowRight,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  Clock3,
  CloudUpload,
  Database,
  File,
  Files,
  FileText,
  FolderOpen,
  Layers,
  LoaderCircle,
  Menu,
  MessageSquareText,
  Plus,
  Search,
  Send,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  X,
  Zap,
} from "lucide-vue-next";

type VectorStoreId = "chromadb" | "faiss" | "sqlite_numpy";
type SearchType = "similarity" | "mmr";
type ViewName = "ask" | "search" | "library";

interface VectorStoreOption {
  id: VectorStoreId;
  label: string;
  notes: string;
  available: boolean;
  unavailable_reason?: string | null;
}

interface ModelOption {
  id: string;
  label: string;
  provider: string;
  notes: string;
  configured: boolean;
  available: boolean;
  unavailable_reason?: string | null;
}

interface HealthInfo {
  status: string;
  gemini_api_configured: boolean;
  openrouter_api_configured: boolean;
  default_llm_model: string;
  default_embedding_model: string;
  default_vector_store: VectorStoreId;
  supported_vector_stores: VectorStoreOption[];
  supported_file_types: string[];
  max_upload_mb: number;
  indexed_documents_count: number;
  total_chunks_count: number;
}

interface ModelsInfo {
  default_llm_model: string;
  default_embedding_model: string;
  default_vector_store: VectorStoreId;
  llm_models: ModelOption[];
  embedding_models: ModelOption[];
  vector_stores: VectorStoreOption[];
  openrouter_catalog_status: string;
}

interface IndexedDocument {
  document_id: string;
  filename: string;
  file_type: "pdf" | "txt";
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  chunk_size: number;
  chunk_overlap: number;
  vector_store: VectorStoreId;
  embedding_model: string;
  uploaded_at: string;
  preview_text: string;
}

interface ExampleDocument {
  id: string;
  title: string;
  filename: string;
  file_type: "pdf" | "txt";
  description: string;
  size_bytes: number;
}

interface RetrievedChunk {
  source_index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number | null;
  chunk_index: number;
  score: number;
  content: string;
  metadata: Record<string, unknown>;
}

interface ChatMessage {
  id: number;
  role: "user" | "assistant";
  content: string;
  sources?: RetrievedChunk[];
  grounded?: boolean;
  insufficient_context?: boolean;
  error?: boolean;
  meta?: string;
}

interface ToastMessage {
  id: number;
  title: string;
  detail?: string;
  tone: "success" | "error" | "info";
}

const API_ROOT = "/backend-api";

const view = ref<ViewName>("ask");
const health = ref<HealthInfo | null>(null);
const models = ref<ModelsInfo | null>(null);
const documents = ref<IndexedDocument[]>([]);
const examples = ref<ExampleDocument[]>([]);
const messages = ref<ChatMessage[]>([]);
const searchResults = ref<RetrievedChunk[]>([]);
const searchHasRun = ref(false);
const selectedDocumentIds = ref<string[]>([]);
const selectedVectorStore = ref<VectorStoreId>("chromadb");
const selectedEmbeddingModel = ref("");
const selectedLlmModel = ref("");
const searchType = ref<SearchType>("similarity");
const composerText = ref("");
const chunkSize = ref(1000);
const chunkOverlap = ref(200);
const topK = ref(4);
const scoreThreshold = ref(0);
const isLoading = ref(true);
const isUploading = ref(false);
const isAsking = ref(false);
const isSearching = ref(false);
const loadingExampleId = ref("");
const deletingDocumentId = ref("");
const dragActive = ref(false);
const advancedUploadOpen = ref(false);
const settingsOpen = ref(false);
const mobileSidebarOpen = ref(false);
const pageError = ref("");
const fileInput = ref<HTMLInputElement | null>(null);
const conversationEl = ref<HTMLElement | null>(null);
const toasts = ref<ToastMessage[]>([]);

let nextMessageId = 1;
let nextToastId = 1;

const activeLlm = computed(() =>
  models.value?.llm_models.find((model) => model.id === selectedLlmModel.value),
);
const activeEmbedding = computed(() =>
  models.value?.embedding_models.find((model) => model.id === selectedEmbeddingModel.value),
);
const activeVectorStore = computed(() =>
  models.value?.vector_stores.find((store) => store.id === selectedVectorStore.value),
);
const totalChunks = computed(() =>
  documents.value.reduce((total, document) => total + document.chunk_count, 0),
);
const selectedCount = computed(() =>
  selectedDocumentIds.value.length === 0 ? documents.value.length : selectedDocumentIds.value.length,
);
const currentViewTitle = computed(() => {
  if (view.value === "library") return "Knowledge base";
  if (view.value === "search") return "Search chunks";
  return "Ask documents";
});
const canSubmit = computed(
  () => Boolean(composerText.value.trim()) && !isAsking.value && !isSearching.value,
);
const llmReady = computed(() => activeLlm.value?.configured === true);
const embeddingReady = computed(() => activeEmbedding.value?.configured === true);

async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_ROOT}${path}`, init);
  const payload = (await response.json().catch(() => null)) as
    | { detail?: string | Array<{ msg?: string }>; message?: string }
    | T
    | null;

  if (!response.ok) {
    const detail = payload && "detail" in payload ? payload.detail : undefined;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).filter(Boolean).join(" ")
      : detail || (payload && "message" in payload ? payload.message : undefined);
    throw new Error(typeof message === "string" ? message : `Request failed (${response.status}).`);
  }

  return payload as T;
}

function notify(title: string, tone: ToastMessage["tone"] = "info", detail?: string) {
  const toast: ToastMessage = { id: nextToastId++, title, tone, detail };
  toasts.value.push(toast);
  window.setTimeout(() => {
    toasts.value = toasts.value.filter((item) => item.id !== toast.id);
  }, 4400);
}

function dismissToast(id: number) {
  toasts.value = toasts.value.filter((toast) => toast.id !== id);
}

function setModelDefaults(data: ModelsInfo) {
  models.value = data;
  selectedVectorStore.value = data.default_vector_store;

  const defaultEmbedding = data.embedding_models.find(
    (model) => model.id === data.default_embedding_model && model.available,
  );
  const configuredEmbedding = data.embedding_models.find((model) => model.available && model.configured);
  const availableEmbedding = data.embedding_models.find((model) => model.available);
  selectedEmbeddingModel.value =
    defaultEmbedding?.configured
      ? defaultEmbedding.id
      : configuredEmbedding?.id || defaultEmbedding?.id || availableEmbedding?.id || data.default_embedding_model;

  const defaultLlm = data.llm_models.find(
    (model) => model.id === data.default_llm_model && model.available,
  );
  const configuredLlm = data.llm_models.find((model) => model.available && model.configured);
  const configuredOpenRouter = data.llm_models.find(
    (model) =>
      model.available &&
      model.configured &&
      (model.provider.toLowerCase().includes("openrouter") || model.id.includes("/")),
  );
  selectedLlmModel.value = configuredOpenRouter?.id || configuredLlm?.id || defaultLlm?.id || data.default_llm_model;
}

async function loadWorkspace() {
  isLoading.value = true;
  pageError.value = "";

  const [healthResult, modelsResult, documentsResult, examplesResult] = await Promise.allSettled([
    apiRequest<HealthInfo>("/health"),
    apiRequest<ModelsInfo>("/models"),
    apiRequest<{ documents: IndexedDocument[] }>("/documents"),
    apiRequest<ExampleDocument[]>("/examples"),
  ]);

  if (healthResult.status === "fulfilled") health.value = healthResult.value;
  else pageError.value = errorMessage(healthResult.reason);

  if (modelsResult.status === "fulfilled") setModelDefaults(modelsResult.value);
  else if (!pageError.value) pageError.value = errorMessage(modelsResult.reason);

  if (documentsResult.status === "fulfilled") {
    documents.value = documentsResult.value.documents;
    const firstIndexedDocument = documents.value[0];
    if (firstIndexedDocument && models.value) {
      const indexedEmbedding = models.value.embedding_models.find(
        (model) => model.id === firstIndexedDocument.embedding_model && model.available,
      );
      const indexedStore = models.value.vector_stores.find(
        (store) => store.id === firstIndexedDocument.vector_store && store.available,
      );
      if (indexedEmbedding) selectedEmbeddingModel.value = indexedEmbedding.id;
      if (indexedStore) selectedVectorStore.value = indexedStore.id;
    }
  } else if (!pageError.value) pageError.value = errorMessage(documentsResult.reason);

  if (examplesResult.status === "fulfilled") examples.value = examplesResult.value;
  isLoading.value = false;
}

async function refreshDocuments() {
  try {
    const [documentResult, healthResult] = await Promise.all([
      apiRequest<{ documents: IndexedDocument[] }>("/documents"),
      apiRequest<HealthInfo>("/health"),
    ]);
    documents.value = documentResult.documents;
    health.value = healthResult;
    selectedDocumentIds.value = selectedDocumentIds.value.filter((id) =>
      documentResult.documents.some((document) => document.document_id === id),
    );
    if (selectedDocumentIds.value.length === documentResult.documents.length) {
      selectedDocumentIds.value = [];
    }
  } catch (error) {
    notify("Could not refresh the library", "error", errorMessage(error));
  }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}

async function withLocalEmbeddingFallback<T>(operation: () => Promise<T>): Promise<T> {
  try {
    return await operation();
  } catch (error) {
    const message = errorMessage(error).toLowerCase();
    const localEmbedding = models.value?.embedding_models.find(
      (model) => model.id === "local-subword-384" && model.available && model.configured,
    );
    const geminiNetworkBlocked =
      selectedEmbeddingModel.value.startsWith("gemini-") &&
      message.includes("gemini embeddings") &&
      (message.includes("blocked") || message.includes("network") || message.includes("connection"));

    if (!localEmbedding || !geminiNetworkBlocked) throw error;

    selectedEmbeddingModel.value = localEmbedding.id;
    notify("Switched to offline embeddings", "info", "Gemini networking is blocked here. Retrying with Local Subword-384.");
    return operation();
  }
}

async function withOpenRouterFallback<T>(operation: () => Promise<T>): Promise<T> {
  try {
    return await operation();
  } catch (error) {
    const message = errorMessage(error).toLowerCase();
    const openRouterModel = models.value?.llm_models.find(
      (model) =>
        model.available &&
        model.configured &&
        (model.provider.toLowerCase().includes("openrouter") || model.id.includes("/")),
    );
    const geminiConnectionBlocked =
      selectedLlmModel.value.startsWith("gemini-") &&
      message.includes("outbound connection");

    if (!openRouterModel || !geminiConnectionBlocked) throw error;

    selectedLlmModel.value = openRouterModel.id;
    notify("Switched to OpenRouter", "info", "Gemini outbound access is blocked. Retrying with your configured OpenRouter model.");
    return operation();
  }
}

function selectFiles() {
  fileInput.value?.click();
}

function handleFileSelection(event: Event) {
  const target = event.target as HTMLInputElement;
  const files = Array.from(target.files || []);
  target.value = "";
  void uploadFiles(files);
}

function handleDrop(event: DragEvent) {
  dragActive.value = false;
  void uploadFiles(Array.from(event.dataTransfer?.files || []));
}

function handleDragOver() {
  dragActive.value = true;
}

function validateFiles(files: File[]) {
  const maxBytes = (health.value?.max_upload_mb || 25) * 1024 * 1024;
  const accepted: File[] = [];

  for (const file of files) {
    const extension = file.name.toLowerCase().split(".").pop();
    if (extension !== "pdf" && extension !== "txt") {
      notify(`${file.name} was skipped`, "error", "Only PDF and TXT documents are supported.");
    } else if (file.size > maxBytes) {
      notify(`${file.name} is too large`, "error", `The upload limit is ${formatBytes(maxBytes)} per file.`);
    } else if (file.size === 0) {
      notify(`${file.name} is empty`, "error", "Choose a document that contains text.");
    } else {
      accepted.push(file);
    }
  }

  return accepted;
}

async function uploadFiles(files: File[]) {
  if (!files.length || isUploading.value) return;
  const accepted = validateFiles(files);
  if (!accepted.length) return;

  isUploading.value = true;
  try {
    const result = await withLocalEmbeddingFallback(() => {
      const form = new FormData();
      for (const file of accepted) form.append("files", file, file.name);
      form.append("chunk_size", String(chunkSize.value));
      form.append("chunk_overlap", String(chunkOverlap.value));
      form.append("vector_store", selectedVectorStore.value);
      form.append("embedding_model", selectedEmbeddingModel.value);
      return apiRequest<{
        message: string;
        total_uploaded: number;
        failed: Array<{ filename: string; error: string }>;
      }>("/documents/upload", { method: "POST", body: form });
    });
    await refreshDocuments();
    if (result.total_uploaded > 0) {
      notify("Documents indexed", "success", result.message);
      view.value = "ask";
    }
    if (result.failed?.length) {
      notify(`${result.failed.length} file${result.failed.length === 1 ? "" : "s"} could not be indexed`, "error", result.failed[0].error);
    }
  } catch (error) {
    notify("Upload failed", "error", errorMessage(error));
  } finally {
    isUploading.value = false;
  }
}

async function addExample(example: ExampleDocument) {
  if (loadingExampleId.value) return;
  loadingExampleId.value = example.id;

  try {
    const result = await withLocalEmbeddingFallback(() => {
      const params = new URLSearchParams({
        chunk_size: String(chunkSize.value),
        chunk_overlap: String(chunkOverlap.value),
        vector_store: selectedVectorStore.value,
        embedding_model: selectedEmbeddingModel.value,
      });
      return apiRequest<{ message: string }>(
        `/documents/examples/${encodeURIComponent(example.id)}?${params}`,
        { method: "POST" },
      );
    });
    await refreshDocuments();
    notify("Sample indexed", "success", result.message);
    view.value = "ask";
  } catch (error) {
    notify("Could not index sample", "error", errorMessage(error));
  } finally {
    loadingExampleId.value = "";
  }
}

function documentIsSelected(documentId: string) {
  return selectedDocumentIds.value.length === 0 || selectedDocumentIds.value.includes(documentId);
}

function toggleDocument(documentId: string) {
  const allIds = documents.value.map((document) => document.document_id);
  const current = selectedDocumentIds.value.length === 0 ? allIds : [...selectedDocumentIds.value];
  const next = current.includes(documentId)
    ? current.filter((id) => id !== documentId)
    : [...current, documentId];
  selectedDocumentIds.value = next.length === allIds.length ? [] : next;
}

function selectAllDocuments() {
  selectedDocumentIds.value = [];
}

function requestDocumentIds() {
  return selectedDocumentIds.value.length ? selectedDocumentIds.value : undefined;
}

async function deleteDocument(document: IndexedDocument) {
  if (!window.confirm(`Remove “${document.filename}” and its indexed chunks?`)) return;
  deletingDocumentId.value = document.document_id;
  try {
    const result = await apiRequest<{ message: string }>(
      `/documents/${encodeURIComponent(document.document_id)}`,
      { method: "DELETE" },
    );
    await refreshDocuments();
    notify("Document removed", "success", result.message);
  } catch (error) {
    notify("Could not remove document", "error", errorMessage(error));
  } finally {
    deletingDocumentId.value = "";
  }
}

async function clearKnowledgeBase() {
  if (!documents.value.length) return;
  if (!window.confirm(`Remove all ${documents.value.length} documents from this knowledge base?`)) return;
  try {
    const result = await apiRequest<{ message: string }>("/documents", { method: "DELETE" });
    messages.value = [];
    selectedDocumentIds.value = [];
    await refreshDocuments();
    notify("Knowledge base cleared", "success", result.message);
  } catch (error) {
    notify("Could not clear the knowledge base", "error", errorMessage(error));
  }
}

function appendMessage(message: Omit<ChatMessage, "id">) {
  messages.value.push({ ...message, id: nextMessageId++ });
}

async function submitCurrent() {
  const question = composerText.value.trim();
  if (!question || !documents.value.length || isAsking.value || isSearching.value) return;

  if (!embeddingReady.value) {
    settingsOpen.value = true;
    notify("Embedding model is not configured", "info", "Choose a configured embedding model in settings.");
    return;
  }

  if (view.value === "ask" && !llmReady.value) {
    settingsOpen.value = true;
    notify("Add an LLM API key to generate answers", "info", "You can still use Search chunks to inspect retrieved passages.");
    return;
  }

  if (view.value === "search") {
    await runSearch(question);
    return;
  }

  const priorHistory = messages.value
    .filter((message) => !message.error)
    .slice(-20)
    .map(({ role, content }) => ({ role, content }));
  appendMessage({ role: "user", content: question });
  composerText.value = "";
  isAsking.value = true;
  await scrollConversationToBottom();

  try {
    const response = await withOpenRouterFallback(() =>
      withLocalEmbeddingFallback(() =>
        apiRequest<{
          answer: string;
          sources: RetrievedChunk[];
          grounded: boolean;
          insufficient_context: boolean;
          model_used: string;
          retrieval_ms: number;
          total_ms: number;
        }>("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question,
            top_k: topK.value,
            score_threshold: scoreThreshold.value > 0 ? scoreThreshold.value : null,
            search_type: searchType.value,
            vector_store: selectedVectorStore.value,
            embedding_model: selectedEmbeddingModel.value,
            model: selectedLlmModel.value,
            document_ids: requestDocumentIds(),
            chat_history: priorHistory,
          }),
        }),
      ),
    );
    appendMessage({
      role: "assistant",
      content: response.answer,
      sources: response.sources,
      grounded: response.grounded,
      insufficient_context: response.insufficient_context,
      meta: `${response.model_used} · ${response.total_ms} ms`,
    });
  } catch (error) {
    appendMessage({ role: "assistant", content: errorMessage(error), error: true });
  } finally {
    isAsking.value = false;
    await scrollConversationToBottom();
  }
}

async function runSearch(query: string) {
  isSearching.value = true;
  searchHasRun.value = true;
  searchResults.value = [];
  try {
    const response = await withLocalEmbeddingFallback(() =>
      apiRequest<{ results: RetrievedChunk[] }>("/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          top_k: topK.value,
          score_threshold: scoreThreshold.value > 0 ? scoreThreshold.value : null,
          search_type: searchType.value,
          vector_store: selectedVectorStore.value,
          embedding_model: selectedEmbeddingModel.value,
          document_ids: requestDocumentIds(),
        }),
      }),
    );
    searchResults.value = response.results;
  } catch (error) {
    notify("Search failed", "error", errorMessage(error));
  } finally {
    isSearching.value = false;
  }
}

async function scrollConversationToBottom() {
  await nextTick();
  if (conversationEl.value) conversationEl.value.scrollTop = conversationEl.value.scrollHeight;
}

function handleComposerKeydown(event: KeyboardEvent) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    void submitCurrent();
  }
}

function promptWith(text: string) {
  composerText.value = text;
  if (view.value === "library") view.value = "ask";
  void nextTick(() => document.querySelector<HTMLTextAreaElement>(".composer-input")?.focus());
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Recently added";
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" }).format(date);
}

function fileTypeLabel(type: string) {
  return type.toUpperCase();
}

function chooseView(nextView: ViewName) {
  view.value = nextView;
  mobileSidebarOpen.value = false;
}

onMounted(() => {
  void loadWorkspace();
});
</script>

<template>
  <div class="app-shell">
    <aside class="sidebar" :class="{ 'sidebar-open': mobileSidebarOpen }">
      <div class="brand-row">
        <div class="brand-mark"><Sparkles :size="19" :stroke-width="2.2" /></div>
        <div class="brand-copy"><strong>DocuMind</strong><span>RAG WORKSPACE</span></div>
        <button class="icon-button sidebar-close" aria-label="Close navigation" @click="mobileSidebarOpen = false"><X :size="18" /></button>
      </div>

      <button class="workspace-switch" @click="settingsOpen = true">
        <span class="workspace-avatar"><BookOpen :size="17" /></span>
        <span class="workspace-name"><small>WORKSPACE</small><strong>Research library</strong></span>
        <ChevronDown :size="15" class="workspace-chevron" />
      </button>

      <div class="side-section-label">WORKSPACE</div>
      <nav class="main-nav" aria-label="Workspace navigation">
        <button :class="{ active: view === 'ask' }" @click="chooseView('ask')">
          <MessageSquareText :size="17" /><span>Ask documents</span><kbd>1</kbd>
        </button>
        <button :class="{ active: view === 'search' }" @click="chooseView('search')">
          <Search :size="17" /><span>Search chunks</span><kbd>2</kbd>
        </button>
        <button :class="{ active: view === 'library' }" @click="chooseView('library')">
          <FolderOpen :size="17" /><span>Knowledge base</span><span class="nav-count">{{ documents.length }}</span>
        </button>
      </nav>

      <div class="library-heading">
        <span>YOUR DOCUMENTS <span class="muted-count">{{ documents.length }}</span></span>
        <button class="mini-add" aria-label="Upload documents" title="Upload documents" @click="selectFiles"><Plus :size="16" /></button>
      </div>

      <div class="document-sidebar-list">
        <div v-if="isLoading" class="sidebar-loading"><LoaderCircle :size="15" class="spin" /> Loading library…</div>
        <div v-else-if="documents.length === 0" class="sidebar-empty">
          <span class="sidebar-empty-icon"><Files :size="18" /></span>
          <p>Your library is empty.</p>
          <button @click="selectFiles">Add your first document <ArrowRight :size="13" /></button>
        </div>
        <template v-else>
          <button class="all-documents-row" :class="{ selected: selectedDocumentIds.length === 0 }" @click="selectAllDocuments">
            <span class="all-documents-icon"><Layers :size="15" /></span>
            <span>All documents</span>
            <span class="row-count">{{ documents.length }}</span>
          </button>
          <div v-for="document in documents" :key="document.document_id" class="side-document-wrap">
            <button class="side-document" :class="{ 'is-muted': !documentIsSelected(document.document_id) }" @click="toggleDocument(document.document_id)" :title="document.filename">
              <span class="file-type-mark" :class="document.file_type"><FileText :size="15" /></span>
              <span class="side-document-copy"><strong>{{ document.filename }}</strong><small>{{ document.chunk_count }} chunks<span v-if="document.page_count"> · {{ document.page_count }} pages</span></small></span>
              <span class="selection-check"><Check v-if="documentIsSelected(document.document_id)" :size="12" /></span>
            </button>
            <button class="side-delete" :aria-label="`Delete ${document.filename}`" title="Delete document" :disabled="deletingDocumentId === document.document_id" @click.stop="deleteDocument(document)">
              <LoaderCircle v-if="deletingDocumentId === document.document_id" :size="14" class="spin" /><Trash2 v-else :size="14" />
            </button>
          </div>
        </template>
      </div>

      <div class="sidebar-bottom">
        <div class="storage-mini"><div class="storage-icon"><Database :size="15" /></div><div><strong>{{ totalChunks.toLocaleString() }} chunks indexed</strong><span>Across {{ documents.length }} documents</span></div><span class="online-dot"></span></div>
        <button class="sidebar-settings" @click="settingsOpen = true"><Settings2 :size="16" /><span>Workspace settings</span><ChevronRight :size="14" /></button>
        <div class="sidebar-user"><div class="user-avatar">DM</div><div><strong>Local workspace</strong><span>Private knowledge base</span></div><ShieldCheck :size="16" class="privacy-icon" /></div>
      </div>
    </aside>

    <button v-if="mobileSidebarOpen" class="sidebar-scrim" aria-label="Close navigation" @click="mobileSidebarOpen = false"></button>

    <main class="main-shell">
      <header class="topbar">
        <div class="topbar-left">
          <button class="icon-button mobile-menu" aria-label="Open navigation" @click="mobileSidebarOpen = true"><Menu :size="19" /></button>
          <div class="breadcrumbs"><span>Research library</span><ChevronRight :size="14" /><strong>{{ currentViewTitle }}</strong></div>
        </div>
        <div class="topbar-actions">
          <span v-if="health?.status === 'ok'" class="connection-pill"><span class="online-dot"></span> API connected</span>
          <span v-else-if="isLoading" class="connection-pill connection-loading"><LoaderCircle :size="13" class="spin" /> Connecting</span>
          <span v-else class="connection-pill connection-error"><span class="error-dot"></span> API unavailable</span>
          <button class="topbar-action" title="Workspace settings" aria-label="Workspace settings" @click="settingsOpen = true"><Settings2 :size="17" /></button>
          <button v-if="view === 'ask' && messages.length" class="new-chat-button" @click="messages = []"><Plus :size="15" /> New chat</button>
        </div>
      </header>

      <div v-if="pageError" class="page-error"><CircleAlert :size="17" /><span>{{ pageError }}</span><button @click="loadWorkspace">Retry</button></div>

      <section class="workspace-grid" :class="{ 'library-layout': view === 'library' }">
        <section v-if="view !== 'library'" class="primary-panel">
          <div class="panel-topline">
            <div class="mode-label"><span class="mode-icon"><MessageSquareText v-if="view === 'ask'" :size="15" /><Search v-else :size="15" /></span><span>{{ view === 'ask' ? 'DOCUMENT CHAT' : 'SEMANTIC RETRIEVAL' }}</span></div>
            <div class="panel-topline-right"><span v-if="selectedCount" class="scope-label"><Layers :size="14" /> {{ selectedCount }} of {{ documents.length }} sources</span><span class="privacy-label"><ShieldCheck :size="13" /> Private by design</span></div>
          </div>

          <div v-if="view === 'ask'" ref="conversationEl" class="conversation-scroll">
            <div v-if="messages.length === 0" class="welcome-state">
              <div class="welcome-orbit"><span class="orbit-ring"></span><span class="orbit-dot dot-one"></span><span class="orbit-dot dot-two"></span><div class="welcome-mark"><Sparkles :size="25" /></div></div>
              <div class="welcome-copy">
                <div class="eyebrow"><span class="eyebrow-line"></span> YOUR DOCUMENTS, IN CONTEXT</div>
                <h1>Find the answer<br /><em>inside your files.</em></h1>
                <p>Ask a question in plain language. DocuMind searches your documents and answers with the passages it used.</p>
              </div>

              <div v-if="documents.length === 0" class="first-upload-card" :class="{ 'drag-active': dragActive }" @dragover.prevent="handleDragOver" @dragleave.prevent="dragActive = false" @drop.prevent="handleDrop">
                <div class="upload-visual"><CloudUpload :size="23" /></div>
                <div class="upload-title">Bring your knowledge in</div>
                <p>Drop files here or choose documents from your computer.</p>
                <button class="button-primary upload-cta" :disabled="isUploading" @click="selectFiles"><LoaderCircle v-if="isUploading" :size="16" class="spin" /><Upload v-else :size="16" /> {{ isUploading ? 'Indexing documents…' : 'Upload documents' }}</button>
                <div class="upload-meta"><span>PDF</span><span>TXT</span><i></i><span>Up to {{ health?.max_upload_mb || 25 }} MB each</span></div>
              </div>

              <div v-else class="suggestion-area">
                <div class="suggestion-label">A few good places to start</div>
                <div class="suggestion-grid">
                  <button class="suggestion-card" @click="promptWith('Summarize the key points across these documents.')"><span class="suggestion-icon sage"><BookOpen :size="16" /></span><span><strong>Give me the overview</strong><small>Summarize the key ideas</small></span><ArrowRight :size="15" /></button>
                  <button class="suggestion-card" @click="promptWith('What dates, deadlines, or milestones are mentioned?')"><span class="suggestion-icon lavender"><Clock3 :size="16" /></span><span><strong>Find dates and deadlines</strong><small>Surface important milestones</small></span><ArrowRight :size="15" /></button>
                  <button class="suggestion-card" @click="promptWith('What are the main risks or open questions?')"><span class="suggestion-icon peach"><CircleAlert :size="16" /></span><span><strong>Spot risks and gaps</strong><small>Find questions to follow up</small></span><ArrowRight :size="15" /></button>
                </div>
              </div>

              <div v-if="documents.length === 0 && examples.length" class="sample-strip">
                <div class="sample-heading"><span>OR EXPLORE WITH A SAMPLE</span><span class="sample-rule"></span></div>
                <div class="sample-list">
                  <button v-for="example in examples.slice(0, 2)" :key="example.id" class="sample-button" :disabled="Boolean(loadingExampleId)" @click="addExample(example)">
                    <span class="sample-file-icon" :class="example.file_type"><FileText :size="15" /></span>
                    <span class="sample-copy"><strong>{{ example.title }}</strong><small>{{ fileTypeLabel(example.file_type) }} · {{ formatBytes(example.size_bytes) }}</small></span>
                    <LoaderCircle v-if="loadingExampleId === example.id" :size="15" class="spin sample-arrow" /><ArrowRight v-else :size="15" class="sample-arrow" />
                  </button>
                </div>
              </div>
            </div>

            <div v-else class="message-list">
              <div class="conversation-date"><span></span><small>THIS CONVERSATION</small><span></span></div>
              <article v-for="message in messages" :key="message.id" class="message-row" :class="[`message-${message.role}`, { 'message-error': message.error }]">
                <div class="message-avatar" :class="message.role"><Sparkles v-if="message.role === 'assistant'" :size="16" /><span v-else>Y</span></div>
                <div class="message-body">
                  <div class="message-heading"><strong>{{ message.role === 'assistant' ? 'DocuMind' : 'You' }}</strong><span v-if="message.meta">{{ message.meta }}</span><span v-if="message.grounded" class="grounded-label"><CheckCircle2 :size="13" /> Grounded</span><span v-else-if="message.insufficient_context" class="context-label">Limited context</span></div>
                  <div class="message-text" :class="{ 'answer-error': message.error }">{{ message.content }}</div>
                  <div v-if="message.sources?.length" class="source-group">
                    <div class="source-heading"><span>USED {{ message.sources.length }} SOURCE{{ message.sources.length === 1 ? '' : 'S' }}</span><span class="source-heading-line"></span></div>
                    <div class="source-cards">
                      <div v-for="source in message.sources" :key="source.chunk_id" class="source-card">
                        <div class="source-card-top"><span class="source-file-icon"><FileText :size="14" /></span><strong>{{ source.filename }}</strong><span v-if="source.page_number" class="source-page">p. {{ source.page_number }}</span><span class="source-score">{{ Math.round(source.score * 100) }}%</span></div>
                        <p>{{ source.content }}</p>
                      </div>
                    </div>
                  </div>
                </div>
              </article>
              <div v-if="isAsking" class="message-row message-assistant typing-row"><div class="message-avatar assistant"><Sparkles :size="16" /></div><div class="typing-card"><span class="typing-dots"><i></i><i></i><i></i></span><span>Searching your documents…</span></div></div>
            </div>
          </div>

          <div v-else ref="conversationEl" class="search-scroll">
            <div class="search-intro"><div class="eyebrow"><span class="eyebrow-line"></span> RETRIEVAL INSPECTOR</div><h1>See what your library<br /><em>knows about a question.</em></h1><p>Search the vector store directly and inspect the passages that would ground an answer.</p></div>
            <div v-if="isSearching" class="search-loading"><LoaderCircle :size="18" class="spin" /> Finding relevant passages…</div>
            <div v-else-if="searchHasRun && searchResults.length === 0" class="no-results"><Search :size="22" /><strong>No matching passages</strong><span>Try a broader question or lower the relevance threshold.</span></div>
            <div v-else-if="searchResults.length" class="search-result-list">
              <div class="results-heading"><strong>{{ searchResults.length }} relevant passage{{ searchResults.length === 1 ? '' : 's' }}</strong><span>{{ searchType === 'mmr' ? 'Diverse results' : 'Similarity ranking' }}</span></div>
              <article v-for="(result, index) in searchResults" :key="result.chunk_id" class="retrieved-card">
                <div class="retrieved-card-header"><span class="result-index">{{ String(index + 1).padStart(2, '0') }}</span><span class="source-file-icon"><FileText :size="14" /></span><strong>{{ result.filename }}</strong><span v-if="result.page_number" class="source-page">p. {{ result.page_number }}</span><span class="score-pill">{{ Math.round(result.score * 100) }}% match</span></div>
                <p>{{ result.content }}</p>
                <div class="retrieved-footer"><span>Chunk {{ result.chunk_index + 1 }}</span><span>{{ result.content.length.toLocaleString() }} characters</span></div>
              </article>
            </div>
            <div v-else class="search-hint"><div class="hint-icon"><Search :size="20" /></div><strong>Search your indexed passages</strong><p>Enter a question or phrase below to see the most relevant chunks, ranked by semantic similarity.</p></div>
          </div>

          <div class="composer-area" :class="{ 'composer-disabled': !documents.length }">
            <div v-if="view === 'ask' && messages.length > 0 && !isAsking" class="composer-suggestions">
              <button @click="promptWith('Can you explain that in simpler terms?')">Explain more simply <ArrowRight :size="12" /></button>
              <button @click="promptWith('What evidence supports that answer?')">Show supporting evidence <ArrowRight :size="12" /></button>
            </div>
            <div class="composer-box">
              <textarea v-model="composerText" class="composer-input" :maxlength="4000" :placeholder="documents.length ? (view === 'search' ? 'Search your documents…' : 'Ask a question about your documents…') : 'Add a document to start asking questions…'" :disabled="!documents.length || isLoading" rows="2" @keydown="handleComposerKeydown"></textarea>
              <div class="composer-toolbar">
                <div class="composer-context"><span class="context-icon"><Layers :size="14" /></span><span>{{ selectedCount ? `${selectedCount} source${selectedCount === 1 ? '' : 's'} selected` : 'No documents indexed' }}</span><span class="context-separator"></span><span>Top {{ topK }}</span></div>
                <div class="composer-actions"><span class="keyboard-hint">Enter to send <kbd>↵</kbd></span><button class="send-button" :disabled="!canSubmit || !documents.length" :aria-label="view === 'search' ? 'Search documents' : 'Send question'" @click="submitCurrent"><LoaderCircle v-if="isAsking || isSearching" :size="16" class="spin" /><Search v-else-if="view === 'search'" :size="16" /><Send v-else :size="16" /></button></div>
              </div>
            </div>
            <div class="composer-footnote"><ShieldCheck :size="12" /><span>Answers use your selected documents and include source passages.</span><button v-if="!llmReady && view === 'ask'" @click="settingsOpen = true">Configure model</button></div>
          </div>
        </section>

        <section v-else class="library-panel">
          <div class="library-page-header"><div><div class="eyebrow"><span class="eyebrow-line"></span> YOUR PRIVATE COLLECTION</div><h1>Knowledge base</h1><p>Manage the documents and indexed passages available to your RAG workspace.</p></div><button class="button-primary" :disabled="isUploading" @click="selectFiles"><LoaderCircle v-if="isUploading" :size="16" class="spin" /><Plus v-else :size="17" /> Add documents</button></div>
          <div class="library-stats"><div class="library-stat"><span class="stat-icon sage"><Files :size="18" /></span><div><small>DOCUMENTS</small><strong>{{ documents.length }}</strong></div></div><div class="library-stat"><span class="stat-icon lavender"><Layers :size="18" /></span><div><small>INDEXED CHUNKS</small><strong>{{ totalChunks.toLocaleString() }}</strong></div></div><div class="library-stat"><span class="stat-icon peach"><Database :size="18" /></span><div><small>VECTOR STORE</small><strong>{{ activeVectorStore?.label || selectedVectorStore }}</strong></div></div></div>

          <div class="library-upload" :class="{ 'drag-active': dragActive }" @dragover.prevent="handleDragOver" @dragleave.prevent="dragActive = false" @drop.prevent="handleDrop"><span class="library-upload-icon"><CloudUpload :size="20" /></span><div><strong>Drop PDF or TXT files to add them</strong><small>Multiple files supported · {{ health?.max_upload_mb || 25 }} MB maximum per file</small></div><button class="button-secondary" :disabled="isUploading" @click="selectFiles">{{ isUploading ? 'Indexing…' : 'Browse files' }}</button></div>

          <div class="table-toolbar"><div><strong>Indexed documents</strong><span>{{ documents.length }} files · {{ totalChunks }} chunks</span></div><button class="clear-button" :disabled="!documents.length" @click="clearKnowledgeBase"><Trash2 :size="14" /> Clear library</button></div>
          <div v-if="isLoading" class="library-loading"><LoaderCircle :size="18" class="spin" /> Loading your documents…</div>
          <div v-else-if="documents.length === 0" class="library-empty"><div class="empty-library-icon"><FolderOpen :size="24" /></div><strong>No documents yet</strong><p>Upload a PDF or TXT file, or try one of the sample documents below.</p></div>
          <div v-else class="document-table-wrap"><table class="document-table"><thead><tr><th>DOCUMENT</th><th>SIZE</th><th>CHUNKS</th><th>ADDED</th><th></th></tr></thead><tbody><tr v-for="document in documents" :key="document.document_id"><td><div class="table-file"><span class="file-type-mark" :class="document.file_type"><FileText :size="16" /></span><span><strong>{{ document.filename }}</strong><small>{{ fileTypeLabel(document.file_type) }}<span v-if="document.page_count"> · {{ document.page_count }} pages</span></small></span></div></td><td>{{ formatBytes(document.file_size_bytes) }}</td><td><span class="table-chunk-count">{{ document.chunk_count }}</span></td><td>{{ formatDate(document.uploaded_at) }}</td><td><button class="delete-table-button" :disabled="deletingDocumentId === document.document_id" :aria-label="`Delete ${document.filename}`" @click="deleteDocument(document)"><LoaderCircle v-if="deletingDocumentId === document.document_id" :size="15" class="spin" /><Trash2 v-else :size="15" /></button></td></tr></tbody></table></div>

          <div v-if="examples.length" class="examples-section"><div class="examples-title"><div><strong>Try a sample document</strong><span>Explore the workspace before adding your own files.</span></div><span class="examples-badge">{{ examples.length }} SAMPLES</span></div><div class="example-grid"><button v-for="example in examples" :key="example.id" class="example-card" :disabled="Boolean(loadingExampleId)" @click="addExample(example)"><span class="sample-file-icon" :class="example.file_type"><FileText :size="15" /></span><span class="example-copy"><strong>{{ example.title }}</strong><small>{{ example.description }}</small><em>{{ fileTypeLabel(example.file_type) }} · {{ formatBytes(example.size_bytes) }}</em></span><LoaderCircle v-if="loadingExampleId === example.id" :size="15" class="spin" /><ArrowRight v-else :size="15" /></button></div></div>
        </section>

        <aside v-if="view !== 'library'" class="control-rail">
          <div class="rail-card collection-card"><div class="rail-card-heading"><div><div class="rail-eyebrow">ACTIVE COLLECTION</div><strong>Research library</strong></div><span class="collection-live"><i></i> LIVE</span></div><div class="collection-metrics"><div><strong>{{ documents.length }}</strong><span>documents</span></div><div class="metric-divider"></div><div><strong>{{ totalChunks.toLocaleString() }}</strong><span>passages</span></div></div><div class="collection-progress"><span :style="{ width: documents.length ? '100%' : '0%' }"></span></div><div class="collection-foot"><span><Database :size="13" /> {{ activeVectorStore?.label || selectedVectorStore }}</span><button @click="chooseView('library')">Manage <ArrowRight :size="12" /></button></div></div>

          <div class="rail-card retrieval-card"><div class="rail-card-title"><span class="rail-title-icon"><SlidersHorizontal :size="15" /></span><div><strong>Retrieval controls</strong><small>Fine-tune your results</small></div></div>
            <label class="field-label" for="top-k">RESULTS PER QUESTION <span>{{ topK }}</span></label><input id="top-k" v-model.number="topK" class="range-input" type="range" min="1" max="12" step="1" /><div class="range-caption"><span>Focused</span><span>Broad</span></div>
            <label class="field-label" for="search-type">SEARCH STRATEGY</label><select id="search-type" v-model="searchType" class="select-control"><option value="similarity">Similarity</option><option value="mmr">Diverse results (MMR)</option></select>
            <label class="field-label threshold-label" for="score-threshold">MINIMUM RELEVANCE <span>{{ scoreThreshold ? `${Math.round(scoreThreshold * 100)}%` : "Off" }}</span></label><input id="score-threshold" v-model.number="scoreThreshold" class="range-input" type="range" min="0" max="0.9" step="0.05" /><div class="range-caption"><span>Include more</span><span>Higher match only</span></div>
          </div>

          <div class="rail-card model-card"><div class="rail-card-title"><span class="rail-title-icon violet"><Zap :size="15" /></span><div><strong>Models & storage</strong><small>Choose how RAG runs</small></div><button class="rail-settings-button" aria-label="Model settings" @click="settingsOpen = true"><Settings2 :size="15" /></button></div>
            <label class="field-label" for="model-select">ANSWER MODEL</label><select id="model-select" v-model="selectedLlmModel" class="select-control"><option v-for="model in models?.llm_models || []" :key="model.id" :value="model.id" :disabled="!model.available">{{ model.label }}{{ model.configured ? '' : ' · key needed' }}</option></select><div class="model-state" :class="llmReady ? 'state-ready' : 'state-missing'"><span class="state-dot"></span>{{ llmReady ? activeLlm?.provider : 'API key required for answers' }}</div>
            <label class="field-label" for="embedding-select">EMBEDDING MODEL</label><select id="embedding-select" v-model="selectedEmbeddingModel" class="select-control"><option v-for="model in models?.embedding_models || []" :key="model.id" :value="model.id" :disabled="!model.available">{{ model.label }}{{ model.configured ? '' : ' · key needed' }}</option></select><div class="model-state" :class="embeddingReady ? 'state-ready' : 'state-missing'"><span class="state-dot"></span>{{ embeddingReady ? activeEmbedding?.provider : 'Choose a configured embedding model' }}</div>
            <label class="field-label" for="vector-select">VECTOR STORE</label><select id="vector-select" v-model="selectedVectorStore" class="select-control"><option v-for="store in models?.vector_stores || []" :key="store.id" :value="store.id" :disabled="!store.available">{{ store.label }}{{ store.available ? '' : ' · unavailable' }}</option></select>
          </div>

          <details class="rail-card chunking-card" :open="advancedUploadOpen"><summary @click.prevent="advancedUploadOpen = !advancedUploadOpen"><span class="rail-title-icon"><Settings2 :size="15" /></span><span><strong>Indexing settings</strong><small>Chunk size & overlap</small></span><ChevronDown :size="15" class="details-chevron" /></summary><div class="chunking-fields"><label class="field-label" for="chunk-size">CHUNK SIZE <span>{{ chunkSize.toLocaleString() }} chars</span></label><input id="chunk-size" v-model.number="chunkSize" class="number-input" type="number" min="100" max="8000" step="100" /><label class="field-label" for="chunk-overlap">CHUNK OVERLAP <span>{{ chunkOverlap }} chars</span></label><input id="chunk-overlap" v-model.number="chunkOverlap" class="number-input" type="number" min="0" :max="Math.min(4000, chunkSize - 1)" step="50" /><p>Applied to new uploads and sample documents.</p></div></details>

          <div class="rail-note"><span class="note-sparkle"><Sparkles :size="14" /></span><p>Every answer is grounded in retrieved passages. Source snippets are shown with page references when available.</p></div>
        </aside>
      </section>
    </main>

    <input ref="fileInput" class="visually-hidden" type="file" multiple accept=".pdf,.txt,application/pdf,text/plain" @change="handleFileSelection" />

    <TransitionGroup name="toast" tag="div" class="toast-stack" aria-live="polite">
      <div v-for="toast in toasts" :key="toast.id" class="toast-card" :class="`toast-${toast.tone}`"><span class="toast-icon"><CheckCircle2 v-if="toast.tone === 'success'" :size="17" /><CircleAlert v-else-if="toast.tone === 'error'" :size="17" /><Sparkles v-else :size="17" /></span><span class="toast-copy"><strong>{{ toast.title }}</strong><small v-if="toast.detail">{{ toast.detail }}</small></span><button aria-label="Dismiss notification" @click="dismissToast(toast.id)"><X :size="14" /></button></div>
    </TransitionGroup>

    <div v-if="settingsOpen" class="modal-backdrop" @click.self="settingsOpen = false" @keydown.esc="settingsOpen = false">
      <section class="settings-modal" role="dialog" aria-modal="true" aria-labelledby="settings-title">
        <div class="modal-heading"><span class="modal-icon"><Settings2 :size="19" /></span><button class="icon-button" aria-label="Close settings" @click="settingsOpen = false"><X :size="18" /></button></div>
        <div class="eyebrow"><span class="eyebrow-line"></span> WORKSPACE CONFIGURATION</div><h2 id="settings-title">Models & privacy</h2><p class="modal-intro">Your documents stay in this workspace. Provider keys are read by the backend from environment variables and are never sent from this page.</p>
        <div class="config-status-list"><div><span class="config-status-dot" :class="health?.gemini_api_configured ? 'configured' : ''"></span><span><strong>Google Gemini</strong><small>{{ health?.gemini_api_configured ? 'API key detected' : 'No API key detected' }}</small></span><code>GEMINI_API_KEY</code></div><div><span class="config-status-dot" :class="health?.openrouter_api_configured ? 'configured' : ''"></span><span><strong>OpenRouter</strong><small>{{ health?.openrouter_api_configured ? 'API key detected' : 'No API key detected' }}</small></span><code>OPENROUTER_KEY</code></div></div>
        <div class="modal-hint"><ShieldCheck :size="17" /><div><strong>Configure keys locally</strong><p>Copy <code>.env.example</code> to <code>.env</code> in <code>rag_question_anwer</code>, add your provider key, then restart the backend.</p></div></div>
        <div class="modal-footer"><span><span class="online-dot"></span> {{ health?.status === 'ok' ? 'Backend connected' : 'Checking backend' }}</span><button class="button-primary" @click="settingsOpen = false">Done</button></div>
      </section>
    </div>
  </div>
</template>

<style>
:root {
  --ink: #152522;
  --ink-soft: #354541;
  --muted: #899691;
  --line: #e8eeeb;
  --surface: #ffffff;
  --canvas: #f4f7f5;
  --green: #1fa47a;
  --green-dark: #117456;
  --green-soft: #e8f6f0;
  --sidebar: #10221f;
  --sidebar-muted: #92a69e;
  --sidebar-line: rgba(255, 255, 255, 0.08);
  --radius: 18px;
}

* { box-sizing: border-box; }
html, body, #__nuxt { min-height: 100%; margin: 0; }
body { background: var(--canvas); color: var(--ink); font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 15px; }
button, input, textarea, select { font: inherit; }
button { color: inherit; }
button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible, summary:focus-visible { outline: 3px solid rgba(31, 164, 122, 0.28); outline-offset: 2px; }
.app-shell { min-height: 100vh; display: grid; grid-template-columns: 258px minmax(0, 1fr); background: var(--canvas); }
.sidebar { height: 100vh; min-height: 620px; position: sticky; top: 0; display: flex; flex-direction: column; padding: 22px 15px 14px; overflow: hidden; background: var(--sidebar); color: #edf7f2; z-index: 20; }
.brand-row { display: flex; align-items: center; gap: 11px; padding: 0 9px 21px; }
.brand-mark { width: 34px; height: 34px; display: grid; place-items: center; color: #dff9eb; background: linear-gradient(145deg, #36bd8b, #147b61); border-radius: 11px; box-shadow: 0 5px 14px rgba(14, 123, 91, .26); }
.brand-copy { display: grid; gap: 2px; }
.brand-copy strong { font-size: 16px; letter-spacing: -.035em; font-weight: 750; }
.brand-copy span { color: #8ca99d; font-size: 10px; letter-spacing: .19em; font-weight: 750; }
.sidebar-close, .mobile-menu { display: none !important; }
.workspace-switch { width: 100%; display: flex; align-items: center; gap: 10px; border: 1px solid var(--sidebar-line); border-radius: 12px; padding: 10px; margin-bottom: 23px; background: rgba(255,255,255,.045); text-align: left; cursor: pointer; transition: background .18s, border-color .18s; }
.workspace-switch:hover { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.15); }
.workspace-avatar { width: 31px; height: 31px; display: grid; place-items: center; flex: 0 0 auto; border: 1px solid rgba(255,255,255,.1); border-radius: 9px; color: #a1ebcb; background: rgba(31,164,122,.16); }
.workspace-name { min-width: 0; display: grid; gap: 3px; flex: 1; }
.workspace-name small { color: #789188; font-size: 10px; font-weight: 750; letter-spacing: .13em; }
.workspace-name strong { overflow: hidden; color: #f0f6f3; font-size: 13px; font-weight: 650; text-overflow: ellipsis; white-space: nowrap; }
.workspace-chevron { color: #829990; }
.side-section-label, .library-heading { padding: 0 10px; color: #789188; font-size: 11px; font-weight: 800; letter-spacing: .13em; }
.main-nav { display: grid; gap: 4px; margin: 10px 0 23px; }
.main-nav button { min-height: 39px; display: flex; align-items: center; gap: 11px; padding: 0 10px; color: #a9b9b2; border: 1px solid transparent; border-radius: 9px; background: transparent; font-size: 13px; font-weight: 570; text-align: left; cursor: pointer; transition: .16s ease; }
.main-nav button:hover { color: white; background: rgba(255,255,255,.055); }
.main-nav button.active { color: #eafff5; border-color: rgba(72,193,143,.17); background: rgba(32,151,111,.18); box-shadow: inset 2px 0 #47c18e; }
.main-nav button > svg { color: #8da299; }
.main-nav button.active > svg { color: #72dfae; }
.main-nav button span:nth-child(2) { flex: 1; }
.main-nav kbd { padding: 2px 5px; color: #71857d; border: 1px solid rgba(255,255,255,.12); border-radius: 4px; font: 9px ui-monospace, SFMono-Regular, Menlo, monospace; }
.nav-count { min-width: 20px; padding: 3px 5px; border-radius: 6px; background: rgba(255,255,255,.07); color: #aec0b8; font-size: 11px; text-align: center; }
.library-heading { display: flex; align-items: center; justify-content: space-between; padding-top: 1px; }
.muted-count { margin-left: 4px; color: #60766c; }
.mini-add, .icon-button { border: 0; background: transparent; display: grid; place-items: center; cursor: pointer; }
.mini-add { width: 24px; height: 24px; color: #8fa59b; border-radius: 7px; }
.mini-add:hover { color: #c9ffe3; background: rgba(255,255,255,.08); }
.document-sidebar-list { min-height: 0; flex: 1; overflow-y: auto; margin: 8px -3px 12px; padding: 0 3px; scrollbar-width: thin; scrollbar-color: rgba(255,255,255,.14) transparent; }
.sidebar-loading { display: flex; align-items: center; gap: 8px; padding: 16px 10px; color: #8ba096; font-size: 12px; }
.sidebar-empty { padding: 19px 11px; color: #8ca198; }
.sidebar-empty-icon { width: 32px; height: 32px; display: grid; place-items: center; color: #78cda7; border-radius: 9px; background: rgba(52,170,126,.12); }
.sidebar-empty p { margin: 10px 0 8px; font-size: 12px; }
.sidebar-empty button { display: inline-flex; align-items: center; gap: 5px; padding: 0; border: 0; color: #8fe0b9; background: transparent; font-size: 12px; font-weight: 650; cursor: pointer; }
.all-documents-row { width: 100%; display: flex; align-items: center; gap: 9px; margin-bottom: 4px; padding: 8px 9px; color: #b5c4bd; border: 1px solid transparent; border-radius: 8px; background: transparent; font-size: 12px; text-align: left; cursor: pointer; }
.all-documents-row:hover, .all-documents-row.selected { color: #f1faf5; background: rgba(255,255,255,.055); }
.all-documents-icon { color: #9bb6aa; display: grid; }
.row-count { margin-left: auto; color: #81958b; font-size: 11px; }
.side-document-wrap { position: relative; }
.side-document { width: 100%; min-width: 0; display: flex; align-items: center; gap: 8px; padding: 8px 26px 8px 8px; border: 1px solid transparent; border-radius: 8px; color: #c2d0c9; background: transparent; text-align: left; cursor: pointer; transition: background .16s; }
.side-document:hover { background: rgba(255,255,255,.06); }
.side-document.is-muted { opacity: .74; }
.file-type-mark, .sample-file-icon, .source-file-icon { width: 29px; height: 29px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 8px; color: #bd665f; background: #fbefed; }
.file-type-mark.txt, .sample-file-icon.txt { color: #488d72; background: #e9f5ed; }
.side-document-copy { min-width: 0; flex: 1; display: grid; gap: 3px; }
.side-document-copy strong { overflow: hidden; color: #cad6d1; font-size: 12px; font-weight: 550; text-overflow: ellipsis; white-space: nowrap; }
.side-document-copy small { color: #7f9489; font-size: 11px; }
.selection-check { width: 14px; height: 14px; display: grid; place-items: center; flex: 0 0 auto; border: 1px solid rgba(255,255,255,.18); border-radius: 4px; color: #0c2d21; background: transparent; }
.side-document:not(.is-muted) .selection-check { border-color: #5ad19b; background: #67d9a3; }
.side-delete { position: absolute; top: 50%; right: 5px; width: 25px; height: 25px; display: grid; place-items: center; opacity: 0; transform: translateY(-50%); border: 0; border-radius: 6px; color: #d5918c; background: #223c34; cursor: pointer; transition: opacity .15s; }
.side-document-wrap:hover .side-delete, .side-delete:focus-visible { opacity: 1; }
.sidebar-bottom { display: grid; gap: 8px; padding-top: 9px; border-top: 1px solid var(--sidebar-line); }
.storage-mini { display: flex; align-items: center; gap: 9px; padding: 9px 8px; }
.storage-icon { width: 27px; height: 27px; display: grid; place-items: center; color: #83d6af; background: rgba(40,155,112,.15); border-radius: 8px; }
.storage-mini > div:nth-child(2) { min-width: 0; flex: 1; display: grid; gap: 3px; }
.storage-mini strong { overflow: hidden; color: #c5d4cc; font-size: 11px; font-weight: 650; white-space: nowrap; text-overflow: ellipsis; }
.storage-mini span { color: #80948a; font-size: 10px; }
.online-dot, .error-dot { width: 7px; height: 7px; display: inline-block; flex: 0 0 auto; border-radius: 50%; background: #45c58b; box-shadow: 0 0 0 3px rgba(69,197,139,.12); }
.error-dot { background: #db776e; box-shadow: 0 0 0 3px rgba(219,119,110,.12); }
.sidebar-settings { display: flex; align-items: center; gap: 10px; padding: 9px 10px; border: 0; border-radius: 8px; color: #a6b8af; background: transparent; font-size: 12px; text-align: left; cursor: pointer; }
.sidebar-settings:hover { color: white; background: rgba(255,255,255,.055); }
.sidebar-settings span { flex: 1; }
.sidebar-user { display: flex; align-items: center; gap: 9px; padding: 10px 8px 2px; border-top: 1px solid var(--sidebar-line); }
.user-avatar { width: 29px; height: 29px; display: grid; place-items: center; border-radius: 9px; color: #e7fff2; background: linear-gradient(135deg, #9e7e62, #5a7c6b); font-size: 11px; font-weight: 800; }
.sidebar-user > div:nth-child(2) { min-width: 0; flex: 1; display: grid; gap: 3px; }
.sidebar-user strong { color: #d0ddd6; font-size: 11px; font-weight: 650; }
.sidebar-user span { color: #80948a; font-size: 10px; }
.privacy-icon { color: #709c85; }
.main-shell { min-width: 0; min-height: 100vh; display: flex; flex-direction: column; }
.topbar { height: 66px; display: flex; align-items: center; justify-content: space-between; flex: 0 0 auto; padding: 0 27px; border-bottom: 1px solid #e9efec; background: rgba(255,255,255,.82); backdrop-filter: blur(14px); }
.topbar-left, .topbar-actions { display: flex; align-items: center; gap: 17px; }
.breadcrumbs { display: flex; align-items: center; gap: 8px; color: #96a19d; font-size: 13px; }
.breadcrumbs strong { color: #33433e; font-weight: 650; }
.topbar-actions { gap: 12px; }
.connection-pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 9px; border: 1px solid #e4eee9; border-radius: 99px; color: #527266; background: #f5faf7; font-size: 11px; font-weight: 650; }
.connection-pill .online-dot { width: 6px; height: 6px; box-shadow: none; }
.connection-loading { color: #89938f; border-color: #ecefec; background: #fafbfa; }
.connection-error { color: #a45d55; border-color: #f0dfdd; background: #fff7f6; }
.topbar-action { width: 31px; height: 31px; display: grid; place-items: center; border: 1px solid #e9efec; border-radius: 8px; color: #687772; background: white; cursor: pointer; }
.topbar-action:hover { color: var(--green-dark); border-color: #c8e8d9; background: #f5fbf7; }
.new-chat-button { display: inline-flex; align-items: center; gap: 6px; padding: 7px 10px; border: 1px solid #d7e9df; border-radius: 8px; color: #26795c; background: #f4faf6; font-size: 12px; font-weight: 650; cursor: pointer; }
.new-chat-button:hover { background: #e9f6ee; }
.workspace-grid { min-height: 0; flex: 1; display: grid; grid-template-columns: minmax(400px, 1fr) 294px; gap: 18px; padding: 20px 24px 23px; }
.primary-panel, .library-panel { min-width: 0; min-height: 0; display: flex; flex-direction: column; overflow: hidden; border: 1px solid #e8eeeb; border-radius: var(--radius); background: var(--surface); box-shadow: 0 8px 24px rgba(31,61,49,.035); }
.panel-topline { min-height: 46px; display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 0 21px; border-bottom: 1px solid #edf1ef; }
.mode-label, .panel-topline-right, .scope-label, .privacy-label { display: flex; align-items: center; gap: 8px; }
.mode-label { color: #74827c; font-size: 10px; font-weight: 800; letter-spacing: .14em; }
.mode-icon { width: 24px; height: 24px; display: grid; place-items: center; border-radius: 7px; color: #258862; background: #eaf7ef; }
.panel-topline-right { gap: 15px; color: #8b9791; font-size: 11px; }
.scope-label { color: #547365; }
.privacy-label { color: #929d98; }
.conversation-scroll, .search-scroll { min-height: 0; flex: 1; overflow-y: auto; scrollbar-width: thin; scrollbar-color: #dfe8e3 transparent; }
.welcome-state { max-width: 710px; min-height: 100%; display: flex; flex-direction: column; justify-content: center; margin: 0 auto; padding: 34px 38px 27px; }
.welcome-orbit { position: relative; width: 52px; height: 52px; display: grid; place-items: center; margin-bottom: 21px; }
.welcome-mark { position: relative; z-index: 2; width: 42px; height: 42px; display: grid; place-items: center; border: 1px solid #cfebdd; border-radius: 15px; color: #20865f; background: linear-gradient(145deg, #eefaf2, #dff4e8); box-shadow: 0 8px 20px rgba(54,143,101,.11); }
.orbit-ring { position: absolute; inset: 0; border: 1px solid #edf3ef; border-radius: 50%; }
.orbit-dot { position: absolute; z-index: 3; border: 2px solid white; border-radius: 50%; background: #62c792; }
.dot-one { width: 8px; height: 8px; top: 3px; right: 5px; }
.dot-two { width: 5px; height: 5px; bottom: 5px; left: 1px; background: #96c7e4; }
.eyebrow { display: flex; align-items: center; gap: 8px; color: #62927b; font-size: 10px; font-weight: 800; letter-spacing: .16em; }
.eyebrow-line { width: 17px; height: 1px; display: inline-block; background: #62bc8a; }
.welcome-copy h1, .search-intro h1 { margin: 11px 0 10px; color: #1d302a; font-size: clamp(34px, 3.2vw, 46px); line-height: 1.08; letter-spacing: -.055em; font-weight: 680; }
.welcome-copy h1 em, .search-intro h1 em { color: #2e9872; font-style: normal; }
.welcome-copy > p, .search-intro > p { max-width: 500px; margin: 0; color: #7b8983; font-size: 14px; line-height: 1.75; }
.first-upload-card { display: flex; flex-direction: column; align-items: center; margin-top: 24px; padding: 20px 18px 16px; border: 1px dashed #c8ded1; border-radius: 14px; background: linear-gradient(135deg, #f8fcf9, #f4faf6); text-align: center; transition: .2s ease; }
.first-upload-card.drag-active, .library-upload.drag-active { border-color: #43b585; background: #effbf4; box-shadow: 0 0 0 4px rgba(40,165,112,.08); }
.upload-visual { width: 41px; height: 41px; display: grid; place-items: center; margin-bottom: 9px; border: 1px solid #d9eee1; border-radius: 13px; color: #29976d; background: white; box-shadow: 0 5px 12px rgba(42,132,87,.07); }
.upload-title { color: #33463f; font-size: 14px; font-weight: 700; }
.first-upload-card > p { margin: 5px 0 13px; color: #87958f; font-size: 12px; }
.button-primary, .button-secondary { display: inline-flex; align-items: center; justify-content: center; gap: 7px; min-height: 34px; padding: 0 13px; border: 1px solid transparent; border-radius: 8px; font-size: 12px; font-weight: 680; cursor: pointer; transition: .16s; }
.button-primary { color: white; border-color: #187c5b; background: linear-gradient(135deg, #2bb17d, #18815e); box-shadow: 0 4px 11px rgba(31,144,98,.17); }
.button-primary:hover { background: linear-gradient(135deg, #239f70, #126e50); box-shadow: 0 6px 15px rgba(31,144,98,.23); transform: translateY(-1px); }
.button-primary:disabled, .button-secondary:disabled { opacity: .55; cursor: wait; transform: none; }
.upload-cta { min-height: 35px; padding: 0 14px; }
.upload-meta { display: flex; align-items: center; gap: 7px; margin-top: 11px; color: #8a9792; font-size: 10px; }
.upload-meta span:nth-child(-n+2) { padding: 2px 5px; border: 1px solid #e2eae5; border-radius: 4px; color: #728179; background: white; font-weight: 650; }
.upload-meta i { width: 3px; height: 3px; border-radius: 50%; background: #bdc8c2; }
.suggestion-area { margin-top: 27px; }
.suggestion-label { margin-bottom: 9px; color: #73827b; font-size: 11px; font-weight: 700; }
.suggestion-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
.suggestion-card { min-width: 0; display: flex; align-items: center; gap: 8px; padding: 10px 9px; border: 1px solid #e9efeb; border-radius: 10px; background: #fff; text-align: left; cursor: pointer; transition: .17s; }
.suggestion-card:hover { border-color: #cce6d7; background: #f9fcfa; transform: translateY(-1px); }
.suggestion-card > span:nth-child(2) { min-width: 0; flex: 1; display: grid; gap: 4px; }
.suggestion-card strong { color: #45564f; font-size: 11px; font-weight: 680; }
.suggestion-card small { color: #95a099; font-size: 10px; }
.suggestion-card > svg:last-child { color: #98aaa0; }
.suggestion-icon, .stat-icon { width: 28px; height: 28px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 8px; }
.sage { color: #378b66; background: #e9f6ee; }
.lavender { color: #7766a9; background: #f1effa; }
.peach { color: #bd7951; background: #fbf1e9; }
.sample-strip { margin-top: 22px; }
.sample-heading { display: flex; align-items: center; gap: 9px; margin-bottom: 8px; color: #89958f; font-size: 10px; font-weight: 800; letter-spacing: .12em; }
.sample-rule, .source-heading-line { height: 1px; flex: 1; background: #edf1ee; }
.sample-list { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.sample-button { min-width: 0; display: flex; align-items: center; gap: 8px; padding: 9px; border: 1px solid #e9efeb; border-radius: 9px; background: white; text-align: left; cursor: pointer; transition: .16s; }
.sample-button:hover, .example-card:hover { border-color: #cae5d5; background: #f8fcf9; }
.sample-button:disabled, .example-card:disabled { opacity: .6; cursor: wait; }
.sample-file-icon { width: 28px; height: 28px; }
.sample-copy { min-width: 0; flex: 1; display: grid; gap: 3px; }
.sample-copy strong { overflow: hidden; color: #506159; font-size: 11px; font-weight: 650; text-overflow: ellipsis; white-space: nowrap; }
.sample-copy small { color: #9ba59f; font-size: 10px; }
.sample-arrow { color: #88a192; }
.composer-area { padding: 12px 20px 13px; border-top: 1px solid #eef2ef; background: linear-gradient(180deg, #fff, #fcfdfc); }
.composer-suggestions { display: flex; flex-wrap: wrap; gap: 7px; margin: 0 0 9px; }
.composer-suggestions button { display: inline-flex; align-items: center; gap: 5px; padding: 5px 8px; border: 1px solid #e7eeea; border-radius: 99px; color: #74847c; background: white; font-size: 10px; cursor: pointer; }
.composer-suggestions button:hover { color: #317e5c; border-color: #cde5d6; background: #f5faf6; }
.composer-box { padding: 9px 10px 8px 12px; border: 1px solid #dce7e1; border-radius: 12px; background: #fff; box-shadow: 0 3px 10px rgba(31,61,49,.035); transition: border-color .17s, box-shadow .17s; }
.composer-box:focus-within { border-color: #8ac9a8; box-shadow: 0 0 0 3px rgba(48,166,109,.08); }
.composer-input { width: 100%; min-height: 40px; max-height: 120px; resize: vertical; padding: 2px 1px 8px; border: 0; outline: 0; color: #33443e; background: transparent; font-size: 13px; line-height: 1.5; }
.composer-input::placeholder { color: #a2ada7; }
.composer-input:focus-visible { outline: 0; }
.composer-toolbar, .composer-context, .composer-actions { display: flex; align-items: center; }
.composer-toolbar { justify-content: space-between; gap: 10px; }
.composer-context { min-width: 0; gap: 7px; color: #8c9892; font-size: 10px; }
.context-icon { display: grid; color: #6e9480; }
.context-separator { width: 3px; height: 3px; border-radius: 50%; background: #c6d0ca; }
.composer-actions { gap: 10px; }
.keyboard-hint { display: inline-flex; align-items: center; gap: 5px; color: #a0aaa4; font-size: 10px; }
.keyboard-hint kbd { min-width: 17px; height: 17px; display: grid; place-items: center; border: 1px solid #e8ede9; border-radius: 4px; color: #839189; background: #fafcfb; font-size: 11px; }
.send-button { width: 31px; height: 31px; display: grid; place-items: center; border: 0; border-radius: 9px; color: white; background: linear-gradient(140deg,#30b77f,#18835f); box-shadow: 0 3px 9px rgba(30,143,97,.2); cursor: pointer; transition: .16s; }
.send-button:hover:not(:disabled) { background: #13734f; transform: translateY(-1px); }
.send-button:disabled { color: #aebbb4; background: #edf1ee; box-shadow: none; cursor: not-allowed; }
.composer-footnote { display: flex; align-items: center; justify-content: center; gap: 5px; margin-top: 8px; color: #a0aaa4; font-size: 10px; }
.composer-footnote > svg { color: #83a994; }
.composer-footnote button { padding: 0; border: 0; color: #2e9069; background: transparent; font-size: 10px; font-weight: 650; cursor: pointer; }
.message-list { max-width: 760px; margin: 0 auto; padding: 23px 35px 29px; }
.conversation-date { display: flex; align-items: center; gap: 10px; margin: 0 0 23px; }
.conversation-date span { height: 1px; flex: 1; background: #edf1ee; }
.conversation-date small { color: #a2ada7; font-size: 9px; font-weight: 800; letter-spacing: .16em; }
.message-row { display: flex; align-items: flex-start; gap: 10px; margin-bottom: 22px; }
.message-avatar { width: 29px; height: 29px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 9px; font-size: 12px; font-weight: 750; }
.message-avatar.assistant { color: #267f5a; border: 1px solid #d6eee0; background: #ecf8f0; }
.message-avatar.user { color: #6b5d9d; border: 1px solid #e7e2f3; background: #f2eff9; }
.message-body { min-width: 0; flex: 1; }
.message-heading { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; min-height: 29px; margin-bottom: 5px; }
.message-heading strong { color: #42534c; font-size: 12px; font-weight: 720; }
.message-heading > span { color: #9aa59f; font-size: 10px; }
.grounded-label { display: inline-flex; align-items: center; gap: 4px; color: #32916b !important; }
.context-label { padding: 3px 6px; border-radius: 5px; color: #a2743b !important; background: #fbf5e9; }
.message-text { color: #475850; font-size: 13px; line-height: 1.75; white-space: pre-wrap; overflow-wrap: anywhere; }
.message-user .message-text { color: #394a43; }
.message-error .message-text { color: #a95148; }
.source-group { margin-top: 14px; }
.source-heading { display: flex; align-items: center; gap: 9px; margin-bottom: 7px; color: #8a9891; font-size: 9px; font-weight: 800; letter-spacing: .12em; }
.source-cards { display: grid; grid-template-columns: 1fr; gap: 6px; }
.source-card { padding: 8px 9px; border: 1px solid #e8efea; border-radius: 8px; background: #fbfdfb; }
.source-card-top, .retrieved-card-header { display: flex; align-items: center; gap: 7px; min-width: 0; }
.source-file-icon { width: 22px; height: 22px; border-radius: 6px; color: #548d70; background: #edf6ef; }
.source-card-top > strong, .retrieved-card-header > strong { min-width: 0; overflow: hidden; color: #5a6b62; font-size: 10px; font-weight: 680; text-overflow: ellipsis; white-space: nowrap; }
.source-page { padding: 3px 5px; border-radius: 4px; color: #88958e; background: #f0f3f1; font-size: 9px; white-space: nowrap; }
.source-score { margin-left: auto; color: #508b6a; font-size: 10px; font-weight: 700; }
.source-card p { display: -webkit-box; overflow: hidden; margin: 7px 0 0; color: #7b8982; font-size: 11px; line-height: 1.6; -webkit-line-clamp: 3; -webkit-box-orient: vertical; }
.typing-row { margin-top: -5px; }
.typing-card { height: 31px; display: inline-flex; align-items: center; gap: 9px; padding: 0 10px; border: 1px solid #e8efea; border-radius: 9px; color: #8d9992; background: #fbfdfb; font-size: 11px; }
.typing-dots { display: flex; gap: 3px; }
.typing-dots i { width: 4px; height: 4px; border-radius: 50%; background: #42a77b; animation: pulse-dot 1s infinite ease-in-out; }
.typing-dots i:nth-child(2) { animation-delay: .14s; }
.typing-dots i:nth-child(3) { animation-delay: .28s; }
@keyframes pulse-dot { 0%, 80%, 100% { opacity: .35; transform: translateY(0); } 40% { opacity: 1; transform: translateY(-3px); } }
.control-rail { min-width: 0; display: flex; flex-direction: column; gap: 11px; overflow-y: auto; padding-bottom: 3px; scrollbar-width: thin; scrollbar-color: #dce5df transparent; }
.rail-card { padding: 14px; border: 1px solid #e8eeeb; border-radius: 13px; background: white; box-shadow: 0 5px 16px rgba(31,61,49,.025); }
.collection-card { background: radial-gradient(ellipse at top right, rgba(223,245,231,.65), transparent 55%), #fff; }
.rail-card-heading, .rail-card-title { display: flex; align-items: center; gap: 9px; }
.rail-card-heading { justify-content: space-between; align-items: flex-start; }
.rail-card-heading > div { display: grid; gap: 5px; }
.rail-eyebrow { color: #829189; font-size: 9px; font-weight: 800; letter-spacing: .14em; }
.rail-card-heading strong { color: #34463e; font-size: 13px; font-weight: 720; }
.collection-live { display: inline-flex; align-items: center; gap: 5px; padding: 4px 6px; border: 1px solid #d9eee1; border-radius: 99px; color: #3d9068; background: #f3faf5; font-size: 9px; font-weight: 800; letter-spacing: .08em; }
.collection-live i { width: 5px; height: 5px; border-radius: 50%; background: #47b981; }
.collection-metrics { display: flex; align-items: center; gap: 19px; margin: 17px 0 11px; }
.collection-metrics > div:not(.metric-divider) { display: grid; gap: 3px; }
.collection-metrics strong { color: #253b31; font-size: 19px; font-weight: 740; letter-spacing: -.045em; }
.collection-metrics span { color: #89958e; font-size: 10px; }
.metric-divider { width: 1px; height: 29px; background: #e8eee9; }
.collection-progress { height: 4px; overflow: hidden; border-radius: 99px; background: #eef3ef; }
.collection-progress span { height: 100%; display: block; border-radius: inherit; background: linear-gradient(90deg,#4bc38b,#8cd9a8); transition: width .25s; }
.collection-foot { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 10px; color: #87958e; font-size: 10px; }
.collection-foot span, .collection-foot button { display: inline-flex; align-items: center; gap: 5px; }
.collection-foot button { padding: 0; border: 0; color: #2c8b63; background: transparent; font-size: 10px; font-weight: 700; cursor: pointer; }
.rail-card-title { margin-bottom: 14px; }
.rail-title-icon { width: 27px; height: 27px; display: grid; place-items: center; flex: 0 0 auto; border-radius: 8px; color: #34845e; background: #ebf6ee; }
.rail-title-icon.violet { color: #7765a8; background: #f2eff9; }
.rail-card-title > div, .chunking-card summary > span:nth-child(2) { min-width: 0; flex: 1; display: grid; gap: 3px; }
.rail-card-title strong, .chunking-card summary strong { color: #45574f; font-size: 12px; font-weight: 720; }
.rail-card-title small, .chunking-card summary small { color: #9aa59f; font-size: 10px; }
.field-label { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin: 14px 0 7px; color: #8d9993; font-size: 9px; font-weight: 800; letter-spacing: .1em; }
.field-label span { color: #408565; font-size: 10px; letter-spacing: 0; }
.range-input { width: 100%; height: 4px; display: block; accent-color: #36aa79; cursor: pointer; }
.range-caption { display: flex; justify-content: space-between; margin-top: 5px; color: #a0aaa4; font-size: 9px; }
.select-control, .number-input { width: 100%; min-height: 32px; padding: 0 9px; border: 1px solid #e6ece8; border-radius: 7px; color: #53635b; background: #fbfcfb; font-size: 11px; outline: none; }
.select-control:focus, .number-input:focus { border-color: #9bceb0; box-shadow: 0 0 0 3px rgba(45,159,105,.07); }
.model-card .rail-card-title { margin-bottom: 2px; }
.rail-settings-button { width: 27px; height: 27px; display: grid; place-items: center; border: 1px solid #e8eeeb; border-radius: 7px; color: #89958f; background: white; cursor: pointer; }
.rail-settings-button:hover { color: #287f5b; border-color: #cfe6d8; }
.model-state { display: flex; align-items: center; gap: 6px; margin-top: 6px; color: #92a099; font-size: 9px; }
.state-dot, .config-status-dot { width: 6px; height: 6px; flex: 0 0 auto; border-radius: 50%; background: #d9a65c; }
.state-ready .state-dot, .config-status-dot.configured { background: #42ae79; box-shadow: 0 0 0 3px rgba(66,174,121,.1); }
.state-missing { color: #a4814c; }
.modal-hint code { padding: 1px 3px; border-radius: 3px; color: #69583e; background: rgba(144,117,68,.1); font-size: .95em; }
.chunking-card { padding: 0 14px; }
.chunking-card summary { min-height: 56px; display: flex; align-items: center; gap: 9px; cursor: pointer; list-style: none; }
.chunking-card summary::-webkit-details-marker { display: none; }
.details-chevron { color: #9ba69f; transition: transform .18s; }
.chunking-card[open] .details-chevron { transform: rotate(180deg); }
.chunking-fields { padding: 0 0 13px; }
.chunking-fields .field-label { margin-top: 10px; }
.chunking-fields p { margin: 8px 0 0; color: #a0aaa4; font-size: 9px; line-height: 1.45; }
.rail-note { display: flex; align-items: flex-start; gap: 8px; padding: 2px 4px; color: #84918a; }
.note-sparkle { color: #4a9b74; }
.rail-note p { margin: 0; font-size: 10px; line-height: 1.6; }
.search-scroll { padding: 34px clamp(25px,4vw,56px); }
.search-intro { max-width: 650px; margin: 8px auto 26px; }
.search-intro h1 { font-size: clamp(31px, 3.2vw, 42px); }
.search-loading, .no-results, .search-hint { max-width: 650px; display: flex; align-items: center; gap: 9px; margin: 0 auto; padding: 13px; border: 1px solid #e8efea; border-radius: 10px; color: #708079; background: #fbfdfb; font-size: 12px; }
.no-results, .search-hint { flex-direction: column; justify-content: center; padding: 32px 18px; text-align: center; }
.no-results > svg, .search-hint .hint-icon { color: #60a17b; }
.no-results strong, .search-hint strong { color: #4a5b53; font-size: 13px; }
.no-results span, .search-hint p { max-width: 360px; margin: 0; color: #919d96; font-size: 11px; line-height: 1.6; }
.search-result-list { max-width: 690px; display: grid; gap: 9px; margin: 0 auto; }
.results-heading { display: flex; align-items: center; justify-content: space-between; color: #53655c; font-size: 12px; }
.results-heading span { color: #92a099; font-size: 10px; }
.retrieved-card { padding: 11px 12px; border: 1px solid #e7ede9; border-radius: 10px; background: white; }
.retrieved-card-header { gap: 8px; }
.result-index { color: #a2ada6; font: 9px ui-monospace, SFMono-Regular, Menlo, monospace; }
.retrieved-card-header .source-file-icon { width: 24px; height: 24px; }
.score-pill { margin-left: auto; padding: 4px 7px; border: 1px solid #dcefe3; border-radius: 99px; color: #428965; background: #f1faf4; font-size: 9px; font-weight: 700; white-space: nowrap; }
.retrieved-card > p { margin: 11px 0; color: #62716a; font-size: 12px; line-height: 1.7; white-space: pre-wrap; }
.retrieved-footer { display: flex; gap: 12px; color: #a0aaa4; font-size: 9px; }
.library-layout { display: block; }
.library-panel { overflow-y: auto; padding: 27px clamp(21px,3vw,40px) 35px; }
.library-page-header { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin-bottom: 22px; }
.library-page-header h1 { margin: 9px 0 5px; color: #20342c; font-size: 31px; letter-spacing: -.045em; }
.library-page-header p { margin: 0; color: #839088; font-size: 12px; }
.library-stats { display: grid; grid-template-columns: repeat(3,1fr); gap: 10px; margin-bottom: 15px; }
.library-stat { min-height: 70px; display: flex; align-items: center; gap: 11px; padding: 12px; border: 1px solid #e8eeeb; border-radius: 10px; background: #fcfdfc; }
.library-stat .stat-icon { width: 34px; height: 34px; }
.library-stat > div { display: grid; gap: 3px; }
.library-stat small { color: #99a39e; font-size: 9px; font-weight: 800; letter-spacing: .1em; }
.library-stat strong { color: #43544b; font-size: 15px; font-weight: 720; }
.library-stat:nth-child(3) strong { font-size: 12px; }
.library-upload { display: flex; align-items: center; gap: 11px; padding: 12px; border: 1px dashed #cfe2d6; border-radius: 10px; background: #f8fcf9; transition: .2s; }
.library-upload-icon { width: 32px; height: 32px; display: grid; place-items: center; border: 1px solid #dfefe4; border-radius: 9px; color: #3a9b70; background: white; }
.library-upload > div { min-width: 0; flex: 1; display: grid; gap: 4px; }
.library-upload strong { color: #52635a; font-size: 11px; font-weight: 690; }
.library-upload small { color: #97a29b; font-size: 10px; }
.button-secondary { min-height: 30px; color: #47765d; border-color: #dce9e0; background: white; }
.button-secondary:hover { color: #28764f; border-color: #bdddc9; background: #f5fbf7; }
.table-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 24px 0 10px; }
.table-toolbar > div { display: grid; gap: 4px; }
.table-toolbar strong { color: #44564d; font-size: 13px; }
.table-toolbar span { color: #9aa59f; font-size: 10px; }
.clear-button { display: inline-flex; align-items: center; gap: 6px; padding: 6px 8px; border: 1px solid transparent; border-radius: 7px; color: #a16b64; background: transparent; font-size: 10px; cursor: pointer; }
.clear-button:hover:not(:disabled) { border-color: #f1dedb; background: #fff7f6; }
.clear-button:disabled { opacity: .45; cursor: not-allowed; }
.document-table-wrap { overflow-x: auto; border: 1px solid #e9eeeb; border-radius: 10px; }
.document-table { width: 100%; border-collapse: collapse; text-align: left; white-space: nowrap; }
.document-table th { padding: 9px 12px; border-bottom: 1px solid #e9efeb; color: #99a39d; background: #fafcfb; font-size: 9px; font-weight: 800; letter-spacing: .1em; }
.document-table td { padding: 9px 12px; border-bottom: 1px solid #f0f3f1; color: #87938c; font-size: 10px; }
.document-table tbody tr:last-child td { border-bottom: 0; }
.document-table tbody tr:hover { background: #fbfdfb; }
.table-file { display: flex; align-items: center; gap: 8px; }
.table-file .file-type-mark { width: 28px; height: 28px; }
.table-file > span:nth-child(2) { min-width: 140px; display: grid; gap: 4px; }
.table-file strong { max-width: 280px; overflow: hidden; color: #53645b; font-size: 11px; font-weight: 670; text-overflow: ellipsis; }
.table-file small { color: #a0aaa4; font-size: 9px; }
.table-chunk-count { padding: 4px 6px; border-radius: 5px; color: #578268; background: #f0f8f2; font-size: 10px; font-weight: 650; }
.delete-table-button { width: 26px; height: 26px; display: grid; place-items: center; border: 0; border-radius: 6px; color: #a9aaa1; background: transparent; cursor: pointer; }
.delete-table-button:hover { color: #b55950; background: #fff2f0; }
.examples-section { margin-top: 24px; }
.examples-title { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
.examples-title > div { display: grid; gap: 4px; }
.examples-title strong { color: #4b5d54; font-size: 12px; }
.examples-title span:not(.examples-badge) { color: #99a39d; font-size: 10px; }
.examples-badge { padding: 4px 6px; border-radius: 5px; color: #6e8c78; background: #f0f7f2; font-size: 9px; font-weight: 800; letter-spacing: .08em; }
.example-grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(220px,1fr)); gap: 8px; }
.example-card { min-width: 0; display: flex; align-items: flex-start; gap: 9px; padding: 10px; border: 1px solid #e8eeeb; border-radius: 9px; color: #809087; background: white; text-align: left; cursor: pointer; transition: .16s; }
.example-card > svg:last-child { margin: 2px 0 0 auto; flex: 0 0 auto; }
.example-copy { min-width: 0; flex: 1; display: grid; gap: 5px; }
.example-copy strong { color: #53645a; font-size: 11px; font-weight: 680; }
.example-copy small { color: #8e9a93; font-size: 10px; line-height: 1.5; }
.example-copy em { color: #a1aaa5; font-size: 9px; font-style: normal; }
.library-empty, .library-loading { min-height: 125px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; border: 1px dashed #e2ebe5; border-radius: 10px; color: #95a099; text-align: center; }
.empty-library-icon { width: 38px; height: 38px; display: grid; place-items: center; margin-bottom: 2px; border-radius: 11px; color: #4c9c73; background: #eff8f1; }
.library-empty strong { color: #55655d; font-size: 12px; }
.library-empty p { max-width: 360px; margin: 0; font-size: 10px; line-height: 1.5; }
.library-loading { min-height: 90px; flex-direction: row; font-size: 11px; }
.page-error { display: flex; align-items: center; gap: 8px; margin: 12px 24px 0; padding: 9px 12px; border: 1px solid #f0dfda; border-radius: 9px; color: #9a594e; background: #fff8f6; font-size: 11px; }
.page-error span { flex: 1; }
.page-error button { border: 0; color: #9a594e; background: transparent; font-size: 11px; font-weight: 700; cursor: pointer; }
.visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; clip-path: inset(50%); }
.toast-stack { position: fixed; top: 15px; right: 17px; z-index: 100; display: grid; gap: 8px; width: min(340px, calc(100vw - 28px)); }
.toast-card { display: flex; align-items: flex-start; gap: 9px; padding: 11px; border: 1px solid #e5ece7; border-radius: 11px; background: white; box-shadow: 0 12px 30px rgba(17,50,36,.14); }
.toast-icon { display: grid; margin-top: 1px; color: #42976b; }
.toast-error .toast-icon { color: #ba6055; }
.toast-info .toast-icon { color: #588a70; }
.toast-copy { min-width: 0; flex: 1; display: grid; gap: 3px; }
.toast-copy strong { color: #40524a; font-size: 11px; }
.toast-copy small { color: #849189; font-size: 10px; line-height: 1.5; }
.toast-card > button { width: 20px; height: 20px; display: grid; place-items: center; border: 0; border-radius: 5px; color: #a0aaa4; background: transparent; cursor: pointer; }
.toast-enter-active, .toast-leave-active, .toast-move { transition: all .2s ease; }
.toast-enter-from, .toast-leave-to { opacity: 0; transform: translateY(-7px); }
.modal-backdrop { position: fixed; inset: 0; z-index: 90; display: grid; place-items: center; padding: 18px; background: rgba(13,31,24,.36); backdrop-filter: blur(4px); }
.settings-modal { width: min(470px, 100%); padding: 21px; border: 1px solid #e5ece7; border-radius: 17px; background: white; box-shadow: 0 24px 70px rgba(15,43,30,.23); animation: modal-in .18s ease-out; }
@keyframes modal-in { from { opacity: 0; transform: translateY(8px) scale(.99); } to { opacity: 1; transform: translateY(0) scale(1); } }
.modal-heading { display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; }
.modal-icon { width: 35px; height: 35px; display: grid; place-items: center; border: 1px solid #d9ede0; border-radius: 10px; color: #30835e; background: #eef8f1; }
.modal-heading .icon-button { width: 30px; height: 30px; border-radius: 7px; color: #829087; }
.modal-heading .icon-button:hover { background: #f2f6f3; }
.settings-modal h2 { margin: 8px 0 7px; color: #25392f; font-size: 25px; letter-spacing: -.04em; }
.modal-intro { margin: 0; color: #7e8b83; font-size: 12px; line-height: 1.7; }
.config-status-list { display: grid; gap: 8px; margin: 18px 0; }
.config-status-list > div { display: flex; align-items: center; gap: 9px; padding: 10px; border: 1px solid #ebf0ec; border-radius: 9px; background: #fcfdfc; }
.config-status-list > div > span:nth-child(2) { min-width: 0; flex: 1; display: grid; gap: 3px; }
.config-status-list strong { color: #526259; font-size: 11px; }
.config-status-list small { color: #98a29c; font-size: 10px; }
.config-status-list code { padding: 4px 5px; border-radius: 4px; color: #7a887f; background: #f0f4f1; font-size: 9px; }
.modal-hint { display: flex; align-items: flex-start; gap: 9px; padding: 11px; border: 1px solid #dfece3; border-radius: 9px; color: #428263; background: #f5faf6; }
.modal-hint > svg { flex: 0 0 auto; }
.modal-hint strong { color: #537160; font-size: 11px; }
.modal-hint p { margin: 5px 0 0; color: #819088; font-size: 10px; line-height: 1.6; }
.modal-footer { display: flex; align-items: center; justify-content: space-between; margin-top: 18px; padding-top: 13px; border-top: 1px solid #edf1ee; }
.modal-footer > span { display: flex; align-items: center; gap: 7px; color: #829188; font-size: 10px; }
.modal-footer .online-dot { width: 6px; height: 6px; box-shadow: none; }
.spin { animation: spin .85s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.sidebar-scrim { display: none; }

/* Raise contrast for secondary copy while keeping the dark navigation readable. */
.side-section-label, .library-heading, .workspace-name small, .muted-count { color: #a3b5ab; }
.sidebar-empty p, .side-document-copy small, .row-count, .storage-mini span, .sidebar-settings, .sidebar-user span { color: #a9b9b0; }
.breadcrumbs > span, .panel-topline-right, .privacy-label, .welcome-copy > p, .search-intro > p,
.suggestion-label, .suggestion-card small, .sample-heading, .sample-copy small,
.composer-context, .keyboard-hint, .composer-footnote, .message-heading > span,
.source-heading, .source-card p, .rail-eyebrow, .collection-foot, .collection-metrics span,
.field-label, .range-caption, .chunking-fields p, .rail-note, .results-heading span,
.no-results span, .search-hint p, .library-page-header p, .library-stat small,
.library-upload small, .table-toolbar > div > span, .document-table th, .document-table td,
.table-file small, .examples-title > div > span, .example-copy small, .example-copy em,
.library-empty p, .library-loading, .modal-intro, .config-status-list small, .modal-hint p,
.modal-footer > span, .toast-copy small { color: #65756c; }
.model-state.state-ready { color: #4e7a60; }
.model-state.state-missing { color: #896a3e; }
.message-heading .grounded-label { color: #287a53; }
.message-heading .context-label { color: #8c622d; }
.source-page { color: #65736a; }
.delete-table-button { color: #748178; }
.search-loading { color: #5d6f65; }

@media (max-width: 1240px) {
  .app-shell { grid-template-columns: 238px minmax(0, 1fr); }
  .workspace-grid { grid-template-columns: minmax(360px,1fr) 270px; gap: 13px; padding: 16px; }
  .suggestion-card { padding: 9px 7px; gap: 6px; }
  .suggestion-icon { width: 25px; height: 25px; }
}
@media (max-width: 1020px) {
  .workspace-grid { grid-template-columns: minmax(0,1fr); }
  .primary-panel { min-height: 620px; }
  .control-rail { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); overflow: visible; }
  .rail-note { align-self: center; }
  .workspace-grid:not(.library-layout) { height: auto; }
}
@media (max-width: 760px) {
  .app-shell { display: block; }
  .sidebar { position: fixed; top: 0; bottom: 0; left: 0; width: 274px; min-height: 0; height: 100dvh; transform: translateX(-103%); transition: transform .22s ease; box-shadow: 18px 0 45px rgba(8,30,20,.2); }
  .sidebar.sidebar-open { transform: translateX(0); }
  .sidebar-close, .mobile-menu { display: grid !important; }
  .sidebar-close { margin-left: auto; color: #91a49a; }
  .sidebar-scrim { position: fixed; inset: 0; z-index: 19; display: block; border: 0; background: rgba(13,32,24,.35); }
  .main-shell { min-height: 100dvh; }
  .topbar { height: 58px; padding: 0 13px; }
  .topbar-left, .topbar-actions { gap: 9px; }
  .mobile-menu { width: 30px; height: 30px; color: #586961; border: 1px solid #e6ece8; border-radius: 7px; background: white; }
  .breadcrumbs { gap: 5px; font-size: 11px; }
  .breadcrumbs > span { display: none; }
  .connection-pill { padding: 5px 7px; font-size: 10px; }
  .topbar-action { width: 29px; height: 29px; }
  .new-chat-button { padding: 6px 7px; font-size: 10px; }
  .workspace-grid { display: block; padding: 10px; }
  .primary-panel { min-height: calc(100dvh - 78px); border-radius: 13px; }
  .panel-topline { min-height: 42px; padding: 0 12px; }
  .panel-topline-right { gap: 8px; }
  .privacy-label { display: none; }
  .welcome-state { justify-content: flex-start; padding: 26px 17px 19px; }
  .welcome-copy h1 { font-size: 36px; }
  .suggestion-grid { grid-template-columns: 1fr; }
  .suggestion-card { padding: 10px; }
  .sample-list { grid-template-columns: 1fr; }
  .composer-area { padding: 10px 11px 12px; }
  .composer-footnote { flex-wrap: wrap; text-align: center; }
  .message-list { padding: 18px 13px; }
  .control-rail { grid-template-columns: 1fr; margin-top: 11px; }
  .search-scroll { padding: 26px 18px; }
  .library-panel { min-height: calc(100dvh - 78px); padding: 21px 15px; border-radius: 13px; }
  .library-page-header { align-items: flex-start; flex-direction: column; }
  .library-page-header h1 { font-size: 27px; }
  .library-stats { grid-template-columns: repeat(2,1fr); }
  .library-stat:nth-child(3) { grid-column: span 2; }
  .library-upload { flex-wrap: wrap; }
  .library-upload > div { width: calc(100% - 45px); flex: initial; }
  .library-upload .button-secondary { margin-left: 43px; }
  .document-table { min-width: 560px; }
  .page-error { margin: 9px 10px 0; }
}
@media (max-width: 420px) {
  .connection-pill { width: 27px; height: 27px; justify-content: center; overflow: hidden; padding: 0; font-size: 0; }
  .connection-pill .online-dot, .connection-pill .error-dot { width: 7px; height: 7px; }
  .connection-loading svg { width: 15px; }
  .topbar-actions { gap: 6px; }
  .composer-context { gap: 5px; font-size: 9px; }
  .keyboard-hint { display: none; }
  .library-stats { gap: 6px; }
}
</style>
