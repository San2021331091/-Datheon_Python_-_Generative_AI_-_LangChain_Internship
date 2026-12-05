"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { InvoiceView } from "@/components/invoice-view";
import { ResumeView } from "@/components/resume-view";
import {
  ApiRequestError,
  analyzeFileUpload,
  analyzeText,
  fetchDocumentTypes,
  fetchExamples,
  fetchHealth,
  fetchModels,
  previewPrompt,
} from "@/lib/api";
import type {
  AnalyzeResponse,
  DocumentType,
  DocumentTypeInfo,
  ExampleDocumentInfo,
  HealthResponse,
  InvoiceAnalysis,
  ModelOption,
  ModelsResponse,
  PromptPreviewResponse,
  ResumeAnalysis,
} from "@/lib/types";
import {
  AlertCircle,
  CheckCircle2,
  Code2,
  Copy,
  Download,
  Eye,
  FileText,
  FileUp,
  Layers,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

export function DocumentWorkbench() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState<string | null>(null);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [freeGptModelCount, setFreeGptModelCount] = useState<number>(0);
  const [modelCatalogAvailable, setModelCatalogAvailable] = useState<boolean>(false);
  const [docTypes, setDocTypes] = useState<DocumentTypeInfo[]>([]);
  const [examples, setExamples] = useState<ExampleDocumentInfo[]>([]);

  // Form state
  const [documentType, setDocumentType] = useState<DocumentType>("invoice");
  const [inputMode, setInputMode] = useState<"text" | "upload">("text");
  const [documentText, setDocumentText] = useState<string>("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>(
    "nvidia/nemotron-3.5-super-vl:free"
  );
  const [customModel, setCustomModel] = useState<string>("");
  const [includeFewShot, setIncludeFewShot] = useState<boolean>(true);
  const [strictSchema, setStrictSchema] = useState<boolean>(true);
  const [customInstructions, setCustomInstructions] = useState<string>("");
  const [selectedFields, setSelectedFields] = useState<string[]>([]);

  // Execution state
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isPreviewing, setIsPreviewing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [errorDetails, setErrorDetails] = useState<string[]>([]);
  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);
  const [promptPreview, setPromptPreview] = useState<PromptPreviewResponse | null>(null);
  const [outputTab, setOutputTab] = useState<string>("structured");
  const [jsonViewMode, setJsonViewMode] = useState<"full" | "selected">("full");
  const [copied, setCopied] = useState<boolean>(false);

  const applyBootstrapData = useCallback(
    (
      h: HealthResponse,
      m: ModelsResponse,
      dt: DocumentTypeInfo[],
      ex: ExampleDocumentInfo[]
    ) => {
      setBackendOffline(null);
      setHealth(h);
      setModels(m.models);
      setFreeGptModelCount(m.free_gpt_models_found ?? 0);
      setModelCatalogAvailable(m.openrouter_catalog_status === "available");
      setSelectedModel(m.default_model);
      setDocTypes(dt);
      setExamples(ex);

      const initialDoc = ex.find((item) => item.document_type === "invoice");
      if (initialDoc) {
        setDocumentText((prev) => (prev.trim() ? prev : initialDoc.content));
      }
      const initialSpec = dt.find((item) => item.document_type === "invoice");
      if (initialSpec) {
        setSelectedFields((prev) =>
          prev.length > 0 ? prev : initialSpec.fields
        );
      }
    },
    []
  );

  const loadBootstrap = useCallback(async () => {
    setBackendOffline(null);
    try {
      const [h, m, dt, ex] = await Promise.all([
        fetchHealth(),
        fetchModels(),
        fetchDocumentTypes(),
        fetchExamples(),
      ]);
      applyBootstrapData(h, m, dt, ex);
    } catch (err) {
      setBackendOffline(
        err instanceof Error
          ? err.message
          : "Unable to connect to the FastAPI backend on port 8000."
      );
    }
  }, [applyBootstrapData]);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetchHealth(),
      fetchModels(),
      fetchDocumentTypes(),
      fetchExamples(),
    ])
      .then(([h, m, dt, ex]) => {
        if (!active) return;
        applyBootstrapData(h, m, dt, ex);
      })
      .catch((err) => {
        if (!active) return;
        setBackendOffline(
          err instanceof Error
            ? err.message
            : "Unable to connect to the FastAPI backend on port 8000."
        );
      });
    return () => {
      active = false;
    };
  }, [applyBootstrapData]);

  const currentDocSpec = useMemo(
    () => docTypes.find((d) => d.document_type === documentType) ?? null,
    [docTypes, documentType]
  );

  const filteredExamples = useMemo(
    () => examples.filter((e) => e.document_type === documentType),
    [examples, documentType]
  );

  const isSubsetSelected = useMemo(() => {
    if (!currentDocSpec) return false;
    return (
      selectedFields.length > 0 &&
      selectedFields.length < currentDocSpec.fields.length
    );
  }, [currentDocSpec, selectedFields]);

  const effectiveModel = customModel.trim() || selectedModel;
  const isGeminiModel = effectiveModel.startsWith("gemini-");
  const selectedProviderName = isGeminiModel ? "Gemini" : "OpenRouter";
  const selectedProviderConfigured = health
    ? isGeminiModel
      ? health.gemini_api_configured
      : health.openrouter_api_configured
    : false;

  const handleDocumentTypeChange = (nextType: string) => {
    if (nextType !== "invoice" && nextType !== "resume") return;
    setDocumentType(nextType);
    setErrorMsg(null);
    setErrorDetails([]);
    setAnalysisResult(null);
    setPromptPreview(null);

    const spec = docTypes.find((d) => d.document_type === nextType);
    if (spec) {
      setSelectedFields(spec.fields);
    }

    const matchingExamples = examples.filter((e) => e.document_type === nextType);
    const matchesExistingExample = examples.some(
      (e) => e.content.trim() === documentText.trim()
    );
    if ((!documentText.trim() || matchesExistingExample) && matchingExamples[0]) {
      setDocumentText(matchingExamples[0].content);
    }
  };

  const toggleField = (fieldName: string, checked: boolean) => {
    setSelectedFields((prev) => {
      if (checked) {
        return prev.includes(fieldName) ? prev : [...prev, fieldName];
      }
      return prev.filter((item) => item !== fieldName);
    });
  };

  const handleSelectAllFields = () => {
    if (currentDocSpec) {
      setSelectedFields(currentDocSpec.fields);
    }
  };

  const handleClearFields = () => {
    setSelectedFields(["document_type"]);
  };

  const handlePreviewPrompt = async () => {
    setIsPreviewing(true);
    setErrorMsg(null);
    setErrorDetails([]);
    try {
      const fieldsParam = isSubsetSelected ? selectedFields : null;
      const preview = await previewPrompt({
        document_type: documentType,
        document_text:
          documentText.trim() || "<Paste or upload document content here>",
        extraction_fields: fieldsParam,
        custom_instructions: customInstructions.trim() || null,
        include_few_shot: includeFewShot,
        strict_schema: strictSchema,
      });
      setPromptPreview(preview);
      setOutputTab("prompt");
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setErrorMsg(err.message);
        setErrorDetails(err.errors ?? []);
      } else {
        setErrorMsg(err instanceof Error ? err.message : "Failed to preview prompt.");
      }
    } finally {
      setIsPreviewing(false);
    }
  };

  const handleAnalyze = async () => {
    setErrorMsg(null);
    setErrorDetails([]);
    setIsAnalyzing(true);
    setJsonViewMode("full");

    try {
      const fieldsParam = isSubsetSelected ? selectedFields : null;
      let res: AnalyzeResponse;

      if (inputMode === "upload") {
        if (!selectedFile) {
          setErrorMsg("Please select a .txt, .md, .pdf, .csv, or .json file to upload.");
          setIsAnalyzing(false);
          return;
        }
        res = await analyzeFileUpload({
          file: selectedFile,
          document_type: documentType,
          extraction_fields: fieldsParam,
          custom_instructions: customInstructions.trim() || null,
          include_few_shot: includeFewShot,
          strict_schema: strictSchema,
          model: effectiveModel,
        });
      } else {
        if (documentText.trim().length < 10) {
          setErrorMsg("Please enter at least 10 characters of document text.");
          setIsAnalyzing(false);
          return;
        }
        res = await analyzeText({
          document_type: documentType,
          document_text: documentText,
          extraction_fields: fieldsParam,
          custom_instructions: customInstructions.trim() || null,
          include_few_shot: includeFewShot,
          strict_schema: strictSchema,
          model: effectiveModel,
          temperature: 0.0,
        });
      }

      setAnalysisResult(res);
      if (res.selected_data) {
        setJsonViewMode("selected");
      }
      setOutputTab("structured");
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setErrorMsg(err.message);
        setErrorDetails(err.errors ?? []);
      } else {
        setErrorMsg(err instanceof Error ? err.message : "Document analysis failed.");
      }
    } finally {
      setIsAnalyzing(false);
    }
  };

  const activeJsonPayload = useMemo(() => {
    if (!analysisResult) return null;
    if (jsonViewMode === "selected" && analysisResult.selected_data) {
      return analysisResult.selected_data;
    }
    return analysisResult.data;
  }, [analysisResult, jsonViewMode]);

  const handleCopyJson = async () => {
    if (!activeJsonPayload) return;
    await navigator.clipboard.writeText(JSON.stringify(activeJsonPayload, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadJson = () => {
    if (!activeJsonPayload) return;
    const blob = new Blob([JSON.stringify(activeJsonPayload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${documentType}_analysis.json`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen overflow-x-hidden bg-muted/30">
      <header className="sticky top-0 z-20 border-b bg-background/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2.5 px-3 py-2.5 sm:gap-3 sm:px-6 sm:py-3">
          <div className="flex min-w-0 items-center gap-2.5 sm:gap-3">
            <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary text-primary-foreground sm:size-9">
              <Sparkles className="size-4" />
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-sm font-semibold tracking-tight sm:text-lg">
                DocuSchema AI
              </h1>
              <p className="truncate text-[11px] text-muted-foreground sm:text-xs">
                <span className="sm:hidden">Gemini · OpenRouter · FastAPI · Pydantic</span>
                <span className="hidden sm:inline">
                  Structured LLM Prompt Pipeline · Gemini + OpenRouter + FastAPI + Pydantic v2
                </span>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
            {health ? (
              <>
                <Badge
                  variant={selectedProviderConfigured ? "default" : "destructive"}
                  className="gap-1.5 text-[11px] sm:text-xs"
                >
                  <span
                    className={`size-1.5 rounded-full ${
                      selectedProviderConfigured ? "bg-emerald-400" : "bg-red-300"
                    }`}
                  />
                  {selectedProviderConfigured
                    ? `${selectedProviderName} Ready`
                    : `${selectedProviderName} Key Missing`}
                </Badge>
                <Badge
                  variant="outline"
                  className="hidden max-w-[220px] truncate font-mono text-xs md:inline-flex"
                >
                  {effectiveModel}
                </Badge>
              </>
            ) : (
              <Badge variant="destructive" className="gap-1 text-[11px] sm:text-xs">
                <AlertCircle className="size-3.5" />
                Backend Offline
              </Badge>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-3 py-4 sm:px-6 sm:py-6">
        {backendOffline && (
          <Alert variant="destructive" className="mb-4 sm:mb-6">
            <AlertCircle className="size-4" />
            <AlertTitle>FastAPI Backend Unavailable</AlertTitle>
            <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
              <span className="break-words">{backendOffline}</span>
              <Button size="sm" variant="outline" onClick={() => void loadBootstrap()}>
                <RefreshCw className="mr-1.5 size-3.5" />
                Retry Connection
              </Button>
            </AlertDescription>
          </Alert>
        )}

        <div className="grid grid-cols-1 gap-4 sm:gap-6 lg:grid-cols-12">
          {/* LEFT COLUMN: Input & Parameterized Prompt Configuration */}
          <div className="min-w-0 space-y-4 lg:col-span-5">
            <Card className="min-w-0">
              <CardHeader className="pb-3">
                <div>
                  <CardTitle className="text-base">1. Document Source</CardTitle>
                  <CardDescription>
                    Choose a document schema, load a sample, or upload a file.
                  </CardDescription>
                </div>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="space-y-2">
                  <Label>Document Type</Label>
                  <Tabs
                    value={documentType}
                    onValueChange={handleDocumentTypeChange}
                    className="w-full"
                  >
                    <TabsList className="grid w-full grid-cols-2">
                      <TabsTrigger value="invoice" className="text-xs sm:text-sm">
                        Invoice
                      </TabsTrigger>
                      <TabsTrigger value="resume" className="text-xs sm:text-sm">
                        Resume / CV
                      </TabsTrigger>
                    </TabsList>
                  </Tabs>
                  {currentDocSpec && (
                    <p className="text-xs text-muted-foreground">
                      {currentDocSpec.description}
                    </p>
                  )}
                </div>

                {filteredExamples.length > 0 && (
                  <div className="space-y-1.5">
                    <Label className="text-xs text-muted-foreground">
                      Quick Sample Documents
                    </Label>
                    <div className="grid grid-cols-1 gap-2 sm:flex sm:flex-wrap">
                      {filteredExamples.map((ex) => (
                        <Button
                          key={ex.id}
                          type="button"
                          variant="outline"
                          size="sm"
                          className="h-auto justify-start py-1.5 text-left sm:w-auto"
                          onClick={() => {
                            setInputMode("text");
                            setDocumentText(ex.content);
                            setErrorMsg(null);
                          }}
                          title={ex.description}
                        >
                          <FileText className="mr-1.5 size-3.5 shrink-0" />
                          <span className="truncate">{ex.title}</span>
                        </Button>
                      ))}
                    </div>
                  </div>
                )}

                <Tabs
                  value={inputMode}
                  onValueChange={(v) => setInputMode(v === "upload" ? "upload" : "text")}
                >
                  <TabsList className="grid w-full grid-cols-2">
                    <TabsTrigger value="text" className="text-xs sm:text-sm">
                      Paste Text
                    </TabsTrigger>
                    <TabsTrigger value="upload" className="text-xs sm:text-sm">
                      <span className="sm:hidden">Upload File</span>
                      <span className="hidden sm:inline">Upload (.txt, .pdf)</span>
                    </TabsTrigger>
                  </TabsList>

                  <TabsContent value="text" className="mt-3 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <Label htmlFor="doc-text">Raw Document Content</Label>
                      <span className="shrink-0 text-xs text-muted-foreground">
                        {documentText.length.toLocaleString()} chars
                      </span>
                    </div>
                    <Textarea
                      id="doc-text"
                      value={documentText}
                      onChange={(e) => setDocumentText(e.target.value)}
                      placeholder={
                        documentType === "invoice"
                          ? "Paste unstructured invoice text here..."
                          : "Paste unstructured resume/CV text here..."
                      }
                      className="min-h-[180px] font-mono text-xs leading-relaxed sm:min-h-[220px]"
                    />
                  </TabsContent>

                  <TabsContent value="upload" className="mt-3 space-y-3">
                    <Label htmlFor="doc-upload">Upload Document</Label>
                    <div className="rounded-lg border border-dashed p-4 text-center sm:p-5">
                      <FileUp className="mx-auto mb-2 size-6 text-muted-foreground" />
                      <p className="text-xs text-muted-foreground">
                        Supports .txt, .md, .pdf, .csv, .json (max 5 MB)
                      </p>
                      <Input
                        id="doc-upload"
                        type="file"
                        accept=".txt,.md,.pdf,.csv,.json"
                        className="mt-3 cursor-pointer text-xs"
                        onChange={(e) => {
                          const file = e.target.files?.[0] ?? null;
                          setSelectedFile(file);
                        }}
                      />
                      {selectedFile && (
                        <p className="mt-2 break-all text-xs font-medium text-foreground">
                          Selected: {selectedFile.name} (
                          {(selectedFile.size / 1024).toFixed(1)} KB)
                        </p>
                      )}
                    </div>
                  </TabsContent>
                </Tabs>
              </CardContent>
            </Card>

            <Card className="min-w-0">
              <CardHeader className="pb-3">
                <CardTitle className="text-base">
                  2. Parameterized Prompt & Model Settings
                </CardTitle>
                <CardDescription>
                  Dynamically tune prompt instructions, few-shot guidance, and target fields.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="space-y-2">
                  <Label>AI Model</Label>
                  <Select
                    value={selectedModel}
                    onValueChange={(val) => {
                      if (val) setSelectedModel(val);
                    }}
                  >
                    <SelectTrigger className="w-full min-w-0">
                      <SelectValue placeholder="Select a model" />
                    </SelectTrigger>
                    <SelectContent>
                      {models.map((m) => (
                        <SelectItem key={m.id} value={m.id}>
                          <span className="truncate">{m.label}</span>
                          <span className="ml-1 hidden font-mono text-xs text-muted-foreground sm:inline">
                            ({m.id})
                          </span>
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <Input
                    value={customModel}
                    onChange={(e) => setCustomModel(e.target.value)}
                    placeholder="Optional custom model ID (e.g. gemini-3.8-flash or google/gemma-4-31b-it:free)"
                    className="font-mono text-xs"
                  />
                  <p className="text-xs text-muted-foreground" role="status">
                    {!modelCatalogAvailable
                      ? "OpenRouter's live model catalog is unavailable; the recommended model options are still available."
                      : freeGptModelCount === 0
                        ? "OpenRouter currently has no free GPT chat models."
                        : <>
                            {freeGptModelCount} free GPT model
                            {freeGptModelCount === 1 ? "" : "s"} found in OpenRouter and
                            added to the picker.
                          </>}
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="flex items-center justify-between gap-2 rounded-lg border p-3">
                    <div className="min-w-0 space-y-0.5">
                      <Label htmlFor="few-shot-switch" className="text-xs font-medium">
                        Few-Shot Examples
                      </Label>
                      <p className="text-[11px] text-muted-foreground">
                        Include domain examples
                      </p>
                    </div>
                    <Switch
                      id="few-shot-switch"
                      checked={includeFewShot}
                      onCheckedChange={(checked) => setIncludeFewShot(Boolean(checked))}
                    />
                  </div>

                  <div className="flex items-center justify-between gap-2 rounded-lg border p-3">
                    <div className="min-w-0 space-y-0.5">
                      <Label htmlFor="strict-schema-switch" className="text-xs font-medium">
                        Strict JSON Schema
                      </Label>
                      <p className="text-[11px] text-muted-foreground">
                        Provider schema mode
                      </p>
                    </div>
                    <Switch
                      id="strict-schema-switch"
                      checked={strictSchema}
                      onCheckedChange={(checked) => setStrictSchema(Boolean(checked))}
                    />
                  </div>
                </div>

                {currentDocSpec && (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <Label className="text-xs font-medium">
                        Extraction Fields ({selectedFields.length}/
                        {currentDocSpec.fields.length})
                      </Label>
                      <div className="flex shrink-0 gap-3">
                        <button
                          type="button"
                          onClick={handleSelectAllFields}
                          className="text-xs text-primary hover:underline"
                        >
                          All
                        </button>
                        <button
                          type="button"
                          onClick={handleClearFields}
                          className="text-xs text-muted-foreground hover:underline"
                        >
                          Minimal
                        </button>
                      </div>
                    </div>
                    <div className="grid grid-cols-1 gap-2 rounded-lg border p-3 sm:grid-cols-2 lg:grid-cols-2 xl:grid-cols-3">
                      {currentDocSpec.fields.map((field) => {
                        const isChecked = selectedFields.includes(field);
                        const isLocked = field === "document_type";
                        return (
                          <label
                            key={field}
                            className="flex min-w-0 cursor-pointer items-center gap-2 text-xs"
                          >
                            <Checkbox
                              checked={isChecked}
                              disabled={isLocked}
                              onCheckedChange={(checked) =>
                                toggleField(field, Boolean(checked))
                              }
                            />
                            <span className="truncate font-mono text-[11px]">
                              {field}
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="space-y-1.5">
                  <Label htmlFor="custom-instructions">
                    Custom Analysis Instructions (Optional)
                  </Label>
                  <Textarea
                    id="custom-instructions"
                    value={customInstructions}
                    onChange={(e) => setCustomInstructions(e.target.value)}
                    placeholder="e.g., Flag overdue payment terms or convert all currency amounts clearly."
                    className="min-h-[72px] text-xs"
                  />
                </div>

                <div className="flex flex-col gap-2 pt-1 sm:flex-row">
                  <Button
                    type="button"
                    className="w-full sm:flex-1"
                    disabled={isAnalyzing || !!backendOffline}
                    onClick={() => void handleAnalyze()}
                  >
                    {isAnalyzing ? (
                      <>
                        <Loader2 className="mr-2 size-4 animate-spin" />
                        Analyzing & Validating...
                      </>
                    ) : (
                      <>
                        <Sparkles className="mr-2 size-4" />
                        Analyze Document
                      </>
                    )}
                  </Button>
                  <Button
                    type="button"
                    variant="outline"
                    className="w-full sm:w-auto"
                    disabled={isPreviewing || !!backendOffline}
                    onClick={() => void handlePreviewPrompt()}
                  >
                    {isPreviewing ? (
                      <Loader2 className="mr-1.5 size-4 animate-spin" />
                    ) : (
                      <Eye className="mr-1.5 size-4" />
                    )}
                    Preview Prompt
                  </Button>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* RIGHT COLUMN: Validated Output, JSON, Pipeline Trace & Prompt Inspector */}
          <div className="min-w-0 space-y-4 lg:col-span-7">
            {errorMsg && (
              <Alert variant="destructive">
                <AlertCircle className="size-4" />
                <AlertTitle>Analysis / Validation Error</AlertTitle>
                <AlertDescription className="space-y-2">
                  <p className="break-words">{errorMsg}</p>
                  {errorDetails.length > 0 && (
                    <ul className="list-disc space-y-1 pl-4 font-mono text-xs">
                      {errorDetails.map((detail, idx) => (
                        <li key={idx} className="break-words">{detail}</li>
                      ))}
                    </ul>
                  )}
                </AlertDescription>
              </Alert>
            )}

            <Card className="min-w-0 lg:min-h-[680px]">
              <CardHeader className="pb-3">
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div className="min-w-0">
                    <CardTitle className="text-base">
                      Structured Extraction Results
                    </CardTitle>
                    <CardDescription>
                      Strictly validated Pydantic output, JSON payload, and pipeline trace.
                    </CardDescription>
                  </div>

                  {analysisResult && (
                    <div className="flex flex-wrap items-center gap-2">
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        className="flex-1 sm:flex-none"
                        onClick={() => void handleCopyJson()}
                      >
                        <Copy className="mr-1.5 size-3.5" />
                        {copied ? "Copied!" : "Copy JSON"}
                      </Button>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        className="flex-1 sm:flex-none"
                        onClick={handleDownloadJson}
                      >
                        <Download className="mr-1.5 size-3.5" />
                        Export .json
                      </Button>
                    </div>
                  )}
                </div>

                {analysisResult && (
                  <div className="mt-3 flex flex-wrap items-center gap-1.5 sm:gap-2">
                    <Badge className="gap-1 bg-emerald-600 text-white hover:bg-emerald-600">
                      <ShieldCheck className="size-3.5" />
                      Pydantic Validated
                    </Badge>
                    <Badge variant="secondary" className="font-mono text-xs">
                      mode: {analysisResult.metadata.response_format_mode}
                    </Badge>
                    <Badge variant="outline" className="font-mono text-xs">
                      attempts: {analysisResult.metadata.attempts}
                    </Badge>
                    <Badge variant="outline" className="font-mono text-xs">
                      {analysisResult.metadata.latency_ms} ms
                    </Badge>
                    <Badge variant="outline" className="font-mono text-xs">
                      {analysisResult.metadata.usage.total_tokens} tokens
                    </Badge>
                  </div>
                )}
              </CardHeader>

              <Separator />

              <CardContent className="pt-4">
                <Tabs value={outputTab} onValueChange={setOutputTab}>
                  <TabsList className="grid w-full grid-cols-2 gap-1 group-data-horizontal/tabs:h-auto sm:grid-cols-4 sm:group-data-horizontal/tabs:h-9">
                    <TabsTrigger value="structured" className="py-1.5 text-xs sm:text-sm">
                      Structured
                    </TabsTrigger>
                    <TabsTrigger value="json" className="py-1.5 text-xs sm:text-sm">
                      <Code2 className="mr-1 size-3.5 shrink-0" />
                      JSON
                    </TabsTrigger>
                    <TabsTrigger value="trace" className="py-1.5 text-xs sm:text-sm">
                      <Layers className="mr-1 size-3.5 shrink-0" />
                      Trace
                    </TabsTrigger>
                    <TabsTrigger value="prompt" className="py-1.5 text-xs sm:text-sm">
                      <Eye className="mr-1 size-3.5 shrink-0" />
                      <span className="truncate">Prompt & Schema</span>
                    </TabsTrigger>
                  </TabsList>

                  <TabsContent value="structured" className="mt-4">
                    {!analysisResult ? (
                      <div className="flex min-h-[260px] flex-col items-center justify-center rounded-lg border border-dashed p-6 text-center sm:min-h-[420px] sm:p-8">
                        <Sparkles className="mb-3 size-8 text-muted-foreground" />
                        <p className="text-sm font-medium">
                          Ready to analyze an {documentType}
                        </p>
                        <p className="mt-1 max-w-md text-xs text-muted-foreground">
                          Load one of the sample documents or paste/upload your own text,
                          adjust prompt parameters if needed, and click{" "}
                          <strong>Analyze Document</strong>.
                        </p>
                      </div>
                    ) : analysisResult.document_type === "invoice" ? (
                      <InvoiceView data={analysisResult.data as InvoiceAnalysis} />
                    ) : (
                      <ResumeView data={analysisResult.data as ResumeAnalysis} />
                    )}
                  </TabsContent>

                  <TabsContent value="json" className="mt-4 space-y-3">
                    {!analysisResult ? (
                      <p className="py-16 text-center text-xs text-muted-foreground">
                        Run an analysis to inspect the validated JSON output.
                      </p>
                    ) : (
                      <>
                        {analysisResult.selected_data && (
                          <div className="flex flex-wrap items-center gap-2">
                            <Button
                              type="button"
                              size="sm"
                              variant={jsonViewMode === "selected" ? "default" : "outline"}
                              onClick={() => setJsonViewMode("selected")}
                            >
                              Selected Fields Subset
                            </Button>
                            <Button
                              type="button"
                              size="sm"
                              variant={jsonViewMode === "full" ? "default" : "outline"}
                              onClick={() => setJsonViewMode("full")}
                            >
                              Full Validated Schema
                            </Button>
                          </div>
                        )}
                        <ScrollArea className="h-[380px] w-full rounded-lg border bg-muted/40 p-3 sm:h-[520px] sm:p-4">
                          <pre className="overflow-x-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed sm:text-xs">
                            {JSON.stringify(activeJsonPayload, null, 2)}
                          </pre>
                        </ScrollArea>
                      </>
                    )}
                  </TabsContent>

                  <TabsContent value="trace" className="mt-4 space-y-4">
                    {!analysisResult ? (
                      <p className="py-16 text-center text-xs text-muted-foreground">
                        Run an analysis to inspect attempt logs, retry corrections, and token usage.
                      </p>
                    ) : (
                      <div className="space-y-4">
                        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                          <Card className="min-w-0">
                            <CardHeader className="pb-1">
                              <CardTitle className="text-xs text-muted-foreground">
                                Prompt Tokens
                              </CardTitle>
                            </CardHeader>
                            <CardContent className="font-mono text-lg font-semibold">
                              {analysisResult.metadata.usage.prompt_tokens}
                            </CardContent>
                          </Card>
                          <Card className="min-w-0">
                            <CardHeader className="pb-1">
                              <CardTitle className="text-xs text-muted-foreground">
                                Completion Tokens
                              </CardTitle>
                            </CardHeader>
                            <CardContent className="font-mono text-lg font-semibold">
                              {analysisResult.metadata.usage.completion_tokens}
                            </CardContent>
                          </Card>
                          <Card className="min-w-0">
                            <CardHeader className="pb-1">
                              <CardTitle className="text-xs text-muted-foreground">
                                Retries Used
                              </CardTitle>
                            </CardHeader>
                            <CardContent className="font-mono text-lg font-semibold">
                              {analysisResult.metadata.retries_used}
                            </CardContent>
                          </Card>
                        </div>

                        <div className="space-y-2">
                          {analysisResult.metadata.attempt_logs.map((log) => (
                            <div
                              key={log.attempt}
                              className="rounded-lg border p-3 text-xs"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="flex flex-wrap items-center gap-2">
                                  <CheckCircle2
                                    className={`size-4 shrink-0 ${
                                      log.status === "passed"
                                        ? "text-emerald-600"
                                        : "text-amber-600"
                                    }`}
                                  />
                                  <span className="font-semibold">
                                    Attempt #{log.attempt}
                                  </span>
                                  <Badge variant="outline" className="font-mono text-[11px]">
                                    {log.mode}
                                  </Badge>
                                </div>
                                <Badge
                                  variant={
                                    log.status === "passed" ? "default" : "destructive"
                                  }
                                >
                                  {log.status}
                                </Badge>
                              </div>
                              {log.errors.length > 0 && (
                                <ul className="mt-2 list-disc space-y-1 pl-5 font-mono text-[11px] text-destructive">
                                  {log.errors.map((err, i) => (
                                    <li key={i} className="break-words">{err}</li>
                                  ))}
                                </ul>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </TabsContent>

                  <TabsContent value="prompt" className="mt-4 space-y-4">
                    {!promptPreview ? (
                      <div className="flex min-h-[260px] flex-col items-center justify-center rounded-lg border border-dashed p-6 text-center sm:min-h-[360px]">
                        <Eye className="mb-2 size-7 text-muted-foreground" />
                        <p className="text-sm font-medium">Prompt & JSON Schema Inspector</p>
                        <p className="mt-1 max-w-md text-xs text-muted-foreground">
                          Click <strong>Preview Prompt</strong> to inspect the exact
                          parameterized system prompt, few-shot turns, and strict JSON Schema.
                        </p>
                        <Button
                          type="button"
                          variant="outline"
                          size="sm"
                          className="mt-4"
                          disabled={isPreviewing || !!backendOffline}
                          onClick={() => void handlePreviewPrompt()}
                        >
                          Generate Preview Now
                        </Button>
                      </div>
                    ) : (
                      <div className="space-y-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-xs font-medium text-muted-foreground">
                            Rendered Messages ({promptPreview.messages.length})
                          </span>
                          <Badge variant="outline" className="font-mono text-xs">
                            fields: {promptPreview.selected_fields.length}
                          </Badge>
                        </div>
                        <ScrollArea className="h-[300px] w-full rounded-lg border p-3 sm:h-[340px]">
                          <div className="space-y-3">
                            {promptPreview.messages.map((msg, idx) => (
                              <div key={idx} className="min-w-0 rounded-md border bg-muted/30 p-3">
                                <Badge variant="secondary" className="mb-2 uppercase">
                                  {msg.role}
                                </Badge>
                                <pre className="whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed">
                                  {msg.content}
                                </pre>
                              </div>
                            ))}
                          </div>
                        </ScrollArea>

                        <div className="space-y-1.5">
                          <span className="text-xs font-medium text-muted-foreground">
                            Strict JSON Schema
                          </span>
                          <ScrollArea className="h-[220px] w-full rounded-lg border bg-muted/40 p-3">
                            <pre className="whitespace-pre-wrap break-words font-mono text-[11px]">
                              {JSON.stringify(promptPreview.json_schema, null, 2)}
                            </pre>
                          </ScrollArea>
                        </div>
                      </div>
                    )}
                  </TabsContent>
                </Tabs>
              </CardContent>
            </Card>
          </div>
        </div>
      </main>
    </div>
  );
}
