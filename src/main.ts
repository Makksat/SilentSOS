import {
  FilesetResolver,
  GestureRecognizer,
  type GestureRecognizerResult,
} from "@mediapipe/tasks-vision";
import "./style.css";
import {
  GestureRecognitionPipeline,
  type ProcessedRecognition,
} from "./recognitionPipeline";
import {
  LocalIntelligenceError,
  analyzeLocalFrame,
  analyzeLocalFrames,
  captureAnalysisFrame,
  fetchIntelligenceStatus,
  type IntelligenceMetrics,
  type IntelligenceState,
  type TemporalObservations,
  type VisualObservations,
} from "./localIntelligence";
import {
  FrameEvidenceBuffer,
  selectEvidencePreviewFrames,
  type EvidenceMetadata,
} from "./frameEvidence";
import { findUpgradeableStandardIncident } from "./incidentPriority";

const INFERENCE_INTERVAL_MS = 100;
const INCIDENT_STORAGE_KEY = "silentsos.incidents.v1";
const LOCATION_LABEL = "Demo Zone · Station 01";

type IncidentStatus = "new" | "acknowledged" | "resolved";
type AssistanceLevel = "standard" | "critical";

interface IncidentIntelligence {
  state: IntelligenceState;
  model?: string;
  observations?: VisualObservations;
  metrics?: IntelligenceMetrics;
  error?: string;
}

interface IncidentTemporalIntelligence {
  state: IntelligenceState;
  model?: string;
  observations?: TemporalObservations;
  metrics?: IntelligenceMetrics;
  error?: string;
}

interface Incident {
  id: string;
  timestamp: string;
  gesture: "Open Palm";
  location: string;
  status: IncidentStatus;
  dispatch: "simulated";
  level?: AssistanceLevel;
  criticalConfirmedAt?: string;
  intelligence?: IncidentIntelligence;
  evidence?: EvidenceMetadata;
  temporalIntelligence?: IncidentTemporalIntelligence;
}

const requireElement = <T extends HTMLElement>(id: string): T => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing required element: ${id}`);
  return element as T;
};

const video = requireElement<HTMLVideoElement>("camera");
const cameraPanel = requireElement<HTMLElement>("camera-panel");
const videoPlaceholder = requireElement("video-placeholder");
const startButton = requireElement<HTMLButtonElement>("start-button");
const stopButton = requireElement<HTMLButtonElement>("stop-button");
const fullscreenButton = requireElement<HTMLButtonElement>("fullscreen-button");
const cameraBadge = requireElement("camera-badge");
const systemPill = requireElement("system-pill");
const systemLabel = requireElement("system-label");
const recognitionBadge = requireElement("recognition-badge");
const gestureSymbol = requireElement("gesture-symbol");
const gestureName = requireElement("gesture-name");
const confidenceLabel = requireElement("confidence");
const elapsedLabel = requireElement("elapsed-label");
const progressTrack = requireElement("progress-track");
const progressFill = requireElement("progress-fill");
const validationHelp = requireElement("validation-help");
const fpsMetric = requireElement("fps-metric");
const latencyMetric = requireElement("latency-metric");
const errorMessage = requireElement("error-message");
const incidentList = requireElement("incident-list");
const diagnosticRaw = requireElement("diagnostic-raw");
const diagnosticSmoothed = requireElement("diagnostic-smoothed");
const diagnosticState = requireElement("diagnostic-state");
const diagnosticEvidence = requireElement("diagnostic-evidence");
const diagnosticReset = requireElement("diagnostic-reset");
const diagnosticHand = requireElement("diagnostic-hand");
const diagnosticPerformance = requireElement("diagnostic-performance");
const diagnosticVlm = requireElement("diagnostic-vlm");
const diagnosticVlmCalls = requireElement("diagnostic-vlm-calls");
const diagnosticAnalyzedFrames = requireElement("diagnostic-analyzed-frames");
const diagnosticBuffer = requireElement("diagnostic-buffer");
const evidenceConsent = requireElement<HTMLInputElement>("evidence-consent");
const diagnosticGeometry = requireElement("diagnostic-geometry");
const diagnosticAgreement = requireElement("diagnostic-agreement");
const criticalStage = requireElement("critical-stage");
const activeIndicator = requireElement("active-indicator");
const sidebarActiveStatus = requireElement("sidebar-active-status");
const diagnosticFingers = requireElement("diagnostic-fingers");
const diagnosticThumb = requireElement("diagnostic-thumb");
const diagnosticSequencePrevious = requireElement("diagnostic-sequence-previous");
const diagnosticSequenceStability = requireElement("diagnostic-sequence-stability");
const diagnosticSequenceTimeout = requireElement("diagnostic-sequence-timeout");
const diagnosticSequenceReset = requireElement("diagnostic-sequence-reset");

const recognitionPipeline = new GestureRecognitionPipeline();
const frameEvidenceBuffer = new FrameEvidenceBuffer();
let recognizer: GestureRecognizer | null = null;
let recognizerPromise: Promise<GestureRecognizer> | null = null;
let stream: MediaStream | null = null;
let animationFrameId: number | null = null;
let monitoringGeneration = 0;
let isMonitoring = false;
let inferenceInProgress = false;
let lastInferenceStartedAt = -Infinity;
let lastInferenceCompletedAt: number | null = null;
let smoothedFps: number | null = null;
let vlmQueue: Promise<void> = Promise.resolve();
let vlmCallCount = 0;
let analyzedFrameCount = 0;
let frameCaptureIntervalId: number | null = null;
let incidents = loadIncidents();

renderIncidents();
void refreshIntelligenceStatus();

startButton.addEventListener("click", () => void startMonitoring());
stopButton.addEventListener("click", () => stopMonitoring("Monitoring stopped"));
fullscreenButton.addEventListener("click", () => void toggleCameraFullscreen());
incidentList.addEventListener("click", handleIncidentAction);
evidenceConsent.addEventListener("change", handleEvidenceConsentChange);
document.addEventListener("fullscreenchange", updateFullscreenUi);

if (typeof cameraPanel.requestFullscreen !== "function") {
  fullscreenButton.disabled = true;
  fullscreenButton.title = "Fullscreen is unavailable in this browser";
  fullscreenButton.setAttribute("aria-label", fullscreenButton.title);
}

async function loadRecognizer(): Promise<GestureRecognizer> {
  if (recognizer) return recognizer;
  if (!recognizerPromise) {
    recognizerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks("/wasm");
      return GestureRecognizer.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "/models/gesture_recognizer.task",
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    })().then((loaded) => {
      recognizer = loaded;
      return loaded;
    }).catch((error: unknown) => {
      recognizerPromise = null;
      throw error;
    });
  }
  return recognizerPromise;
}

async function startMonitoring(): Promise<void> {
  if (isMonitoring) return;
  clearError();
  setLoadingState();
  const generation = ++monitoringGeneration;

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("This browser does not support webcam access.");
    }

    const cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30, max: 30 },
      },
    });

    if (generation !== monitoringGeneration) {
      cameraStream.getTracks().forEach((track) => track.stop());
      return;
    }

    stream = cameraStream;
    stream.getVideoTracks().forEach((track) => {
      track.addEventListener("ended", handleCameraEnded, { once: true });
    });
    video.srcObject = stream;
    await video.play();

    isMonitoring = true;
    recognitionPipeline.reset();
    resetMetrics();
    updateCameraReadyUi();
    if (evidenceConsent.checked) startFrameCapture();

    const loadedRecognizer = await loadRecognizer();
    if (generation !== monitoringGeneration) return;
    recognizer = loadedRecognizer;
    updateRunningUi();
    animationFrameId = requestAnimationFrame(inferenceLoop);
  } catch (error) {
    if (generation !== monitoringGeneration) return;
    const message = describeStartupError(error);
    showError(message);
    stopMonitoring("Unable to start");
  }
}

function inferenceLoop(timestampMs: number): void {
  if (!isMonitoring) return;
  animationFrameId = requestAnimationFrame(inferenceLoop);

  if (
    inferenceInProgress ||
    timestampMs - lastInferenceStartedAt < INFERENCE_INTERVAL_MS ||
    video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
    !recognizer
  ) {
    return;
  }

  inferenceInProgress = true;
  lastInferenceStartedAt = timestampMs;
  const inferenceStartedAt = performance.now();
  try {
    const result = recognizer.recognizeForVideo(video, timestampMs);
    const completedAt = performance.now();
    updatePerformanceMetrics(completedAt, completedAt - inferenceStartedAt);
    processRecognition(result, timestampMs);
  } catch (error) {
    showError(`Inference stopped: ${error instanceof Error ? error.message : "unknown error"}`);
    stopMonitoring("Inference error");
  } finally {
    inferenceInProgress = false;
  }
}

function processRecognition(result: GestureRecognizerResult, timestampMs: number): void {
  const processed = recognitionPipeline.processResult(result, timestampMs);
  updateRecognitionUi(processed);
  if (processed.criticalConfirmedNow) {
    handleCriticalConfirmation();
  } else if (processed.confirmedNow) {
    const incident = createIncident("standard");
    if (evidenceConsent.checked) startIncidentEvidence(incident.id);
    queueIncidentAnalysis(incident.id);
  }
}

function updateRecognitionUi(processed: ProcessedRecognition): void {
  const categoryName = processed.rawGestureName;
  const confidence = processed.rawConfidence;
  const geometrySupportedPalm =
    processed.geometry.pose === "open-palm" && processed.classifierAgreement === "geometry-support";
  const readableGesture = geometrySupportedPalm
    ? "Open palm · geometry supported"
    : categoryName ? categoryName.replaceAll("_", " ") : "No detection";
  const openPalm = categoryName === "Open_Palm" || geometrySupportedPalm;
  gestureName.textContent = readableGesture;
  gestureSymbol.textContent = openPalm ? "✋" : "—";
  confidenceLabel.textContent = categoryName
    ? `Raw ${Math.round(confidence * 100)}% · smoothed ${Math.round(processed.smoothedConfidence * 100)}%`
    : "Confidence —";
  elapsedLabel.textContent = `${(processed.elapsedMs / 1_000).toFixed(1)} / 5.0 s`;
  progressFill.style.width = `${processed.progress * 100}%`;
  progressTrack.setAttribute("aria-valuenow", (processed.elapsedMs / 1_000).toFixed(1));

  diagnosticRaw.textContent = `${readableGesture} · ${(confidence * 100).toFixed(1)}%`;
  diagnosticSmoothed.textContent = `${(processed.smoothedConfidence * 100).toFixed(1)}%`;
  diagnosticState.textContent = processed.phase;
  diagnosticEvidence.textContent = `${processed.elapsedMs.toFixed(0)} ms`;
  diagnosticReset.textContent = processed.lastResetReason;
  diagnosticHand.textContent = [
    processed.handContinuity,
    processed.rawHandedness,
    processed.handId,
  ].filter(Boolean).join(" · ");
  diagnosticGeometry.textContent = processed.geometry.available
    ? `${processed.geometry.pose} · ${Math.round(processed.geometry.confidence * 100)}%`
    : "Unavailable";
  diagnosticAgreement.textContent = processed.classifierAgreement;
  diagnosticFingers.textContent = Object.entries(processed.geometry.fingers)
    .map(([finger, state]) => `${finger}: ${state}`)
    .join(" · ");
  diagnosticThumb.textContent = processed.geometry.thumbToPalmCenter === null
    ? "Unavailable"
    : `${processed.geometry.thumbToPalmCenter.toFixed(2)} palm units · quality ${Math.round(processed.geometry.geometryQuality * 100)}%`;
  diagnosticSequencePrevious.textContent = formatCriticalStage(processed.criticalPreviousStage);
  diagnosticSequenceStability.textContent = `${processed.criticalStageStabilityMs.toFixed(0)} ms`;
  diagnosticSequenceTimeout.textContent = `${(processed.criticalSequenceRemainingMs / 1_000).toFixed(1)} s`;
  diagnosticSequenceReset.textContent = processed.criticalResetReason;
  criticalStage.textContent = formatCriticalStage(processed.criticalStage);
  criticalStage.className = processed.criticalStage === "completed" ? "critical" : "";

  recognitionBadge.className = "badge";
  if (processed.phase === "validating") {
    recognitionBadge.textContent = "Validating";
    validationHelp.textContent = "Keep the same open palm visible and steady.";
  } else if (processed.phase === "awaiting-release") {
    recognitionBadge.textContent = "Confirmed";
    recognitionBadge.classList.add("confirmed");
    validationHelp.textContent = "Incident created. Lower your hand to rearm.";
  } else {
    recognitionBadge.textContent = "Scanning";
    recognitionBadge.classList.add("neutral");
    validationHelp.textContent = openPalm && processed.smoothedConfidence < 0.7
      ? "Open palm detected; hold steady to reach the 70% entry threshold."
      : "Show an open palm to begin validation.";
  }
}

function createIncident(level: AssistanceLevel): Incident {
  const incident: Incident = {
    id: crypto.randomUUID(),
    timestamp: new Date().toISOString(),
    gesture: "Open Palm",
    location: LOCATION_LABEL,
    status: "new",
    dispatch: "simulated",
    level,
    criticalConfirmedAt: level === "critical" ? new Date().toISOString() : undefined,
    intelligence: { state: "pending" },
  };
  incidents = [incident, ...incidents].slice(0, 20);
  saveIncidents();
  renderIncidents();
  return incident;
}

function handleCriticalConfirmation(): void {
  const now = Date.now();
  const existingId = findUpgradeableStandardIncident(incidents, now);

  if (existingId) {
    incidents = incidents.map((incident) => incident.id === existingId
      ? { ...incident, level: "critical", criticalConfirmedAt: new Date(now).toISOString() }
      : incident);
    saveIncidents();
    renderIncidents();
    return;
  }

  const incident = createIncident("critical");
  if (evidenceConsent.checked) startIncidentEvidence(incident.id);
  queueIncidentAnalysis(incident.id);
}

function queueIncidentAnalysis(incidentId: string): void {
  let imageBase64: string;
  try {
    imageBase64 = captureAnalysisFrame(video);
  } catch (error) {
    updateIncidentIntelligence(incidentId, {
      state: "failed",
      error: error instanceof Error ? error.message : "Confirmation frame capture failed",
    });
    return;
  }

  vlmQueue = vlmQueue
    .catch(() => undefined)
    .then(() => analyzeIncidentFrame(incidentId, imageBase64));
}

async function analyzeIncidentFrame(incidentId: string, imageBase64: string): Promise<void> {
  updateIncidentIntelligence(incidentId, { state: "analyzing" });
  vlmCallCount += 1;
  diagnosticVlmCalls.textContent = String(vlmCallCount);

  try {
    const result = await analyzeLocalFrame(imageBase64);
    analyzedFrameCount += result.metrics.analyzedFrames;
    diagnosticAnalyzedFrames.textContent = String(analyzedFrameCount);
    diagnosticVlm.textContent = `${result.model} · available`;
    updateIncidentIntelligence(incidentId, {
      state: "completed",
      model: result.model,
      observations: result.observations,
      metrics: result.metrics,
    });
  } catch (error) {
    const unavailable = error instanceof LocalIntelligenceError && error.unavailable;
    updateIncidentIntelligence(incidentId, {
      state: unavailable ? "unavailable" : "failed",
      error: error instanceof Error ? error.message : "Local analysis failed",
    });
    if (unavailable) diagnosticVlm.textContent = "Unavailable";
  }
}

function updateIncidentIntelligence(incidentId: string, intelligence: IncidentIntelligence): void {
  incidents = incidents.map((incident) =>
    incident.id === incidentId ? { ...incident, intelligence } : incident);
  saveIncidents();
  renderIncidents();
}

async function refreshIntelligenceStatus(): Promise<void> {
  diagnosticVlm.textContent = "Checking…";
  try {
    const status = await fetchIntelligenceStatus();
    diagnosticVlm.textContent = status.available && status.model
      ? `${status.model} · available`
      : "Unavailable";
  } catch {
    diagnosticVlm.textContent = "Unavailable";
  }
}

function handleIncidentAction(event: Event): void {
  const button = (event.target as HTMLElement).closest<HTMLButtonElement>("button[data-incident-id]");
  if (!button) return;
  const id = button.dataset.incidentId;
  const action = button.dataset.action;
  if (id && action === "delete-evidence") {
    frameEvidenceBuffer.deleteIncident(id);
    incidents = incidents.map((incident) => incident.id === id
      ? {
          ...incident,
          evidence: deletedEvidence("Deleted by operator"),
          temporalIntelligence: pendingTemporalFailure("Evidence deleted before temporal analysis"),
        }
      : incident);
    updateBufferDiagnostic();
    saveIncidents();
    renderIncidents();
    return;
  }
  incidents = incidents.map((incident) => {
    if (incident.id !== id) return incident;
    if (action === "acknowledge" && incident.status === "new") {
      return { ...incident, status: "acknowledged" };
    }
    if (action === "resolve" && incident.status !== "resolved") {
      return { ...incident, status: "resolved" };
    }
    return incident;
  });
  saveIncidents();
  renderIncidents();
}

function renderIncidents(): void {
  updateActiveIncidentIndicator();
  if (incidents.length === 0) {
    incidentList.innerHTML = `
      <div class="empty-state">
        <div aria-hidden="true">✓</div>
        <strong>No active incidents</strong>
        <span>Confirmed assistance gestures will appear here.</span>
      </div>`;
    return;
  }

  incidentList.innerHTML = incidents.map((incident, index) => {
    const date = new Date(incident.timestamp);
    const safeStatus = escapeHtml(incident.status);
    const level = incident.level ?? "standard";
    return `
      <details class="incident-card ${safeStatus} ${level}" ${index === 0 ? "open" : ""}>
        <summary class="incident-topline">
          <span class="incident-status">${level === "critical" ? "Critical" : "Standard"} · ${formatStatus(incident.status)}</span>
          <time datetime="${escapeHtml(incident.timestamp)}">${escapeHtml(date.toLocaleString())}</time>
        </summary>
        <div class="incident-details">
          <div><span>Gesture</span><strong>${escapeHtml(incident.gesture)}</strong></div>
          <div><span>Assistance</span><strong>${level === "critical" ? "Critical priority" : "Standard"}</strong></div>
          <div><span>Location</span><strong>${escapeHtml(incident.location)}</strong></div>
          <div><span>Dispatch</span><strong>Simulated only</strong></div>
        </div>
        ${level === "critical" ? "<p class=\"critical-disclaimer\">Application-defined priority notification; not proof of danger and no emergency service is contacted.</p>" : ""}
        ${renderIncidentIntelligence(incident.intelligence)}
        ${renderTemporalIntelligence(incident.temporalIntelligence)}
        ${renderIncidentEvidence(incident)}
        <div class="incident-actions">
          <button type="button" data-action="acknowledge" data-incident-id="${escapeHtml(incident.id)}" ${incident.status !== "new" ? "disabled" : ""}>Acknowledge</button>
          <button type="button" data-action="resolve" data-incident-id="${escapeHtml(incident.id)}" ${incident.status === "resolved" ? "disabled" : ""}>Resolve</button>
        </div>
      </details>`;
  }).join("");
}

function updateActiveIncidentIndicator(): void {
  const active = incidents.filter((incident) => incident.status !== "resolved");
  const criticalCount = active.filter((incident) => (incident.level ?? "standard") === "critical").length;
  activeIndicator.hidden = active.length === 0;
  activeIndicator.textContent = criticalCount > 0
    ? `${criticalCount} critical · ${active.length} active`
    : `${active.length} active incident${active.length === 1 ? "" : "s"}`;
  activeIndicator.className = `active-indicator${criticalCount > 0 ? " critical" : ""}`;
  sidebarActiveStatus.textContent = criticalCount > 0
    ? `${criticalCount} critical · ${active.length} active`
    : active.length > 0
      ? `${active.length} standard`
      : "None";
  sidebarActiveStatus.className = criticalCount > 0 ? "critical" : "";
}

async function toggleCameraFullscreen(): Promise<void> {
  try {
    if (document.fullscreenElement === cameraPanel) {
      await document.exitFullscreen();
    } else {
      await cameraPanel.requestFullscreen();
    }
  } catch (error) {
    showError(`Fullscreen unavailable: ${error instanceof Error ? error.message : "unknown error"}`);
  }
}

function updateFullscreenUi(): void {
  const isFullscreen = document.fullscreenElement === cameraPanel;
  const label = isFullscreen ? "Exit fullscreen camera mode" : "Enter fullscreen camera mode";
  fullscreenButton.title = label;
  fullscreenButton.setAttribute("aria-label", label);
  const text = fullscreenButton.querySelector<HTMLElement>(".button-label");
  if (text) text.textContent = isFullscreen ? "Exit fullscreen" : "Fullscreen";
}

function renderIncidentEvidence(incident: Incident): string {
  const evidence = incident.evidence;
  if (!evidence) return "";
  if (evidence.state === "deleted") {
    return `
      <section class="evidence-block deleted">
        <div class="evidence-heading"><strong>Timestamped still-frame evidence</strong><span>Deleted</span></div>
        <p>${escapeHtml(evidence.note ?? "Temporary frames are no longer available.")}</p>
      </section>`;
  }

  const frames = selectEvidencePreviewFrames(frameEvidenceBuffer.getFrames(incident.id));
  const gallery = frames.length > 0
    ? `<div class="evidence-gallery">${frames.map((frame, index) => `
        <figure>
          <img src="data:image/jpeg;base64,${frame.imageBase64}" alt="Timestamped incident frame ${index + 1}" />
          <figcaption>${escapeHtml(new Date(frame.capturedAt).toLocaleTimeString())}</figcaption>
          <a download="silentsos-${escapeHtml(incident.id)}-${index + 1}.jpg" href="data:image/jpeg;base64,${frame.imageBase64}">Download frame</a>
        </figure>`).join("")}</div>`
    : "";
  const durationSeconds = (evidence.durationMs / 1_000).toFixed(1);
  const memoryKilobytes = Math.round(evidence.byteSize / 1_024);
  return `
    <section class="evidence-block ${escapeHtml(evidence.state)}">
      <div class="evidence-heading"><strong>Timestamped still-frame evidence</strong><span>${escapeHtml(evidence.state)}</span></div>
      <p>Fallback evidence only — this is not recorded video. ${evidence.frameCount} frames · ${durationSeconds} s available · approximately ${memoryKilobytes} KB.</p>
      ${evidence.note ? `<p>${escapeHtml(evidence.note)}</p>` : ""}
      ${gallery}
      <button type="button" data-action="delete-evidence" data-incident-id="${escapeHtml(incident.id)}">Delete temporary frames</button>
    </section>`;
}

function handleEvidenceConsentChange(): void {
  if (evidenceConsent.checked && isMonitoring) {
    startFrameCapture();
  } else if (!evidenceConsent.checked) {
    clearAllFrameEvidence("Consent disabled; temporary frames cleared");
  }
}

function startFrameCapture(): void {
  if (frameCaptureIntervalId !== null) return;
  captureEvidenceFrame();
  frameCaptureIntervalId = window.setInterval(captureEvidenceFrame, 1_000);
}

function captureEvidenceFrame(): void {
  if (!isMonitoring || !evidenceConsent.checked) return;
  try {
    const imageBase64 = captureAnalysisFrame(video);
    const update = frameEvidenceBuffer.addFrame({
      capturedAt: Date.now(),
      imageBase64,
      byteSize: estimateBase64Bytes(imageBase64),
    });
    if (update.completedIncidentIds.length > 0 || update.expiredIncidentIds.length > 0) {
      incidents = incidents.map((incident) => {
        if (update.completedIncidentIds.includes(incident.id)) {
          return { ...incident, evidence: frameEvidenceBuffer.getMetadata(incident.id) };
        }
        if (update.expiredIncidentIds.includes(incident.id)) {
          return {
            ...incident,
            evidence: deletedEvidence("Automatically cleared after retention limit"),
            temporalIntelligence: pendingTemporalFailure("Evidence expired before temporal analysis"),
          };
        }
        return incident;
      });
      saveIncidents();
      renderIncidents();
      update.completedIncidentIds.forEach(queueTemporalIncidentAnalysis);
    }
    updateBufferDiagnostic();
  } catch {
    // Frame evidence is optional and must not affect monitoring or incidents.
  }
}

function startIncidentEvidence(incidentId: string): void {
  const evictedIds = frameEvidenceBuffer.startIncident(incidentId, Date.now());
  incidents = incidents.map((incident) => {
    if (incident.id === incidentId) {
      return {
        ...incident,
        evidence: frameEvidenceBuffer.getMetadata(incidentId),
        temporalIntelligence: { state: "pending" },
      };
    }
    if (evictedIds.includes(incident.id)) {
      return {
        ...incident,
        evidence: deletedEvidence("Automatically cleared to enforce memory limit"),
        temporalIntelligence: pendingTemporalFailure("Evidence evicted before temporal analysis"),
      };
    }
    return incident;
  });
  saveIncidents();
  renderIncidents();
  updateBufferDiagnostic();
}

function queueTemporalIncidentAnalysis(incidentId: string): void {
  const frames = selectEvidencePreviewFrames(frameEvidenceBuffer.getFrames(incidentId), 5);
  if (frames.length < 3) {
    updateIncidentTemporalIntelligence(incidentId, {
      state: "failed",
      error: "Fewer than three timestamped frames were available",
    });
    return;
  }
  const inputs = frames.map((frame) => ({
    timestamp: new Date(frame.capturedAt).toISOString(),
    imageBase64: frame.imageBase64,
  }));
  vlmQueue = vlmQueue
    .catch(() => undefined)
    .then(() => analyzeTemporalIncidentFrames(incidentId, inputs));
}

async function analyzeTemporalIncidentFrames(
  incidentId: string,
  frames: Array<{ timestamp: string; imageBase64: string }>,
): Promise<void> {
  updateIncidentTemporalIntelligence(incidentId, { state: "analyzing" });
  vlmCallCount += 1;
  diagnosticVlmCalls.textContent = String(vlmCallCount);
  try {
    const result = await analyzeLocalFrames(frames);
    analyzedFrameCount += result.metrics.analyzedFrames;
    diagnosticAnalyzedFrames.textContent = String(analyzedFrameCount);
    updateIncidentTemporalIntelligence(incidentId, {
      state: "completed",
      model: result.model,
      observations: result.observations,
      metrics: result.metrics,
    });
  } catch (error) {
    const unavailable = error instanceof LocalIntelligenceError && error.unavailable;
    updateIncidentTemporalIntelligence(incidentId, {
      state: unavailable ? "unavailable" : "failed",
      error: error instanceof Error ? error.message : "Local temporal analysis failed",
    });
  }
}

function updateIncidentTemporalIntelligence(
  incidentId: string,
  temporalIntelligence: IncidentTemporalIntelligence,
): void {
  incidents = incidents.map((incident) => incident.id === incidentId
    ? { ...incident, temporalIntelligence }
    : incident);
  saveIncidents();
  renderIncidents();
}

function clearAllFrameEvidence(note: string): void {
  if (frameCaptureIntervalId !== null) window.clearInterval(frameCaptureIntervalId);
  frameCaptureIntervalId = null;
  const clearedIds = frameEvidenceBuffer.clearAll();
  if (clearedIds.length > 0) {
    incidents = incidents.map((incident) => clearedIds.includes(incident.id)
      ? {
          ...incident,
          evidence: deletedEvidence(note),
          temporalIntelligence: pendingTemporalFailure("Evidence cleared before temporal analysis"),
        }
      : incident);
    saveIncidents();
    renderIncidents();
  }
  updateBufferDiagnostic();
}

function updateBufferDiagnostic(): void {
  const stats = frameEvidenceBuffer.getBufferStats();
  diagnosticBuffer.textContent = evidenceConsent.checked
    ? `${(stats.durationMs / 1_000).toFixed(1)} s · ${Math.round(stats.byteSize / 1_024)} KB · ${stats.frameCount} rolling frames`
    : "Disabled";
}

function deletedEvidence(note: string): EvidenceMetadata {
  return { state: "deleted", frameCount: 0, durationMs: 0, byteSize: 0, complete: false, note };
}

function pendingTemporalFailure(error: string): IncidentTemporalIntelligence | undefined {
  return { state: "failed", error };
}

function estimateBase64Bytes(value: string): number {
  const padding = value.endsWith("==") ? 2 : value.endsWith("=") ? 1 : 0;
  return Math.max(0, Math.floor(value.length * 3 / 4) - padding);
}

function renderIncidentIntelligence(intelligence: IncidentIntelligence | undefined): string {
  const state = intelligence?.state ?? "unavailable";
  const stateLabel = state[0]?.toUpperCase() + state.slice(1);
  if (state !== "completed" || !intelligence?.observations || !intelligence.metrics) {
    const message = intelligence?.error ?? (
      state === "pending" ? "Queued for local analysis." :
      state === "analyzing" ? "Analyzing one confirmation frame locally…" :
      state === "unavailable" ? "Local vision model is unavailable." :
      "Local analysis did not complete."
    );
    return `
      <section class="intelligence-block ${escapeHtml(state)}">
        <div class="intelligence-heading"><strong>Local AI observations</strong><span>${escapeHtml(stateLabel)}</span></div>
        <p>${escapeHtml(message)}</p>
        <small>Supplementary context only · never used to trigger or suppress dispatch</small>
      </section>`;
  }

  const { observations, metrics } = intelligence;
  const actions = observations.visibleActions.length > 0
    ? `<ul>${observations.visibleActions.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
    : "<p>No distinct action was reliably observed.</p>";
  const limitations = observations.limitations.length > 0
    ? `<p class="intelligence-limit">Limitations: ${escapeHtml(observations.limitations.join(" · "))}</p>`
    : "";
  const tokenText = metrics.promptTokens === null || metrics.outputTokens === null
    ? "tokens unavailable"
    : `${metrics.promptTokens} in · ${metrics.outputTokens} out`;
  return `
    <section class="intelligence-block completed">
      <div class="intelligence-heading"><strong>Local AI observations</strong><span>Completed</span></div>
      <p>${escapeHtml(observations.summary)}</p>
      ${actions}
      ${limitations}
      <small>${escapeHtml(intelligence.model ?? "local model")} · ${(metrics.wallTimeMs / 1_000).toFixed(1)} s · ${escapeHtml(tokenText)} · 1 frame</small>
      <small>Supplementary context only · never used to trigger or suppress dispatch</small>
    </section>`;
}

function renderTemporalIntelligence(
  intelligence: IncidentTemporalIntelligence | undefined,
): string {
  if (!intelligence) return "";
  const label = intelligence.state[0]?.toUpperCase() + intelligence.state.slice(1);
  if (intelligence.state !== "completed" || !intelligence.observations || !intelligence.metrics) {
    const message = intelligence.error ?? (
      intelligence.state === "pending"
        ? "Waiting for post-event timestamped frames."
        : intelligence.state === "analyzing"
          ? "Comparing selected chronological frames locally…"
          : "Temporal analysis is unavailable."
    );
    return `
      <section class="intelligence-block ${escapeHtml(intelligence.state)}">
        <div class="intelligence-heading"><strong>Temporal local AI observations</strong><span>${escapeHtml(label)}</span></div>
        <p>${escapeHtml(message)}</p>
      </section>`;
  }
  const { observations, metrics } = intelligence;
  return `
    <section class="intelligence-block completed">
      <div class="intelligence-heading"><strong>Temporal local AI observations</strong><span>Completed</span></div>
      <p>${escapeHtml(observations.summary)}</p>
      <ul>
        <li><strong>Before:</strong> ${escapeHtml(observations.before)}</li>
        <li><strong>During:</strong> ${escapeHtml(observations.during)}</li>
        <li><strong>After:</strong> ${escapeHtml(observations.after)}</li>
      </ul>
      <p><strong>Observations:</strong> ${escapeHtml(observations.observations.join(" · "))}</p>
      <p><strong>Potential concerns:</strong> ${escapeHtml(observations.potential_concerns.join(" · "))}</p>
      <p><strong>Alternative explanations:</strong> ${escapeHtml(observations.alternative_explanations.join(" · "))}</p>
      <p><strong>Suggested check-in:</strong> ${escapeHtml(observations.suggested_operator_action)}</p>
      <p><strong>Uncertainty:</strong> ${escapeHtml(observations.uncertainty)}</p>
      <p class="intelligence-limit">Evidence limitations: ${escapeHtml(observations.evidence_limitations.join(" · "))}</p>
      <small>${escapeHtml(intelligence.model ?? "local model")} · ${(metrics.wallTimeMs / 1_000).toFixed(1)} s · ${metrics.promptTokens ?? "?"} in · ${metrics.outputTokens ?? "?"} out · ${metrics.analyzedFrames} sampled frames</small>
      <small>Sparse sampled frames only; unseen intervals were not analyzed.</small>
    </section>`;
}

function stopMonitoring(label: string): void {
  ++monitoringGeneration;
  isMonitoring = false;
  if (animationFrameId !== null) cancelAnimationFrame(animationFrameId);
  animationFrameId = null;
  clearAllFrameEvidence("Monitoring stopped; temporary frames cleared");
  stopMediaTracks();
  video.srcObject = null;
  recognitionPipeline.reset();
  updateStoppedUi(label);
  resetRecognitionUi();
}

function stopMediaTracks(): void {
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
}

function handleCameraEnded(): void {
  if (!isMonitoring) return;
  showError("Camera disconnected. Reconnect it and start monitoring again.");
  stopMonitoring("Camera disconnected");
}

function setLoadingState(): void {
  startButton.disabled = true;
  stopButton.disabled = false;
  cameraBadge.textContent = "Starting…";
  systemLabel.textContent = "Requesting camera";
  systemPill.className = "system-pill loading";
}

function updateCameraReadyUi(): void {
  startButton.disabled = true;
  stopButton.disabled = false;
  cameraBadge.textContent = "Live";
  cameraBadge.className = "badge live";
  videoPlaceholder.hidden = true;
  systemLabel.textContent = "Loading local recognition";
  systemPill.className = "system-pill loading";
  recognitionBadge.textContent = "Loading";
  recognitionBadge.className = "badge neutral";
}

function updateRunningUi(): void {
  startButton.disabled = true;
  stopButton.disabled = false;
  cameraBadge.textContent = "Live";
  cameraBadge.className = "badge live";
  videoPlaceholder.hidden = true;
  systemLabel.textContent = "Monitoring locally";
  systemPill.className = "system-pill active";
  recognitionBadge.textContent = "Scanning";
  recognitionBadge.className = "badge neutral";
}

function updateStoppedUi(label: string): void {
  startButton.disabled = false;
  stopButton.disabled = true;
  cameraBadge.textContent = "Offline";
  cameraBadge.className = "badge";
  videoPlaceholder.hidden = false;
  systemLabel.textContent = label;
  systemPill.className = "system-pill";
}

function resetRecognitionUi(): void {
  gestureSymbol.textContent = "—";
  gestureName.textContent = "No detection";
  confidenceLabel.textContent = "Confidence —";
  elapsedLabel.textContent = "0.0 / 5.0 s";
  progressFill.style.width = "0%";
  progressTrack.setAttribute("aria-valuenow", "0");
  validationHelp.textContent = "Show an open palm to begin validation.";
  recognitionBadge.textContent = "Waiting";
  recognitionBadge.className = "badge neutral";
  diagnosticRaw.textContent = "—";
  diagnosticSmoothed.textContent = "—";
  diagnosticState.textContent = "idle";
  diagnosticEvidence.textContent = "0 ms";
  diagnosticReset.textContent = "manual-reset";
  diagnosticHand.textContent = "—";
  diagnosticPerformance.textContent = "—";
  diagnosticGeometry.textContent = "Unavailable";
  diagnosticAgreement.textContent = "Unavailable";
  criticalStage.textContent = "Idle";
  criticalStage.className = "";
  diagnosticFingers.textContent = "—";
  diagnosticThumb.textContent = "—";
  diagnosticSequencePrevious.textContent = "Idle";
  diagnosticSequenceStability.textContent = "0 ms";
  diagnosticSequenceTimeout.textContent = "10.0 s";
  diagnosticSequenceReset.textContent = "manual-reset";
}

function updatePerformanceMetrics(completedAt: number, latencyMs: number): void {
  if (lastInferenceCompletedAt !== null) {
    const instantaneousFps = 1_000 / (completedAt - lastInferenceCompletedAt);
    smoothedFps = smoothedFps === null ? instantaneousFps : smoothedFps * 0.8 + instantaneousFps * 0.2;
  }
  lastInferenceCompletedAt = completedAt;
  fpsMetric.textContent = smoothedFps === null ? "Measuring" : smoothedFps.toFixed(1);
  latencyMetric.textContent = `${latencyMs.toFixed(1)} ms`;
  diagnosticPerformance.textContent = `${smoothedFps?.toFixed(1) ?? "measuring"} FPS · ${latencyMs.toFixed(1)} ms`;
}

function resetMetrics(): void {
  inferenceInProgress = false;
  lastInferenceStartedAt = -Infinity;
  lastInferenceCompletedAt = null;
  smoothedFps = null;
  fpsMetric.textContent = "Measuring";
  latencyMetric.textContent = "Measuring";
  diagnosticPerformance.textContent = "Measuring";
}

function loadIncidents(): Incident[] {
  try {
    const raw = localStorage.getItem(INCIDENT_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isIncident).slice(0, 20).map((incident) =>
      incident.evidence && incident.evidence.state !== "deleted"
        ? { ...incident, evidence: deletedEvidence("Temporary frames were cleared when the page reloaded") }
        : incident);
  } catch {
    return [];
  }
}

function isIncident(value: unknown): value is Incident {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<Incident>;
  return typeof candidate.id === "string" &&
    typeof candidate.timestamp === "string" &&
    candidate.gesture === "Open Palm" &&
    typeof candidate.location === "string" &&
    ["new", "acknowledged", "resolved"].includes(candidate.status ?? "") &&
    candidate.dispatch === "simulated";
}

function saveIncidents(): void {
  try {
    localStorage.setItem(INCIDENT_STORAGE_KEY, JSON.stringify(incidents));
  } catch {
    showError("Incident history could not be saved in this browser.");
  }
}

function showError(message: string): void {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function clearError(): void {
  errorMessage.textContent = "";
  errorMessage.hidden = true;
}

function describeStartupError(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError") return "Camera permission was denied. Allow access in browser settings and try again.";
    if (error.name === "NotFoundError") return "No camera was found. Connect a webcam and try again.";
    if (error.name === "NotReadableError") return "The camera is unavailable or already in use by another application.";
  }
  const detail = error instanceof Error ? error.message : "unknown error";
  if (/model|fetch|wasm/i.test(detail)) return `Local model failed to load. Check the bundled model and WASM assets. (${detail})`;
  return `Monitoring could not start. ${detail}`;
}

function formatStatus(status: IncidentStatus): string {
  if (status === "new") return "New assistance request";
  if (status === "acknowledged") return "Acknowledged";
  return "Resolved";
}

function formatCriticalStage(stage: ProcessedRecognition["criticalStage"]): string {
  if (stage === "open-palm") return "Open palm registered";
  if (stage === "thumb-folded") return "Thumb folded · awaiting finger close";
  if (stage === "completed") return "Critical sequence confirmed";
  return "Idle";
}

function escapeHtml(value: string): string {
  const element = document.createElement("span");
  element.textContent = value;
  return element.innerHTML;
}

window.addEventListener("beforeunload", stopMediaTracks);
