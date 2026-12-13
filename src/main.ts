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
import { captureEvidenceFrame as captureEvidenceImage } from "./frameCapture";
import {
  FrameEvidenceBuffer,
  selectEvidencePreviewFrames,
  type EvidenceMetadata,
} from "./frameEvidence";
import { findUpgradeableStandardIncident } from "./incidentPriority";
import {
  INCIDENT_STORAGE_KEY,
  loadIncidentHistory,
  type AssistanceLevel,
  type Incident,
  type IncidentStatus,
} from "./incidentHistory";
import { CalibrationTraceRecorder } from "./calibrationTrace";
import { drawHandSkeleton, skeletonIsStale, skeletonState } from "./handSkeleton";
import { ServiceClient, serviceUrlFromSearch, type ServiceMessage } from "./serviceClient";

const INFERENCE_INTERVAL_MS = 100;
const LOCATION_LABEL = "Demo Zone · Station 01";

const requireElement = <T extends HTMLElement>(id: string): T => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing required element: ${id}`);
  return element as T;
};

const video = requireElement<HTMLVideoElement>("camera");
const handSkeleton = requireElement<HTMLCanvasElement>("hand-skeleton");
const skeletonToggle = requireElement<HTMLInputElement>("skeleton-toggle");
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
const diagnosticBuffer = requireElement("diagnostic-buffer");
const evidenceConsent = requireElement<HTMLInputElement>("evidence-consent");
const diagnosticGeometry = requireElement("diagnostic-geometry");
const diagnosticAgreement = requireElement("diagnostic-agreement");
const criticalStage = requireElement("critical-stage");
const activeIndicator = requireElement("active-indicator");
const sidebarActiveStatus = requireElement("sidebar-active-status");
const manualCriticalButton = requireElement<HTMLButtonElement>("manual-critical-button");
const diagnosticFingers = requireElement("diagnostic-fingers");
const diagnosticThumb = requireElement("diagnostic-thumb");
const diagnosticSequencePrevious = requireElement("diagnostic-sequence-previous");
const diagnosticSequenceStability = requireElement("diagnostic-sequence-stability");
const diagnosticSequenceTimeout = requireElement("diagnostic-sequence-timeout");
const diagnosticSequenceReset = requireElement("diagnostic-sequence-reset");
const calibrationConsent = requireElement<HTMLInputElement>("calibration-consent");
const calibrationStatus = requireElement("calibration-status");
const calibrationDownload = requireElement<HTMLButtonElement>("calibration-download");
const calibrationClear = requireElement<HTMLButtonElement>("calibration-clear");
const servicePreview = requireElement<HTMLImageElement>("service-preview");

const recognitionPipeline = new GestureRecognitionPipeline();
const frameEvidenceBuffer = new FrameEvidenceBuffer();
const calibrationTrace = new CalibrationTraceRecorder();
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
let frameCaptureIntervalId: number | null = null;
// Optional local Python core service (?source=service). When set, the service
// owns camera, recognition and the incident log; this page is the operator screen.
const serviceUrl = serviceUrlFromSearch(location.search, location.hostname);
let serviceClient: ServiceClient | null = null;
let servicePreviewUrl: string | null = null;
let serviceFrameSize = { videoWidth: 0, videoHeight: 0 };
// When the overlay last showed a hand; a watchdog clears it if no fresh result follows.
let skeletonDrawnAt: number | null = null;
const incidentHistory = loadIncidentHistory(localStorage);
let incidents = serviceUrl ? [] : incidentHistory.incidents;
const canPersistIncidentHistory = incidentHistory.canPersist;

startButton.addEventListener("click", () => {
  if (serviceUrl) requestServiceStart();
  else void startMonitoring();
});
stopButton.addEventListener("click", () => {
  if (serviceUrl) serviceClient?.send({ type: "stop" });
  else stopMonitoring("Monitoring stopped");
});
fullscreenButton.addEventListener("click", () => void toggleCameraFullscreen());
incidentList.addEventListener("click", handleIncidentAction);
evidenceConsent.addEventListener("change", handleEvidenceConsentChange);
manualCriticalButton.addEventListener("click", () => handleCriticalConfirmation("manual"));
calibrationConsent.addEventListener("change", handleCalibrationConsentChange);
calibrationDownload.addEventListener("click", downloadCalibrationTrace);
calibrationClear.addEventListener("click", clearCalibrationTrace);
document.addEventListener("fullscreenchange", updateFullscreenUi);
window.addEventListener("beforeunload", stopMediaTracks);

// Overlay watchdog: inference can pause (background tab, throttled window, slow
// frame, lost service) while the video keeps playing. Never leave an old hand drawn.
function clearStaleSkeleton(): void {
  if (!skeletonIsStale(skeletonDrawnAt, performance.now())) return;
  drawHandSkeleton(handSkeleton, serviceUrl ? serviceFrameSize : video, null, "detected");
  skeletonDrawnAt = null;
}
window.setInterval(clearStaleSkeleton, 100);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    drawHandSkeleton(handSkeleton, serviceUrl ? serviceFrameSize : video, null, "detected");
    skeletonDrawnAt = null;
  }
});
skeletonToggle.addEventListener("change", () => {
  if (!skeletonToggle.checked) {
    drawHandSkeleton(handSkeleton, serviceUrl ? serviceFrameSize : video, null, "detected");
    skeletonDrawnAt = null;
  }
});

renderIncidents();
if (serviceUrl) {
  initServiceMode(serviceUrl);
} else {
  if (incidentHistory.warning) showError(incidentHistory.warning);
  if (incidentHistory.requiresMigration && canPersistIncidentHistory) saveIncidents();
}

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
  const aspectRatio = video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 1;
  const processed = recognitionPipeline.processResult(result, timestampMs, aspectRatio);
  if (calibrationConsent.checked) {
    calibrationTrace.record(result, processed, timestampMs);
    updateCalibrationUi();
  }
  updateRecognitionUi(processed);
  const skeletonLandmarks = skeletonToggle.checked ? result.landmarks[0] ?? null : null;
  drawHandSkeleton(
    handSkeleton,
    video,
    skeletonLandmarks,
    skeletonState({ phase: processed.phase, criticalStage: processed.criticalStage }),
  );
  skeletonDrawnAt = skeletonLandmarks ? performance.now() : null;
  if (processed.criticalConfirmedNow) {
    handleCriticalConfirmation();
  } else if (processed.confirmedNow) {
    const incident = createIncident("standard");
    if (evidenceConsent.checked) startIncidentEvidence(incident.id);
  }
}

function updateRecognitionUi(processed: ProcessedRecognition): void {
  const categoryName = processed.rawGestureName;
  const confidence = processed.rawConfidence;
  const geometrySupportedPalm =
    (processed.geometry.pose === "open-palm" || processed.geometry.pose === "thumb-folded") &&
    processed.classifierAgreement === "geometry-support";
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
    ? `${processed.geometry.pose} · quality ${Math.round(processed.geometry.geometryQuality * 100)}% · ${processed.geometry.source}`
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

function createIncident(
  level: AssistanceLevel,
  trigger: "gesture" | "manual" = "gesture",
): Incident {
  const incident: Incident = {
    id: crypto.randomUUID(),
    timestamp: new Date().toISOString(),
    gesture: trigger === "manual" ? "Manual operator trigger" : "Open Palm",
    trigger,
    location: LOCATION_LABEL,
    status: "new",
    dispatch: "simulated",
    level,
    criticalConfirmedAt: level === "critical" ? new Date().toISOString() : undefined,
  };
  incidents = [incident, ...incidents].slice(0, 20);
  saveIncidents();
  renderIncidents();
  return incident;
}

function handleCriticalConfirmation(trigger: "gesture" | "manual" = "gesture"): void {
  if (serviceUrl) {
    // The service decides upgrade vs new critical incident with the same rule.
    if (trigger === "manual" && !serviceClient?.send({ type: "manual-critical" })) {
      showError("The local service is not connected; the manual request was not recorded.");
    }
    return;
  }
  const now = Date.now();
  const existingId = findUpgradeableStandardIncident(incidents, now);

  if (existingId) {
    incidents = incidents.map((incident) => incident.id === existingId
      ? {
          ...incident,
          level: "critical",
          trigger: trigger === "manual" ? "manual" : incident.trigger,
          criticalConfirmedAt: new Date(now).toISOString(),
        }
      : incident);
    const upgraded = incidents.find((incident) => incident.id === existingId);
    if (trigger === "manual" && evidenceConsent.checked && !upgraded?.evidence) {
      startIncidentEvidence(existingId);
    }
    saveIncidents();
    renderIncidents();
    return;
  }

  const incident = createIncident("critical", trigger);
  if (evidenceConsent.checked) startIncidentEvidence(incident.id);
}

function handleIncidentAction(event: Event): void {
  const button = (event.target as HTMLElement).closest<HTMLButtonElement>("button[data-incident-id]");
  if (!button) return;
  const id = button.dataset.incidentId;
  const action = button.dataset.action;
  if (serviceUrl) {
    if (id && (action === "acknowledge" || action === "resolve")) {
      serviceClient?.send({ type: "incident-action", id, action });
    }
    return;
  }
  if (id && action === "delete-evidence") {
    frameEvidenceBuffer.deleteIncident(id);
    incidents = incidents.map((incident) => incident.id === id
      ? {
          ...incident,
          evidence: deletedEvidence("Deleted by operator"),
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

  incidentList.innerHTML = incidents.map(renderIncidentCardSafely).join("");
}

function renderIncidentCardSafely(incident: Incident, index: number): string {
  try {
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
            <div><span>Trigger</span><strong>${incident.trigger === "manual" ? "Manual fallback" : "Gesture recognition"}</strong></div>
            <div><span>Assistance</span><strong>${level === "critical" ? "Critical priority" : "Standard"}</strong></div>
            <div><span>Location</span><strong>${escapeHtml(incident.location)}</strong></div>
            <div><span>Dispatch</span><strong>Simulated only</strong></div>
          </div>
          ${level === "critical" ? "<p class=\"critical-disclaimer\">Application-defined priority notification; not proof of danger and no emergency service is contacted.</p>" : ""}
          ${renderIncidentEvidence(incident)}
          <div class="incident-actions">
            <button type="button" data-action="acknowledge" data-incident-id="${escapeHtml(incident.id)}" ${incident.status !== "new" ? "disabled" : ""}>Acknowledge</button>
            <button type="button" data-action="resolve" data-incident-id="${escapeHtml(incident.id)}" ${incident.status === "resolved" ? "disabled" : ""}>Resolve</button>
          </div>
        </details>`;
  } catch {
    return `
      <details class="incident-card" ${index === 0 ? "open" : ""}>
        <summary class="incident-topline"><span class="incident-status">Historical incident unavailable</span></summary>
        <p>Stored incident information could not be displayed safely. Monitoring remains available.</p>
      </details>`;
  }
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

function handleCalibrationConsentChange(): void {
  if (!calibrationConsent.checked) calibrationTrace.clear();
  updateCalibrationUi();
}

function clearCalibrationTrace(): void {
  calibrationTrace.clear();
  updateCalibrationUi();
}

function downloadCalibrationTrace(): void {
  if (calibrationTrace.count() === 0) return;
  const url = URL.createObjectURL(new Blob([calibrationTrace.toJson()], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `silentsos-landmarks-${new Date().toISOString().replaceAll(":", "-")}.json`;
  anchor.click();
  URL.revokeObjectURL(url);
}

function updateCalibrationUi(): void {
  const count = calibrationTrace.count();
  calibrationStatus.textContent = calibrationConsent.checked
    ? `${count} frames · numerical only`
    : "Off · no images";
  calibrationDownload.disabled = count === 0;
  calibrationClear.disabled = count === 0;
}

function startFrameCapture(): void {
  if (frameCaptureIntervalId !== null) return;
  captureEvidenceFrame();
  frameCaptureIntervalId = window.setInterval(captureEvidenceFrame, 1_000);
}

function captureEvidenceFrame(): void {
  if (!isMonitoring || !evidenceConsent.checked) return;
  try {
    const imageBase64 = captureEvidenceImage(video);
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
          };
        }
        return incident;
      });
      saveIncidents();
      renderIncidents();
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
      };
    }
    if (evictedIds.includes(incident.id)) {
      return {
        ...incident,
        evidence: deletedEvidence("Automatically cleared to enforce memory limit"),
      };
    }
    return incident;
  });
  saveIncidents();
  renderIncidents();
  updateBufferDiagnostic();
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

function estimateBase64Bytes(value: string): number {
  const padding = value.endsWith("==") ? 2 : value.endsWith("=") ? 1 : 0;
  return Math.max(0, Math.floor(value.length * 3 / 4) - padding);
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
  drawHandSkeleton(handSkeleton, video, null, "detected");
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

function saveIncidents(): void {
  if (!canPersistIncidentHistory) {
    showError("Incident history changes are session-only because unreadable stored data is being preserved.");
    return;
  }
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

// --- Local service mode -------------------------------------------------------

function initServiceMode(url: string): void {
  video.hidden = true;
  servicePreview.hidden = false;
  for (const control of [evidenceConsent, calibrationConsent]) {
    control.checked = false;
    control.disabled = true;
    control.title = "Not available while the local service owns the camera";
  }
  systemLabel.textContent = "Connecting to local service";
  startButton.disabled = true;
  serviceClient = new ServiceClient(url, {
    onMessage: handleServiceMessage,
    onPreview: showServicePreview,
    onConnectionChange: (connected) => {
      if (connected) {
        clearError();
        startButton.disabled = false;
        systemLabel.textContent = "Local service connected";
      } else {
        showError("Local service unavailable. Start it with: cd service && .venv/bin/python -m silentsos_service");
        updateStoppedUi("Local service disconnected");
        startButton.disabled = true;
        resetRecognitionUi();
        clearServicePreview();
      }
    },
  });
  serviceClient.connect();
  window.addEventListener("beforeunload", () => serviceClient?.close());
}

function requestServiceStart(): void {
  clearError();
  if (!serviceClient?.send({ type: "start" })) {
    showError("The local service is not connected.");
    return;
  }
  setLoadingState();
  systemLabel.textContent = "Starting local service camera";
}

function handleServiceMessage(message: ServiceMessage): void {
  switch (message.type) {
    case "status":
      if (message.running) {
        updateRunningUi();
        systemLabel.textContent = "Monitoring via local service";
      } else {
        updateStoppedUi(message.reason ?? "Monitoring stopped");
        startButton.disabled = false;
        resetRecognitionUi();
        clearServicePreview();
        drawHandSkeleton(handSkeleton, serviceFrameSize, null, "detected");
        if (message.error) showError(message.error);
      }
      return;
    case "state": {
      const processed = message.processed;
      serviceFrameSize = { videoWidth: message.frame.width, videoHeight: message.frame.height };
      updateRecognitionUi(processed);
      const skeletonLandmarks = skeletonToggle.checked ? message.landmarks : null;
      drawHandSkeleton(
        handSkeleton,
        serviceFrameSize,
        skeletonLandmarks,
        skeletonState({ phase: processed.phase, criticalStage: processed.criticalStage }),
      );
      skeletonDrawnAt = skeletonLandmarks ? performance.now() : null;
      const { fps, latencyMs } = message.metrics;
      fpsMetric.textContent = fps === null ? "Measuring" : fps.toFixed(1);
      latencyMetric.textContent = latencyMs === null ? "Measuring" : `${latencyMs.toFixed(1)} ms`;
      diagnosticPerformance.textContent = `${fps?.toFixed(1) ?? "measuring"} FPS · ${latencyMs?.toFixed(1) ?? "—"} ms (service)`;
      return;
    }
    case "incidents":
      // The service's SQLite log is the source of truth; nothing is written to localStorage.
      incidents = message.incidents.slice(0, 20);
      renderIncidents();
      return;
    case "error":
      showError(message.message);
      return;
    case "hello":
      return;
  }
}

function showServicePreview(jpeg: Blob): void {
  const next = URL.createObjectURL(jpeg);
  servicePreview.src = next;
  if (servicePreviewUrl) URL.revokeObjectURL(servicePreviewUrl);
  servicePreviewUrl = next;
}

function clearServicePreview(): void {
  servicePreview.removeAttribute("src");
  if (servicePreviewUrl) URL.revokeObjectURL(servicePreviewUrl);
  servicePreviewUrl = null;
}
