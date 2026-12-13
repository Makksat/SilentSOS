// Encodes one downscaled JPEG of the current camera frame for the optional,
// consent-based, memory-only still-frame evidence buffer.
export function captureEvidenceFrame(video: HTMLVideoElement): string {
  if (video.videoWidth === 0 || video.videoHeight === 0) {
    throw new Error("Camera frame is not ready");
  }
  const width = Math.min(384, video.videoWidth);
  const height = Math.round(width * video.videoHeight / video.videoWidth);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("Frame capture is unavailable");
  context.drawImage(video, 0, 0, width, height);
  const encoded = canvas.toDataURL("image/jpeg", 0.72);
  const commaIndex = encoded.indexOf(",");
  if (commaIndex < 0) throw new Error("Frame encoding failed");
  return encoded.slice(commaIndex + 1);
}
