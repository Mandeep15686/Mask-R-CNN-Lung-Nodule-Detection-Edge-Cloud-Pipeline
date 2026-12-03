"""
Edge Node Service
=================
Runs on the hospital edge device (e.g. NVIDIA Jetson / PACS workstation).

Responsibilities:
  1. Accept CT scan patches (from scanner / DICOM PACS)
  2. Decode a model-ready windowed RGB patch (not raw HU/DICOM reconstruction)
  3. Early-layer feature extraction (layer1 + layer2 of ResNet-50)
  4. Feature compression (none, INT8, or checkpoint-backed learned bottleneck)
  5. Transmit compressed features to cloud API
  6. Receive + cache nodule detection results
  7. Heartbeat + network monitoring
"""

import asyncio
import hmac
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import aiohttp
import numpy as np
import torch
from PIL import Image

from preprocessor import CTPreprocessor
from feature_extractor import EdgeFeatureExtractor
from compressor import FeatureCompressor
from network_monitor import NetworkMonitor
from dp import BasicCompositionAccountant, gaussian_feature_release

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [EDGE] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CLOUD_API_URL   = os.getenv("CLOUD_API_URL",  "http://localhost:8000")
NODE_ID         = os.getenv("NODE_ID",         "edge-node-01")
HOSTNAME        = os.getenv("HOSTNAME",         "edge-01.hospital.local")
NODE_IP         = os.getenv("NODE_IP",          "192.168.1.10")
EDGE_API_TOKEN  = os.getenv("EDGE_API_TOKEN",    "")
SPLIT_LAYER     = os.getenv("SPLIT_LAYER",      "layer2")       # layer1 | layer2 | layer3
COMPRESSION     = os.getenv("COMPRESSION",      "int8")         # none | int8 | learned
PATCH_SIZE      = int(os.getenv("PATCH_SIZE",   "64"))
BATCH_SIZE      = int(os.getenv("BATCH_SIZE",   "1"))
HEARTBEAT_SEC   = int(os.getenv("HEARTBEAT_SEC","30"))
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Patient-level feature privacy: epsilon=0 disables releases; a positive epsilon
# enables a joint clipped Gaussian mechanism and strict basic composition.
_DP_EPSILON_STR = os.getenv("DP_EPSILON", "0").strip()
DP_EPSILON      = float(_DP_EPSILON_STR) if _DP_EPSILON_STR else 0.0
DP_DELTA        = float(os.getenv("DP_DELTA", "1e-5"))
DP_SENSITIVITY  = float(os.getenv("DP_SENSITIVITY", "1.0"))
DP_EPSILON_BUDGET = float(os.getenv("DP_EPSILON_BUDGET", str(DP_EPSILON or 1.0)))
DP_DELTA_BUDGET = float(os.getenv("DP_DELTA_BUDGET", str(DP_DELTA)))
PROJECT_ROOT    = Path(__file__).resolve().parents[1]


def _resolve_edge_model_path(
    configured_path: str | Path,
    *,
    project_root: Path = PROJECT_ROOT,
    working_directory: Path | None = None,
) -> Path:
    """Resolve configured relative paths from the caller or repository root.

    Prefer the caller-relative interpretation when that file exists, which
    supports commands launched from ``edge/`` (for example
    ``..\\experiments\\best_model.pth``). Keep repository-root resolution as
    the fallback used by Compose and root-relative project configuration.
    """
    path = Path(configured_path).expanduser()
    if path.is_absolute():
        return path.resolve()
    cwd = Path.cwd() if working_directory is None else Path(working_directory)
    cwd_candidate = (cwd / path).resolve()
    project_candidate = (Path(project_root) / path).resolve()
    if cwd_candidate.is_file():
        return cwd_candidate
    if project_candidate.is_file():
        return project_candidate
    return project_candidate


DP_ACCOUNTANT_PATH = Path(
    os.getenv("DP_ACCOUNTANT_PATH", str(PROJECT_ROOT / "data" / "edge_dp_accountant.json"))
).expanduser()
if not DP_ACCOUNTANT_PATH.is_absolute():
    DP_ACCOUNTANT_PATH = (PROJECT_ROOT / DP_ACCOUNTANT_PATH).resolve()
EDGE_MODEL_PATH = Path(
    os.getenv("EDGE_MODEL_PATH")
    or os.getenv("MODEL_PATH")
    or (PROJECT_ROOT / "experiments" / "best_model.pth")
).expanduser()
EDGE_MODEL_PATH = _resolve_edge_model_path(EDGE_MODEL_PATH)


_dp_accountant: BasicCompositionAccountant | None = None
if DP_EPSILON > 0.0:
    if DP_EPSILON > 1.0:
        raise ValueError("DP_EPSILON must be in (0, 1] for this Gaussian calibration")
    if DP_EPSILON_BUDGET < DP_EPSILON or DP_DELTA_BUDGET < DP_DELTA:
        raise ValueError("DP budgets must allow at least one configured release")
    _dp_accountant = BasicCompositionAccountant(
        epsilon_budget=DP_EPSILON_BUDGET,
        delta_budget=DP_DELTA_BUDGET,
        ledger_path=DP_ACCOUNTANT_PATH,
    )


def _add_dp_noise(
    features: dict,
    epsilon: float,
    delta: float = 1e-5,
    sensitivity: float = 1.0,
) -> tuple[dict, dict]:
    """Release one patient's complete feature vector through the Gaussian mechanism."""
    if _dp_accountant is None:
        raise RuntimeError("DP accountant is disabled; set DP_EPSILON > 0")
    return gaussian_feature_release(
        features,
        epsilon=epsilon,
        delta=delta,
        clip_norm=sensitivity,
        accountant=_dp_accountant,
    )


def _serialize_feature_payload(features: dict, metadata: dict) -> bytes:
    """
    Encode named features as a JSON header followed by packed binary data.

    Version 2 wire format:
    - INT8/QINT8 tensors are serialised as raw int8 bytes with per-tensor
      scale and zero_point stored in the header.  This achieves the intended
      ~4× bandwidth reduction over float32.
    - Float tensors are serialised as little-endian float32 (unchanged).

    Prior to this fix the serialiser dequantised INT8 tensors immediately and
    wrote them as float32, negating all compression benefit.
    """
    keys = list(features)
    shapes = []
    dtypes = []
    scales = []
    zero_points = []
    arrays = []

    for key in keys:
        value = features[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Feature {key!r} must be a tensor")

        if value.is_quantized:
            # Serialise as int8 — actual 4× wire savings vs float32
            int_repr = value.int_repr()          # torch.int8 tensor
            q_scale  = float(value.q_scale())
            q_zp     = int(value.q_zero_point())
            array    = int_repr.detach().cpu().contiguous().numpy()
            shapes.append(list(array.shape))
            dtypes.append("int8")
            scales.append(q_scale)
            zero_points.append(q_zp)
            arrays.append(array.tobytes())
        else:
            array = value.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            if not np.isfinite(array).all():
                raise ValueError(f"Feature {key!r} contains non-finite values")
            shapes.append(list(array.shape))
            dtypes.append("float32")
            scales.append(1.0)
            zero_points.append(0)
            arrays.append(array.astype("<f4", copy=False).tobytes(order="C"))

    header = {
        **metadata,
        "version": 2,
        "keys": keys,
        "shapes": shapes,
        "dtypes": dtypes,
        "scales": scales,
        "zero_points": zero_points,
    }
    return (
        json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
        + b"\x00"
        + b"".join(arrays)
    )


def _wire_compression_ratio(features: dict, payload_bytes: bytes) -> float:
    """Return float32-baseline bytes divided by the complete serialized body."""
    raw_float32_bytes = sum(value.numel() for value in features.values()) * 4
    return raw_float32_bytes / max(len(payload_bytes), 1)


class EdgeNode:
    """Main edge node controller."""

    def __init__(self):
        self.preprocessor  = CTPreprocessor(patch_size=PATCH_SIZE)
        self.extractor     = EdgeFeatureExtractor(
            split_layer=SPLIT_LAYER,
            device=DEVICE,
            checkpoint_path=EDGE_MODEL_PATH,
        )
        self.compressor    = FeatureCompressor(
            method=COMPRESSION,
            device=DEVICE,
            expected_backbone_sha256=self.extractor.checkpoint_sha256,
        )
        self.net_monitor   = NetworkMonitor(cloud_url=CLOUD_API_URL)
        self.session: Optional[aiohttp.ClientSession] = None
        self._running      = False
        self._heartbeat_task: Optional[asyncio.Task] = None
        self.result_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------
    async def start(self):
        if self.session is not None and not self.session.closed:
            return
        logger.info(f"Starting Edge Node [{NODE_ID}] | split={SPLIT_LAYER} | compress={COMPRESSION}")
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30)
        )
        self._running = True
        await self._register()
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info("Edge node ready. Waiting for scan submissions...")

    async def stop(self):
        self._running = False
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None
        if self.session:
            await self.session.close()
            self.session = None
        logger.info("Edge node stopped.")

    # ------------------------------------------------------------------
    async def _register(self):
        if self.session is None or self.session.closed:
            return
        try:
            async with self.session.post(
                f"{CLOUD_API_URL}/api/edge/nodes/register",
                json={
                    "node_id": NODE_ID,
                    "hostname": HOSTNAME,
                    "ip_address": NODE_IP,
                    "split_layer": SPLIT_LAYER,
                    "compression_method": COMPRESSION,
                },
            ) as resp:
                if resp.status in (200, 201):
                    logger.info("Registered with cloud successfully")
                else:
                    logger.warning(f"Registration returned HTTP {resp.status}")
        except Exception as e:
            logger.warning(f"Could not register (cloud offline?): {e}")

    async def _heartbeat_loop(self):
        while self._running and self.session is not None and not self.session.closed:
            try:
                async with self.session.post(
                    f"{CLOUD_API_URL}/api/edge/nodes/{NODE_ID}/heartbeat"
                ):
                    pass
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Edge heartbeat failed", exc_info=True)
            await asyncio.sleep(HEARTBEAT_SEC)

    # ------------------------------------------------------------------
    async def process_scan(
        self,
        image_bytes: bytes,
        scan_uid: str,
        source_format: str = "png",
    ) -> dict:
        """
        Full edge-cloud pipeline for one CT patch.
        Returns detection results dict.
        """
        t_start = time.perf_counter()

        # Preprocess once for the local fallback and, if the link is healthy,
        # for edge feature extraction.
        t_preprocess_start = time.perf_counter()
        patch_tensor = self.preprocessor.preprocess_bytes(image_bytes, source_format)
        preprocessing_ms = (time.perf_counter() - t_preprocess_start) * 1000

        # Probe before spending time extracting/compressing features. A failed
        # or poor link should select local fallback instead of a doomed upload.
        bw_mbps, latency_ms = await self.net_monitor.measure()
        if not self.net_monitor.should_use_cloud():
            logger.info(
                "[%s] Network below cloud policy (%.2f Mbps, %.1f ms); using local fallback",
                scan_uid,
                bw_mbps,
                latency_ms,
            )
            # Record separate probe RTT and local compute duration for this fallback.
            t_local_start = time.perf_counter()
            result = await self.predict_local(image_bytes, scan_uid)
            edge_processing_ms = preprocessing_ms + (time.perf_counter() - t_local_start) * 1000
            total_pipeline_ms = (time.perf_counter() - t_start) * 1000
            await self._log_network_event({
                "node_id": NODE_ID,
                "latency_ms": latency_ms,
                "edge_processing_ms": edge_processing_ms,
                "total_pipeline_ms": total_pipeline_ms,
                "timing_schema_version": 2,
                "bandwidth_mbps": bw_mbps,
                "payload_size_kb": 0.0,
                "inference_time_ms": 0.0,
                "split_layer": SPLIT_LAYER,
                "compression_method": "local_fallback",
                "compression_ratio": 0.0,
            })
            result["adaptive_decision"] = "local_fallback"
            result["probe_bandwidth_mbps"] = bw_mbps
            result["probe_latency_ms"] = latency_ms
            result["edge_processing_ms"] = edge_processing_ms
            result["total_pipeline_ms"] = total_pipeline_ms
            return result

        # Extract and optionally apply live DP noise before compression.
        t_feature_start = time.perf_counter()
        with torch.no_grad():
            features = self.extractor.extract(patch_tensor.unsqueeze(0).to(DEVICE))

        dp_metadata = None
        if DP_EPSILON > 0.0:
            features, dp_metadata = _add_dp_noise(
                features, epsilon=DP_EPSILON, delta=DP_DELTA, sensitivity=DP_SENSITIVITY
            )
            logger.info(
                "[%s] Gaussian DP feature release: ε_spent=%.4f δ_spent=%g releases=%d",
                scan_uid,
                dp_metadata["epsilon_spent"],
                dp_metadata["delta_spent"],
                dp_metadata["releases"],
            )

        compressed_payload = self.compressor.compress(features)
        t_compress = time.perf_counter()
        edge_processing_ms = preprocessing_ms + (t_compress - t_feature_start) * 1000

        payload_bytes = _serialize_feature_payload(
            compressed_payload,
            {
                "scan_uid": scan_uid,
                "edge_processing_ms": edge_processing_ms,
                "probe_latency_ms": latency_ms,
                "bandwidth_mbps": bw_mbps,
                "compression_method": COMPRESSION,
                "codec_sha256": getattr(self.compressor, "codec_sha256", None),
                "dp": dp_metadata,
                "checkpoint_sha256": self.extractor.checkpoint_sha256,
                "image_mean": self.extractor.image_mean,
                "image_std": self.extractor.image_std,
            },
        )
        payload_kb = len(payload_bytes) / 1024

        # Use the complete serialized request body, including its JSON header.
        compression_ratio = _wire_compression_ratio(features, payload_bytes)

        try:
            result = await self._send_features(payload_bytes, scan_uid)
            result.setdefault("adaptive_decision", "cloud")
        except Exception as exc:
            logger.warning("[%s] Cloud feature inference failed; using local fallback: %s", scan_uid, exc)
            t_local_start = time.perf_counter()
            result = await self.predict_local(image_bytes, scan_uid)
            edge_processing_ms += (time.perf_counter() - t_local_start) * 1000
            result["fallback_reason"] = str(exc)
            result["adaptive_decision"] = "local_fallback_cloud_error"

        result["probe_bandwidth_mbps"] = bw_mbps
        result["probe_latency_ms"] = latency_ms

        total_ms = (time.perf_counter() - t_start) * 1000

        # The cloud logs successful feature inference. Send an edge-side log only
        # for fallback/error outcomes, avoiding a duplicate event per successful scan.
        if result.get("adaptive_decision") != "cloud":
            await self._log_network_event({
                "node_id": NODE_ID,
                "latency_ms": latency_ms,
                "edge_processing_ms": edge_processing_ms,
                "total_pipeline_ms": (time.perf_counter() - t_start) * 1000,
                "timing_schema_version": 2,
                "bandwidth_mbps": bw_mbps,
                "payload_size_kb": payload_kb,
                "inference_time_ms": result.get("cloud_inference_ms", 0),
                "split_layer": SPLIT_LAYER,
                "compression_method": "local_fallback_cloud_error",
                "compression_ratio": compression_ratio,
            })

        logger.info(
            f"[{scan_uid}] edge_compute={edge_processing_ms:.1f}ms | "
            f"probe_rtt={latency_ms:.1f}ms | "
            f"payload={payload_kb:.1f}KB (ratio={compression_ratio:.1f}x) | "
            f"cloud={result.get('cloud_inference_ms',0):.1f}ms | "
            f"total={total_ms:.1f}ms"
        )

        result["total_pipeline_ms"] = total_ms
        result["edge_processing_ms"] = edge_processing_ms
        result["compression_ratio"] = compression_ratio
        self.result_cache[scan_uid] = result
        return result

    async def _send_features(self, payload_bytes: bytes, scan_uid: str) -> dict:
        if self.session is None or self.session.closed:
            raise RuntimeError("Edge HTTP session is not started")
        try:
            async with self.session.post(
                f"{CLOUD_API_URL}/api/edge/infer-features",
                data=payload_bytes,
                params={"node_id": NODE_ID, "scan_uid": scan_uid, "split_layer": SPLIT_LAYER},
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Edge-Token": EDGE_API_TOKEN,
                },
            ) as resp:
                if resp.status == 200:
                    return await resp.json()
                else:
                    text = await resp.text()
                    logger.error(f"Cloud inference failed: HTTP {resp.status}: {text}")
                    raise RuntimeError(f"Cloud inference failed with HTTP {resp.status}: {text}")
        except aiohttp.ClientError as e:
            logger.error(f"Network error sending features: {e}")
            raise RuntimeError(f"Network error sending features: {e}") from e

    async def _log_network_event(self, data: dict):
        if self.session is None or self.session.closed:
            return
        try:
            async with self.session.post(
                f"{CLOUD_API_URL}/api/edge/network-log", json=data
            ):
                pass
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Fallback: full local inference when cloud is unreachable
    # ------------------------------------------------------------------
    async def predict_local(self, image_bytes: bytes, scan_uid: str) -> dict:
        """
        Run lightweight detection locally (edge-only mode).
        Uses a MobileNetV3-based detector — much smaller than full Mask R-CNN.
        """
        logger.info(f"[{scan_uid}] Running local edge-only inference (cloud unreachable)")
        patch_tensor = self.preprocessor.preprocess_bytes(image_bytes)
        # Simple thresholding-based candidate detection as fallback
        patch_np = patch_tensor[1].cpu().numpy()  # middle slice
        from scipy import ndimage
        binary = patch_np > 0.6
        labeled, n = ndimage.label(binary)
        nodules = []
        slices = ndimage.find_objects(labeled)
        for i in range(1, n + 1):
            region = slices[i - 1]
            if region is None:
                continue
            y_sl, x_sl = region
            nodules.append({
                "box": [x_sl.start, y_sl.start, x_sl.stop, y_sl.stop],
                "score": 0.5,
                "source": "edge_fallback",
                "diameter_estimate_mm": ((x_sl.stop - x_sl.start) + (y_sl.stop - y_sl.start)) / 2 * 0.7,
            })
        return {"scan_uid": scan_uid, "nodules": nodules[:5], "source": "edge_fallback"}


# ---------------------------------------------------------------------------
# Simple HTTP server for receiving scan submissions
# ---------------------------------------------------------------------------
async def _http_server(edge_node: EdgeNode, host: str = "0.0.0.0", port: int = 9090):
    """Minimal aiohttp HTTP server to accept scan submissions from PACS."""
    from aiohttp import web

    app = _create_http_app(edge_node)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    logger.info(f"Edge HTTP server listening on {host}:{port}")
    return runner


def _create_http_app(edge_node: EdgeNode):
    """Build edge HTTP routes; scan ingestion requires the shared node token."""
    from aiohttp import web

    async def handle_scan(request: web.Request) -> web.Response:
        expected = os.getenv("EDGE_API_TOKEN", "").strip()
        app_env = os.getenv("APP_ENV", "production").strip().lower()
        supplied = request.headers.get("X-Edge-Token", "")
        if not expected:
            if app_env not in {"dev", "development", "test", "testing"}:
                raise web.HTTPServiceUnavailable(
                    text="Scan ingestion is disabled until EDGE_API_TOKEN is configured"
                )
        elif not hmac.compare_digest(supplied, expected):
            raise web.HTTPUnauthorized(text="Invalid edge node credentials")

        scan_uid = request.query.get("scan_uid", f"scan_{int(time.time())}")
        image_bytes = await request.read()
        try:
            result = await edge_node.process_scan(image_bytes, scan_uid)
        except Exception as e:
            # Fallback to local
            logger.warning(f"Cloud unavailable, using local: {e}")
            result = await edge_node.predict_local(image_bytes, scan_uid)
        return web.json_response(result)

    async def handle_health(request: web.Request) -> web.Response:
        return web.json_response({
            "status": "ok",
            "node_id": NODE_ID,
            "split_layer": SPLIT_LAYER,
            "compression": COMPRESSION,
        })

    app = web.Application()
    app.router.add_post("/scan", handle_scan)
    app.router.add_get("/health", handle_health)
    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
async def main():
    edge = EdgeNode()
    await edge.start()
    runner = await _http_server(edge)
    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Shutting down...")
        await edge.stop()
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
