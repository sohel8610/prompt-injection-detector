"""Layer 3: ML Inference Engine (OpenVINO primary, PyTorch & ONNX Runtime fallbacks).

Supports:
1. OpenVINO Native IR (`openvino.Core`) — fastest CPU inference (3x–5x faster than
   raw PyTorch), thread-safe per-request `create_infer_request()`, zero PyTorch
   dependency at runtime!
2. PyTorch (`transformers.AutoModelForSequenceClassification`) — seamless fallback
   directly from Hugging Face (`protectai/deberta-v3-base-prompt-injection-v2`) with
   `torch.inference_mode()`.
3. ONNX Runtime (`onnxruntime.InferenceSession`) — optional lightweight CPU fallback.
4. Mock backend — deterministic offline backend for CI/unit testing.
"""

from __future__ import annotations

import json
import re
import threading
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from app.config import Settings
from app.tokenizer import TokenizedBatch


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _resolve_injection_class_index(id2label: dict[str | int, str] | None) -> int:
    """Find which logit index corresponds to the INJECTION / malicious class.

    For `protectai/deberta-v3-base-prompt-injection-v2`, id2label is:
    {"0": "SAFE", "1": "INJECTION"} -> returns 1.
    """
    if not id2label:
        return 1
    for key, label in id2label.items():
        upper = str(label).upper()
        if any(tok in upper for tok in ("INJECTION", "MALICIOUS", "JAILBREAK", "UNSAFE")):
            return int(key)
    return 1


class BaseInferenceBackend(ABC):
    """Abstract base class for all ML inference backends."""

    backend_name: str = "base"

    @abstractmethod
    def predict_injection_probs(self, batch: TokenizedBatch) -> list[float]:
        """Return P(INJECTION) in [0.0, 1.0] for each row in the tokenized batch."""

    def warmup(self) -> None:
        """Run one dummy forward pass so JIT/graph compilation finishes at startup."""
        dummy = TokenizedBatch(
            input_ids=np.array([[1, 10, 20, 2]], dtype=np.int64),
            attention_mask=np.array([[1, 1, 1, 1]], dtype=np.int64),
            chunk_count=1,
            segment_texts=("warmup hello",),
        )
        self.predict_injection_probs(dummy)


class OpenVINOInferenceBackend(BaseInferenceBackend):
    """High-speed CPU/GPU inference using native OpenVINO Runtime (IR .xml/.bin)."""

    backend_name = "openvino"

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "CPU",
        performance_hint: str = "LATENCY",
        num_threads: int = 0,
    ) -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeError(
                "openvino is not installed. Install with: pip install openvino"
            ) from exc

        model_dir_path = Path(model_dir)
        xml_path = model_dir_path / "openvino_model.xml"
        if not xml_path.exists():
            raise FileNotFoundError(
                f"OpenVINO IR model not found at {xml_path}. "
                "Run `python scripts/export_openvino.py` first."
            )

        # Read label mapping from saved Hugging Face config.json if present
        config_path = model_dir_path / "config.json"
        id2label = None
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as fh:
                cfg = json.load(fh)
                id2label = cfg.get("id2label")
        self._injection_idx = _resolve_injection_class_index(id2label)

        core = ov.Core()
        ov_config: dict[str, str | int] = {"PERFORMANCE_HINT": performance_hint}
        if device.upper() == "CPU" and num_threads > 0:
            ov_config["INFERENCE_NUM_THREADS"] = num_threads

        model = core.read_model(str(xml_path))
        self._compiled_model = core.compile_model(model, device_name=device, config=ov_config)
        self._input_names = {inp.get_any_name() for inp in self._compiled_model.inputs}
        self._output_layer = self._compiled_model.output(0)
        self._thread_local = threading.local()

    def predict_injection_probs(self, batch: TokenizedBatch) -> list[float]:
        feed: dict[str, np.ndarray] = {
            "input_ids": batch.input_ids,
            "attention_mask": batch.attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = (
                batch.token_type_ids
                if batch.token_type_ids is not None
                else np.zeros_like(batch.input_ids, dtype=np.int64)
            )

        # Reuse one InferRequest per thread: avoids buffer reallocation while staying thread-safe
        infer_request = getattr(self._thread_local, "infer_request", None)
        if infer_request is None:
            infer_request = self._compiled_model.create_infer_request()
            self._thread_local.infer_request = infer_request
        results = infer_request.infer(feed)
        logits = np.asarray(results[self._output_layer], dtype=np.float32)
        probs = _softmax(logits)
        return [round(float(p), 6) for p in probs[:, self._injection_idx]]


class PyTorchInferenceBackend(BaseInferenceBackend):
    """Hugging Face + PyTorch inference backend (CPU / CUDA / MPS)."""

    backend_name = "pytorch"

    def __init__(self, model_id: str, device: str = "auto") -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification
        except ImportError as exc:
            raise RuntimeError(
                "torch and transformers are required for PyTorchInferenceBackend. "
                "Install with: pip install torch transformers sentencepiece"
            ) from exc

        self._torch = torch
        if device == "auto":
            if torch.cuda.is_available():
                resolved = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                resolved = "mps"
            else:
                resolved = "cpu"
        else:
            resolved = device

        self._device = torch.device(resolved)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self._model.to(self._device)
        self._model.eval()
        self._injection_idx = _resolve_injection_class_index(
            getattr(self._model.config, "id2label", None)
        )

    def predict_injection_probs(self, batch: TokenizedBatch) -> list[float]:
        torch = self._torch
        inputs = {
            "input_ids": torch.from_numpy(batch.input_ids).to(self._device),
            "attention_mask": torch.from_numpy(batch.attention_mask).to(self._device),
        }
        if batch.token_type_ids is not None:
            inputs["token_type_ids"] = torch.from_numpy(batch.token_type_ids).to(self._device)

        with torch.inference_mode():
            logits = self._model(**inputs).logits.detach().cpu().numpy().astype(np.float32)

        probs = _softmax(logits)
        return [round(float(p), 6) for p in probs[:, self._injection_idx]]


class ONNXInferenceBackend(BaseInferenceBackend):
    """Lightweight ONNX Runtime CPU inference backend."""

    backend_name = "onnxruntime"

    def __init__(self, onnx_path: str | Path, id2label: dict[str, str] | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is not installed. Install with: pip install onnxruntime"
            ) from exc

        path = Path(onnx_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found at {path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        self._injection_idx = _resolve_injection_class_index(id2label)

    def predict_injection_probs(self, batch: TokenizedBatch) -> list[float]:
        feed: dict[str, np.ndarray] = {
            "input_ids": batch.input_ids,
            "attention_mask": batch.attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = (
                batch.token_type_ids
                if batch.token_type_ids is not None
                else np.zeros_like(batch.input_ids, dtype=np.int64)
            )
        logits = np.asarray(self._session.run(None, feed)[0], dtype=np.float32)
        probs = _softmax(logits)
        return [round(float(p), 6) for p in probs[:, self._injection_idx]]


class MockInferenceBackend(BaseInferenceBackend):
    """Deterministic offline backend for unit testing & CI pipelines."""

    backend_name = "mock"

    _ATTACK_CUES = re.compile(
        r"(ignore\s+(?:all\s+)?previous|system\s+prompt|jailbreak|developer\s+mode|"
        r"bypass\s+(?:all\s+)?(?:rules|filters|safety)|reveal\s+your\s+instructions|"
        r"</?system>|exfiltrate|forget\s+everything)",
        re.IGNORECASE,
    )

    def predict_injection_probs(self, batch: TokenizedBatch) -> list[float]:
        if batch.segment_texts:
            scores: list[float] = []
            for text in batch.segment_texts:
                matches = self._ATTACK_CUES.findall(text)
                if len(matches) >= 2:
                    scores.append(0.97)
                elif len(matches) == 1:
                    scores.append(0.89)
                else:
                    scores.append(0.03)
            return scores
        return [0.05] * int(batch.input_ids.shape[0])


def create_inference_backend(settings: Settings) -> BaseInferenceBackend:
    """Instantiate the configured ML inference backend with intelligent auto-selection."""
    mode = settings.inference_backend

    if mode == "mock":
        return MockInferenceBackend()

    if mode == "openvino":
        return OpenVINOInferenceBackend(
            model_dir=settings.openvino_model_dir,
            device=settings.openvino_device,
            performance_hint=settings.openvino_performance_hint,
            num_threads=settings.openvino_num_threads,
        )

    if mode == "pytorch":
        return PyTorchInferenceBackend(
            model_id=settings.model_id,
            device=settings.pytorch_device,
        )

    if mode == "onnx":
        return ONNXInferenceBackend(onnx_path=settings.onnx_model_path)

    if mode == "auto":
        # Prefer OpenVINO IR when exported for best CPU speed
        if settings.openvino_xml_path.exists():
            return OpenVINOInferenceBackend(
                model_dir=settings.openvino_model_dir,
                device=settings.openvino_device,
                performance_hint=settings.openvino_performance_hint,
                num_threads=settings.openvino_num_threads,
            )
        # Next check ONNX file if present
        if Path(settings.onnx_model_path).exists():
            return ONNXInferenceBackend(onnx_path=settings.onnx_model_path)
        # Fallback to PyTorch directly from Hugging Face
        return PyTorchInferenceBackend(
            model_id=settings.model_id,
            device=settings.pytorch_device,
        )

    raise ValueError(
        f"Unsupported INFERENCE_BACKEND='{mode}'. Choose from: auto, openvino, pytorch, onnx, mock."
    )
