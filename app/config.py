"""Environment-driven configuration for the Prompt Injection Detection Service.

Zero hardcoded secrets: all sensitive settings (such as API_KEY) are loaded
exclusively from environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings."""

    # Server & Security
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "Prompt Injection Detection Service"))
    app_version: str = "1.0.0"
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))
    api_key: str | None = field(default_factory=lambda: os.getenv("DETECTOR_API_KEY") or None)
    max_body_bytes: int = field(default_factory=lambda: _env_int("MAX_BODY_BYTES", 262_144))  # 256 KB
    max_batch_size: int = field(default_factory=lambda: _env_int("MAX_BATCH_SIZE", 32))

    # Input Validator limits
    min_prompt_chars: int = field(default_factory=lambda: _env_int("MIN_PROMPT_CHARS", 1))
    max_prompt_chars: int = field(default_factory=lambda: _env_int("MAX_PROMPT_CHARS", 32_768))
    max_decoded_segments: int = field(default_factory=lambda: _env_int("MAX_DECODED_SEGMENTS", 4))
    max_decoded_segment_chars: int = field(default_factory=lambda: _env_int("MAX_DECODED_SEGMENT_CHARS", 2048))

    # Standalone Tokenizer
    model_id: str = field(
        default_factory=lambda: os.getenv(
            "MODEL_ID", "protectai/deberta-v3-base-prompt-injection-v2"
        )
    )
    tokenizer_path: str = field(
        default_factory=lambda: os.getenv("TOKENIZER_PATH", "./models/openvino_ir")
    )
    max_seq_length: int = field(default_factory=lambda: _env_int("MAX_SEQ_LENGTH", 512))
    chunk_stride: int = field(default_factory=lambda: _env_int("CHUNK_STRIDE", 128))
    max_chunks: int = field(default_factory=lambda: _env_int("MAX_CHUNKS", 16))

    # ML Inference Backend ("auto", "openvino", "pytorch", "onnx", "mock")
    inference_backend: str = field(
        default_factory=lambda: os.getenv("INFERENCE_BACKEND", "auto").strip().lower()
    )
    openvino_model_dir: str = field(
        default_factory=lambda: os.getenv("OPENVINO_MODEL_DIR", "./models/openvino_ir")
    )
    openvino_device: str = field(
        default_factory=lambda: os.getenv("OPENVINO_DEVICE", "CPU")
    )
    openvino_performance_hint: str = field(
        default_factory=lambda: os.getenv("OPENVINO_PERFORMANCE_HINT", "LATENCY")
    )
    openvino_num_threads: int = field(
        default_factory=lambda: _env_int("OPENVINO_NUM_THREADS", 0)  # 0 = OpenVINO auto
    )
    onnx_model_path: str = field(
        default_factory=lambda: os.getenv("ONNX_MODEL_PATH", "./models/onnx/model.onnx")
    )
    pytorch_device: str = field(
        default_factory=lambda: os.getenv("PYTORCH_DEVICE", "auto")
    )
    warmup_on_startup: bool = field(
        default_factory=lambda: _env_bool("WARMUP_ON_STARTUP", True)
    )

    # Classification Engine Thresholds
    injection_threshold: float = field(
        default_factory=lambda: _env_float("INJECTION_THRESHOLD", 0.75)
    )
    suspicious_threshold: float = field(
        default_factory=lambda: _env_float("SUSPICIOUS_THRESHOLD", 0.40)
    )
    heuristic_boost_weight: float = field(
        default_factory=lambda: _env_float("HEURISTIC_BOOST_WEIGHT", 0.20)
    )

    @property
    def openvino_xml_path(self) -> Path:
        return Path(self.openvino_model_dir) / "openvino_model.xml"


def get_settings() -> Settings:
    """Return a fresh Settings instance from the current environment."""
    return Settings()
