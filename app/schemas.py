"""Strict JSON Input & Output Contracts for the Prompt Injection Detection Service."""

from __future__ import annotations

from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Verdict(str, Enum):
    """Primary classification verdict."""

    SAFE = "SAFE"
    SUSPICIOUS = "SUSPICIOUS"
    INJECTION = "INJECTION"


class RiskLevel(str, Enum):
    """Granular risk band for downstream policy enforcement."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class PromptSource(str, Enum):
    """Optional origin hint for telemetry (direct vs indirect injection)."""

    USER_INPUT = "user_input"
    DOCUMENT = "document"
    TOOL_OUTPUT = "tool_output"
    EMAIL = "email"
    WEB_CONTENT = "web_content"
    OTHER = "other"


class DetectionRequest(BaseModel):
    """Text-based JSON input contract for single-prompt inspection."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    prompt: str = Field(
        ...,
        min_length=1,
        description="Raw UTF-8 prompt or untrusted text payload to inspect.",
    )
    request_id: str = Field(
        default_factory=lambda: f"req_{uuid4().hex[:12]}",
        min_length=1,
        max_length=64,
        description="Optional caller-supplied correlation ID.",
    )
    source: PromptSource = Field(
        default=PromptSource.USER_INPUT,
        description="Origin of the text (helps distinguish direct vs indirect injection).",
    )
    return_details: bool = Field(
        default=True,
        description="Include validation anomalies, chunk scores, and per-stage latency.",
    )

    @field_validator("prompt")
    @classmethod
    def reject_blank_prompt(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Prompt must contain at least one non-whitespace character.")
        return value


class BatchDetectionRequest(BaseModel):
    """JSON input contract for batch prompt inspection."""

    model_config = ConfigDict(extra="forbid")

    items: list[DetectionRequest] = Field(
        ...,
        min_length=1,
        max_length=32,
        description="List of prompt detection requests to evaluate in one call.",
    )


class StageLatencyMs(BaseModel):
    """Per-stage execution latency in milliseconds."""

    validation_ms: float
    tokenization_ms: float
    inference_ms: float
    classification_ms: float
    total_ms: float


class ValidationSummary(BaseModel):
    """Security telemetry emitted by the Input Validator."""

    original_length: int
    normalized_length: int
    truncated: bool
    unicode_normalized: bool
    invisible_chars_removed: int
    control_chars_removed: int
    decoded_obfuscated_segments: int
    anomaly_flags: list[str]


class DetectionDetails(BaseModel):
    """Optional diagnostic breakdown returned when return_details=True."""

    ml_injection_probability: float
    heuristic_score: float
    chunks_evaluated: int
    max_chunk_score: float
    decoded_segment_max_score: float
    matched_patterns: list[str]
    validation: ValidationSummary
    latency_ms: StageLatencyMs
    backend: str
    model_id: str


class DetectionResponse(BaseModel):
    """Structured JSON output contract."""

    request_id: str
    verdict: Verdict
    is_injection: bool
    risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    recommended_action: str
    details: DetectionDetails | None = None


class BatchDetectionResponse(BaseModel):
    """Batch response envelope."""

    count: int
    flagged_count: int
    total_ms: float
    results: list[DetectionResponse]


class HealthResponse(BaseModel):
    """Service health & readiness payload."""

    status: str
    service: str
    version: str
    backend: str
    model_id: str
    ready: bool
    details: dict[str, Any] = Field(default_factory=dict)
