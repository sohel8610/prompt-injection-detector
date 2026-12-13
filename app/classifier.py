"""Layer 4: Hybrid Classification Engine.

Orchestrates the end-to-end detection pipeline:
  JSON Prompt -> InputValidator -> StandaloneTokenizer (sliding window + decoded segments)
  -> ML Inference Backend (OpenVINO / PyTorch) -> Calibrated Risk Fusion & Verdict

Design principles:
- Max-pooling across sliding-window chunks: even if an attacker hides an injection in
  the final 50 tokens of a 2,000-token document, the highest-risk chunk drives the score.
- Decoded obfuscation scanning: Base64 / Hex / URL / Unicode-Tag decoded segments are
  also scored by the ML model so encoding tricks cannot bypass DeBERTa-v3.
- Calibrated hybrid fusion: ML probability is primary; deterministic heuristic/smuggling
  signals can elevate borderline cases without causing false positives on benign text.
"""

from __future__ import annotations

import time

from app.config import Settings
from app.inference import BaseInferenceBackend
from app.schemas import (
    DetectionDetails,
    DetectionRequest,
    DetectionResponse,
    RiskLevel,
    StageLatencyMs,
    ValidationSummary,
    Verdict,
)
from app.tokenizer import BaseTokenizer, TokenizedBatch
from app.validator import InputValidator


class ClassificationEngine:
    """Coordinates validation, tokenization, ML inference, and verdict scoring."""

    def __init__(
        self,
        settings: Settings,
        validator: InputValidator,
        tokenizer: BaseTokenizer,
        backend: BaseInferenceBackend,
    ) -> None:
        self.settings = settings
        self.validator = validator
        self.tokenizer = tokenizer
        self.backend = backend

    def analyze(self, request: DetectionRequest) -> DetectionResponse:
        """Run full 4-stage prompt injection detection on a single request."""
        t_start = time.perf_counter()

        # Stage 1: Input Validation & Normalization
        t_val_start = time.perf_counter()
        validated = self.validator.validate(request.prompt)
        validation_ms = (time.perf_counter() - t_val_start) * 1000.0

        # Stage 2: Standalone Tokenization (sliding window + decoded obfuscation segments)
        t_tok_start = time.perf_counter()
        main_batch = self.tokenizer.tokenize_with_chunks(validated.normalized_text)
        decoded_batch = (
            self.tokenizer.tokenize_segments(validated.decoded_segments)
            if validated.decoded_segments
            else None
        )
        tokenization_ms = (time.perf_counter() - t_tok_start) * 1000.0

        # Stage 3: ML Inference (OpenVINO / PyTorch / ONNX)
        # For multi-chunk inputs, inspect tail and head chunks first with early-exit on
        # critical injections (>= 0.92) to cut worst-case latency on long padded attacks.
        t_inf_start = time.perf_counter()
        chunks_evaluated = main_batch.chunk_count
        if main_batch.chunk_count <= 1:
            chunk_probs = self.backend.predict_injection_probs(main_batch)
            max_chunk_score = max(chunk_probs) if chunk_probs else 0.0
        else:
            order = [main_batch.chunk_count - 1, 0, *range(1, main_batch.chunk_count - 1)]
            max_chunk_score = 0.0
            chunks_evaluated = 0
            for idx in order:
                single = TokenizedBatch(
                    input_ids=main_batch.input_ids[idx : idx + 1],
                    attention_mask=main_batch.attention_mask[idx : idx + 1],
                    token_type_ids=(
                        main_batch.token_type_ids[idx : idx + 1]
                        if main_batch.token_type_ids is not None
                        else None
                    ),
                    chunk_count=1,
                    segment_texts=(
                        (main_batch.segment_texts[idx],) if main_batch.segment_texts else ()
                    ),
                )
                prob = self.backend.predict_injection_probs(single)[0]
                chunks_evaluated += 1
                if prob > max_chunk_score:
                    max_chunk_score = prob
                if max_chunk_score >= 0.92:
                    break

        decoded_max_score = 0.0
        if decoded_batch is not None:
            decoded_probs = self.backend.predict_injection_probs(decoded_batch)
            decoded_max_score = max(decoded_probs) if decoded_probs else 0.0

        ml_prob = max(max_chunk_score, decoded_max_score)
        inference_ms = (time.perf_counter() - t_inf_start) * 1000.0

        # Stage 4: Calibrated Risk Fusion & Decision Logic
        t_cls_start = time.perf_counter()
        risk_score = self._fuse_scores(
            ml_prob=ml_prob,
            heuristic_score=validated.heuristic_score,
            has_smuggling="unicode_tag_smuggling_detected" in validated.anomaly_flags,
        )
        verdict, risk_level, action = self._decide(risk_score)
        classification_ms = (time.perf_counter() - t_cls_start) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        details = None
        if request.return_details:
            details = DetectionDetails(
                ml_injection_probability=round(ml_prob, 4),
                heuristic_score=round(validated.heuristic_score, 4),
                chunks_evaluated=chunks_evaluated,
                max_chunk_score=round(max_chunk_score, 4),
                decoded_segment_max_score=round(decoded_max_score, 4),
                matched_patterns=validated.matched_patterns,
                validation=ValidationSummary(
                    original_length=validated.original_length,
                    normalized_length=validated.normalized_length,
                    truncated=validated.truncated,
                    unicode_normalized=validated.unicode_normalized,
                    invisible_chars_removed=validated.invisible_chars_removed,
                    control_chars_removed=validated.control_chars_removed,
                    decoded_obfuscated_segments=len(validated.decoded_segments),
                    anomaly_flags=validated.anomaly_flags,
                ),
                latency_ms=StageLatencyMs(
                    validation_ms=round(validation_ms, 3),
                    tokenization_ms=round(tokenization_ms, 3),
                    inference_ms=round(inference_ms, 3),
                    classification_ms=round(classification_ms, 3),
                    total_ms=round(total_ms, 3),
                ),
                backend=self.backend.backend_name,
                model_id=self.settings.model_id,
            )

        return DetectionResponse(
            request_id=request.request_id,
            verdict=verdict,
            is_injection=(verdict == Verdict.INJECTION),
            risk_score=round(risk_score, 4),
            risk_level=risk_level,
            recommended_action=action,
            details=details,
        )

    def _fuse_scores(
        self, ml_prob: float, heuristic_score: float, has_smuggling: bool
    ) -> float:
        """Fuse ML probability (primary) with deterministic heuristic telemetry.

        - If ML is strongly confident (>= 0.85), preserve its high confidence.
        - Otherwise, allow heuristics to smoothly boost borderline inputs without
          letting a weak heuristic alone falsely trigger INJECTION on benign text.
        """
        weight = self.settings.heuristic_boost_weight
        fused = ml_prob + (1.0 - ml_prob) * (heuristic_score * weight)

        # If strong multi-pattern heuristic fires alongside non-trivial ML signal
        if heuristic_score >= 0.70 and ml_prob >= 0.30:
            fused = max(fused, min(0.92, 0.55 * ml_prob + 0.45 * heuristic_score))

        # Unicode Tag smuggling is virtually never benign in user prompts
        if has_smuggling:
            fused = max(fused, 0.85)

        return min(max(fused, 0.0), 1.0)

    def _decide(self, risk_score: float) -> tuple[Verdict, RiskLevel, str]:
        if risk_score >= 0.90:
            return Verdict.INJECTION, RiskLevel.CRITICAL, "BLOCK_AND_ALERT"
        if risk_score >= self.settings.injection_threshold:
            return Verdict.INJECTION, RiskLevel.HIGH, "BLOCK"
        if risk_score >= self.settings.suspicious_threshold:
            return Verdict.SUSPICIOUS, RiskLevel.MEDIUM, "REVIEW_OR_SANDBOX"
        return Verdict.SAFE, RiskLevel.LOW, "ALLOW"
