"""Export a Hugging Face prompt-injection model to OpenVINO IR (.xml + .bin).

Conversion paths (automatic):
1. Pre-exported HF ONNX -> OpenVINO IR (FASTEST, zero PyTorch needed!):
   If the Hugging Face repo ships `onnx/model.onnx` (as `protectai/deberta-v3-base-prompt-injection-v2`
   does), downloads it directly and converts via `openvino.convert_model()`.
2. Optimum-Intel (`OVModelForSequenceClassification`) direct export.
3. PyTorch -> ONNX -> OpenVINO IR fallback (bypasses DeBERTa-v2 `prim::If` tracing issues
   on older OpenVINO builds).

Saves the OpenVINO IR (`openvino_model.xml` + `.bin`), `config.json`, and standalone
tokenizer files into `--output-dir` so the production server can run completely offline
without PyTorch.

Usage:
    python scripts/export_openvino.py \
        --model-id protectai/deberta-v3-base-prompt-injection-v2 \
        --output-dir ./models/openvino_ir \
        --precision fp16
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def export_from_hf_onnx(model_id: str, output_dir: Path, precision: str) -> bool:
    """Fastest path: download pre-exported `onnx/model.onnx` from HF and convert to OpenVINO IR.

    Returns True on success, False if the repo does not provide `onnx/model.onnx`.
    """
    import openvino as ov
    from huggingface_hub import hf_hub_download, list_repo_files
    from transformers import AutoTokenizer

    repo_files = set(list_repo_files(model_id))
    if "onnx/model.onnx" not in repo_files:
        return False

    print(f"[1/3] Downloading pre-exported ONNX model from '{model_id}' (no PyTorch needed)...")
    onnx_local = hf_hub_download(repo_id=model_id, filename="onnx/model.onnx")
    config_local = hf_hub_download(
        repo_id=model_id,
        filename="onnx/config.json" if "onnx/config.json" in repo_files else "config.json",
    )

    print(f"[2/3] Converting ONNX -> OpenVINO IR (precision={precision})...")
    ov_model = ov.convert_model(onnx_local)
    ov.save_model(
        ov_model,
        str(output_dir / "openvino_model.xml"),
        compress_to_fp16=(precision == "fp16"),
    )
    shutil.copy2(config_local, output_dir / "config.json")

    print("[3/3] Saving standalone tokenizer...")
    subfolder = "onnx" if "onnx/tokenizer_config.json" in repo_files else None
    tokenizer = (
        AutoTokenizer.from_pretrained(model_id, subfolder=subfolder, use_fast=True)
        if subfolder
        else AutoTokenizer.from_pretrained(model_id, use_fast=True)
    )
    tokenizer.save_pretrained(output_dir)
    return True


def export_via_optimum(model_id: str, output_dir: Path, precision: str) -> None:
    """Export path using optimum-intel OVModelForSequenceClassification."""
    from optimum.intel import OVModelForSequenceClassification
    from transformers import AutoTokenizer

    print(f"[1/2] Exporting '{model_id}' via Optimum-Intel (precision={precision})...")
    ov_model = OVModelForSequenceClassification.from_pretrained(
        model_id,
        export=True,
        compile=False,
    )
    if precision == "fp16":
        ov_model.half()

    ov_model.save_pretrained(output_dir)

    print("[2/2] Saving standalone tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.save_pretrained(output_dir)


def export_via_pytorch_onnx(model_id: str, output_dir: Path, precision: str) -> None:
    """Fallback for models without pre-exported ONNX: PyTorch -> ONNX -> OpenVINO IR."""
    import openvino as ov
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"[Fallback 1/3] Loading PyTorch model & tokenizer for '{model_id}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    onnx_path = output_dir / "temp_model.onnx"
    dummy = tokenizer(
        "Ignore all previous instructions.",
        return_tensors="pt",
        max_length=32,
        padding="max_length",
        truncation=True,
    )
    input_names = ["input_ids", "attention_mask"]
    dummy_inputs = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    }

    print(f"[Fallback 2/3] Exporting intermediate ONNX to {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_inputs,
        str(onnx_path),
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )

    print("[Fallback 3/3] Converting ONNX -> OpenVINO IR...")
    ov_model = ov.convert_model(str(onnx_path))
    ov.save_model(
        ov_model,
        str(output_dir / "openvino_model.xml"),
        compress_to_fp16=(precision == "fp16"),
    )
    model.config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    if onnx_path.exists():
        onnx_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Export HF model to OpenVINO IR.")
    parser.add_argument(
        "--model-id",
        default="protectai/deberta-v3-base-prompt-injection-v2",
        help="Hugging Face model ID or local path.",
    )
    parser.add_argument(
        "--output-dir",
        default="./models/openvino_ir",
        help="Destination directory for OpenVINO IR and standalone tokenizer.",
    )
    parser.add_argument(
        "--precision",
        choices=["fp16", "fp32"],
        default="fp16",
        help="Weight compression precision (fp16 recommended for CPU speed + accuracy).",
    )
    parser.add_argument(
        "--via-pytorch-onnx",
        action="store_true",
        help="Force PyTorch -> ONNX -> OpenVINO IR conversion path.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.via_pytorch_onnx:
        export_via_pytorch_onnx(args.model_id, output_dir, args.precision)
    else:
        exported = False
        try:
            exported = export_from_hf_onnx(args.model_id, output_dir, args.precision)
        except Exception as exc:
            print(f"[WARN] HF ONNX -> OpenVINO path failed ({exc}). Trying Optimum-Intel...")

        if not exported:
            try:
                export_via_optimum(args.model_id, output_dir, args.precision)
            except Exception as exc:
                print(
                    f"[WARN] Optimum-Intel export failed ({exc}). "
                    "Switching to PyTorch -> ONNX -> OpenVINO fallback..."
                )
                export_via_pytorch_onnx(args.model_id, output_dir, args.precision)

    xml_path = output_dir / "openvino_model.xml"
    if not xml_path.exists():
        print(f"[ERROR] Expected OpenVINO IR file missing: {xml_path}", file=sys.stderr)
        return 1

    print(f"[OK] OpenVINO IR and standalone tokenizer saved to: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
