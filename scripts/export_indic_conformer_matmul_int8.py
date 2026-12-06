#!/usr/bin/env python3
"""
Memory-Safe, Process-Isolated MatMul-Only INT8 ONNX Exporter for
AI4Bharat IndicConformer 600M Multilingual (CTC).

Designed for GitHub Actions standard public-repository `ubuntu-latest` runners
(Linux x86_64, 16 GB RAM, >= 10 GB free SSD):
  - Quantizes ONLY constant-weight `MatMul` ops to INT8 (`MatMulInteger`,
    ARM64 NEON friendly) while preserving all Conv2d/Conv1d layers in FP32
    (zero `ConvInteger(10)` nodes, eliminating ORT 1.20.0 `ORT_NOT_IMPLEMENTED`).
  - Uses external-data intermediate staging during `quantize_dynamic` to avoid
    Protobuf >2 GiB serialization crashes on the 2.35 GB FP32 input encoder,
    then consolidates the quantized (~840 MB) encoder into a single self-contained
    `encoder.onnx` file (< 1.85 GiB).
  - Isolates heavy quantization and ONNX Runtime 1.20.0 validation in separate
    child Python processes so the OS reclaims 100% of quantization peak memory
    before validation starts (keeping peak simultaneous RSS safely within 16 GB).

SECURITY:
  - Never hardcodes, logs, prints, or persists HF_TOKEN.
  - Reads HF_TOKEN exclusively from the process environment.
  - Never invents CDN URLs (`downloadUrl` remains `null`).
"""

import argparse
import collections
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


UPSTREAM_REPO = "ai4bharat/indic-conformer-600m-multilingual"
DEFAULT_UPSTREAM_REVISION = "2a77d305038dfc502fd9464e7d028b90381976cb"
PACK_ID = "indic-conformer-600m-int8"
DEFAULT_PACK_VERSION = "2.0.0"
SCHEMA_VERSION = 1
MIN_APP_VERSION_CODE = 1
MAX_SINGLE_FILE_PROTOBUF_BYTES = int(1.85 * 1024 * 1024 * 1024)
MIN_REAL_ENCODER_BYTES = 50_000_000
MIN_REAL_DECODER_BYTES = 10_000_000

PRIORITY_INDIC_LANGUAGES = ("hi", "bn", "ur", "as")
ALL_22_INDIC_LANGUAGES = (
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
)

ATTRIBUTION_NOTICE_TEXT = """AI4Bharat IndicConformer 600M Multilingual
Upstream Repository: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
Upstream License: MIT License (AI4Bharat / IIT Madras)
First-Party ONNX Packaging: MatMul-only dynamic QInt8 quantization (zero ConvInteger nodes)
for ONNX Runtime 1.20.0 CPU Execution Provider compatibility.

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated model weights under the MIT License, subject to retention of
the upstream AI4Bharat copyright and MIT permission notice.
"""


def read_process_vm_hwm_mb() -> float:
    """Reads Linux /proc/self/status VmHWM (peak resident memory in MiB), or -1.0 if unavailable."""
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return -1.0
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / 1024.0, 1)
    return -1.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_onnx_graph(model_path: Path, run_checker: bool = True) -> Dict[str, Any]:
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    op_counts = collections.Counter(node.op_type for node in model.graph.node)
    conv_int_nodes = [
        n.name or f"<unnamed_{i}>"
        for i, n in enumerate(model.graph.node)
        if n.op_type == "ConvInteger"
    ]
    if conv_int_nodes:
        raise RuntimeError(
            f"VALIDATION FAILED: {model_path.name} contains {len(conv_int_nodes)} unsupported "
            f"ConvInteger node(s) (first 5: {conv_int_nodes[:5]})."
        )

    opsets = [
        {"domain": imp.domain or "ai.onnx", "version": int(imp.version)}
        for imp in model.opset_import
    ]
    inputs = [
        {
            "name": inp.name,
            "elemType": int(inp.type.tensor_type.elem_type),
            "dims": [
                d.dim_param if d.dim_param else int(d.dim_value)
                for d in inp.type.tensor_type.shape.dim
            ],
        }
        for inp in model.graph.input
    ]
    outputs = [
        {
            "name": out.name,
            "elemType": int(out.type.tensor_type.elem_type),
            "dims": [
                d.dim_param if d.dim_param else int(d.dim_value)
                for d in out.type.tensor_type.shape.dim
            ],
        }
        for out in model.graph.output
    ]

    checker_status = "SKIPPED"
    if run_checker:
        onnx.checker.check_model(str(model_path))
        checker_status = "PASSED"

    return {
        "file": model_path.name,
        "bytes": model_path.stat().st_size,
        "irVersion": int(model.ir_version),
        "opsets": opsets,
        "totalNodes": len(model.graph.node),
        "convIntegerNodes": 0,
        "matMulIntegerNodes": int(op_counts.get("MatMulInteger", 0)),
        "dynamicQuantizeLinearNodes": int(op_counts.get("DynamicQuantizeLinear", 0)),
        "convNodesFp32": int(op_counts.get("Conv", 0)),
        "checkerStatus": checker_status,
        "inputs": inputs,
        "outputs": outputs,
    }


def verify_tokenizer_and_masks(out_dir: Path, ctc_vocab_width: int) -> Dict[str, Any]:
    vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
    masks = json.loads((out_dir / "language_masks.json").read_text(encoding="utf-8"))
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    blank_id = int(config.get("BLANK_ID", 256))

    missing_priority = [
        lang for lang in PRIORITY_INDIC_LANGUAGES if lang not in vocab or lang not in masks
    ]
    if missing_priority:
        raise RuntimeError(
            f"Missing priority Indic language entries in vocab/masks: {missing_priority}"
        )

    verified_langs: Dict[str, Dict[str, int]] = {}
    for lang in sorted(set(vocab.keys()) & set(masks.keys())):
        raw_mask = masks[lang]
        if not raw_mask:
            raise RuntimeError(f"Empty language mask for '{lang}'")
        if isinstance(raw_mask[0], bool):
            cols = [i for i, flag in enumerate(raw_mask) if flag]
            if len(raw_mask) != ctc_vocab_width:
                raise RuntimeError(
                    f"Boolean mask length mismatch for '{lang}': "
                    f"len={len(raw_mask)}, ctc_vocab_width={ctc_vocab_width}"
                )
        else:
            cols = [int(c) for c in raw_mask]
            if max(cols) >= ctc_vocab_width or min(cols) < 0:
                raise RuntimeError(
                    f"Mask column out of bounds for '{lang}' (ctc_vocab_width={ctc_vocab_width})"
                )
        if blank_id >= len(cols):
            raise RuntimeError(
                f"BLANK_ID={blank_id} out of range for '{lang}' masked width={len(cols)}"
            )
        verified_langs[lang] = {
            "vocabTokens": len(vocab[lang]),
            "maskedColumns": len(cols),
        }

    return {
        "blankId": blank_id,
        "ctcOutputWidth": ctc_vocab_width,
        "supportedLanguageCount": len(verified_langs),
        "priorityLanguagesPresent": list(PRIORITY_INDIC_LANGUAGES),
        "all22Present": all(lang in verified_langs for lang in ALL_22_INDIC_LANGUAGES),
        "languages": verified_langs,
    }


def verify_ort_1_20_dynamic_sequences(encoder_path: Path, decoder_path: Path) -> Dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    ort_ver = ort.__version__
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True

    t0 = time.perf_counter()
    enc = ort.InferenceSession(
        str(encoder_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    enc_load_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    dec = ort.InferenceSession(
        str(decoder_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    dec_load_ms = (time.perf_counter() - t1) * 1000.0

    enc_input_names = [i.name for i in enc.get_inputs()]
    enc_output_names = [o.name for o in enc.get_outputs()]
    dec_input_names = [i.name for i in dec.get_inputs()]
    dec_output_names = [o.name for o in dec.get_outputs()]

    for req_name in ("audio_signal", "length"):
        if req_name not in enc_input_names:
            raise RuntimeError(
                f"Encoder missing required input '{req_name}'; found {enc_input_names}"
            )
    for req_name in ("outputs", "encoded_lengths"):
        if req_name not in enc_output_names:
            raise RuntimeError(
                f"Encoder missing required output '{req_name}'; found {enc_output_names}"
            )
    if "encoder_output" not in dec_input_names or "logprobs" not in dec_output_names:
        raise RuntimeError(
            f"Decoder tensor signature mismatch: in={dec_input_names}, out={dec_output_names}"
        )

    dynamic_runs = []
    ctc_vocab_width = -1
    for t_mel in (80, 160, 320, 640):
        dummy_mel = np.zeros((1, 80, t_mel), dtype=np.float32)
        dummy_len = np.array([t_mel], dtype=np.int64)
        rs = time.perf_counter()
        enc_out, enc_lens = enc.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": dummy_mel, "length": dummy_len},
        )
        logprobs = dec.run(["logprobs"], {"encoder_output": enc_out})[0]
        elapsed_ms = (time.perf_counter() - rs) * 1000.0

        if not np.all(np.isfinite(enc_out)) or not np.all(np.isfinite(logprobs)):
            raise RuntimeError(f"Non-finite tensor values observed at T_mel={t_mel}")
        ctc_vocab_width = int(logprobs.shape[-1])
        dynamic_runs.append(
            {
                "inputMelFrames": t_mel,
                "encoderOutputShape": [int(x) for x in enc_out.shape],
                "encodedLength": int(enc_lens[0]),
                "logprobsShape": [int(x) for x in logprobs.shape],
                "inferenceMs": round(elapsed_ms, 2),
            }
        )

    return {
        "onnxruntimeVersion": ort_ver,
        "executionProvider": "CPUExecutionProvider",
        "encoderLoadMs": round(enc_load_ms, 2),
        "decoderLoadMs": round(dec_load_ms, 2),
        "encoderInputs": enc_input_names,
        "encoderOutputs": enc_output_names,
        "decoderInputs": dec_input_names,
        "decoderOutputs": dec_output_names,
        "ctcVocabWidth": ctc_vocab_width,
        "dynamicSequenceTests": dynamic_runs,
    }


def run_stage_quantize(fp32_encoder: Path, q8_encoder: Path, stage_dir: Path) -> int:
    """
    Isolated quantization child process.
    1. Runs MatMul-only dynamic QInt8 quantization with external-data staging so the
       2.35 GB FP32 input never triggers Protobuf >2 GiB serialization crashes.
    2. Consolidates the quantized (~840 MB) model into a single self-contained
       `encoder.onnx` if total payload < 1.85 GiB (matching mobile pack format).
    3. Exits so the OS reclaims 100% of quantization memory immediately.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if not fp32_encoder.is_file():
        raise FileNotFoundError(f"Expected upstream FP32 encoder at {fp32_encoder}")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_q8 = stage_dir / "encoder_staged.onnx"

    t0 = time.perf_counter()
    print(
        "[quantize] Running MatMul-only dynamic QInt8 quantization "
        "(op_types_to_quantize=['MatMul'], MatMulConstBOnly=True, external-data staging)..."
    )
    quantize_dynamic(
        model_input=str(fp32_encoder),
        model_output=str(staged_q8),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
        extra_options={"MatMulConstBOnly": True},
        use_external_data_format=True,
    )

    staged_total_bytes = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file())
    print(
        f"[quantize] Staged quantized encoder total={staged_total_bytes / (1024 * 1024):.2f} MiB "
        f"(elapsed={time.perf_counter() - t0:.1f}s, VmHWM={read_process_vm_hwm_mb()} MiB)"
    )
    if staged_total_bytes >= MAX_SINGLE_FILE_PROTOBUF_BYTES:
        raise RuntimeError(
            f"Quantized encoder payload ({staged_total_bytes} bytes) exceeds safe single-file "
            f"Protobuf threshold ({MAX_SINGLE_FILE_PROTOBUF_BYTES} bytes)."
        )

    print("[quantize] Consolidating quantized encoder into single self-contained encoder.onnx...")
    q8_model = onnx.load(str(staged_q8), load_external_data=True)
    onnx.save_model(q8_model, str(q8_encoder), save_as_external_data=False)
    del q8_model
    shutil.rmtree(stage_dir, ignore_errors=True)

    final_bytes = q8_encoder.stat().st_size
    if final_bytes < MIN_REAL_ENCODER_BYTES:
        raise RuntimeError(
            f"Quantized encoder.onnx ({final_bytes} bytes) is unexpectedly below "
            f"{MIN_REAL_ENCODER_BYTES} bytes minimum real-model threshold."
        )
    print(
        f"[quantize] Consolidated {q8_encoder.name} ({final_bytes / (1024 * 1024):.2f} MiB), "
        f"subprocess peak VmHWM={read_process_vm_hwm_mb()} MiB."
    )
    return 0


def run_stage_validate_and_manifest(
    out_dir: Path, revision: str, pack_version: str
) -> int:
    """
    Isolated validation & manifest generation child process (fresh address space,
    zero quantization heap residue).
    """
    q8_encoder = out_dir / "encoder.onnx"
    ctc_decoder = out_dir / "ctc_decoder.onnx"

    print(
        "[validate] Inspecting ONNX graphs (verifying 0 ConvInteger, "
        "MatMulInteger > 0, opset & checker)..."
    )
    enc_graph_audit = inspect_onnx_graph(q8_encoder, run_checker=True)
    if enc_graph_audit["matMulIntegerNodes"] <= 0:
        raise RuntimeError(
            "VALIDATION FAILED: Quantized encoder.onnx contains 0 MatMulInteger nodes; "
            "MatMul-only dynamic QInt8 quantization did not take effect."
        )
    dec_graph_audit = inspect_onnx_graph(ctc_decoder, run_checker=True)

    print(
        "[validate] Running ONNX Runtime 1.20.0 CPUExecutionProvider "
        "dynamic sequence tests (T_mel = 80, 160, 320, 640)..."
    )
    ort_audit = verify_ort_1_20_dynamic_sequences(q8_encoder, ctc_decoder)
    tok_audit = verify_tokenizer_and_masks(
        out_dir, ctc_vocab_width=ort_audit["ctcVocabWidth"]
    )

    print("[validate] Computing streaming SHA-256 digests and writing pack_release_manifest.json...")
    artifact_names = [
        "encoder.onnx",
        "ctc_decoder.onnx",
        "vocab.json",
        "language_masks.json",
        "config.json",
    ]
    files: List[Dict[str, Any]] = []
    total_bytes = 0
    for name in artifact_names:
        p = out_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Required release artifact missing: {p}")
        sz = p.stat().st_size
        total_bytes += sz
        files.append(
            {
                "relativePath": name,
                "downloadUrl": None,
                "expectedBytes": sz,
                "sha256": sha256_file(p),
                "required": True,
            }
        )

    manifest = {
        "packId": PACK_ID,
        "version": pack_version,
        "schemaVersion": SCHEMA_VERSION,
        "minAppVersionCode": MIN_APP_VERSION_CODE,
        "generatedAtUtc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "upstreamRepo": UPSTREAM_REPO,
        "upstreamRevision": revision,
        "upstreamLicense": "MIT",
        "attributionRequired": True,
        "attributionFile": "LICENSE_AND_ATTRIBUTION.txt",
        "quantizationPolicy": "MatMul-only dynamic QInt8 (MatMulConstBOnly=True; zero ConvInteger nodes)",
        "totalBytes": total_bytes,
        "minSupportedDeviceRamMb": None,
        "minRecommendedDeviceRamMb": None,
        "androidHardwareValidationStatus": "PENDING",
        "realSpeechAccuracyValidationStatus": "PENDING",
        "hostingStatus": "PENDING_FIRST_PARTY_CDN_URL",
        "graphAudit": {
            "encoder": enc_graph_audit,
            "ctcDecoder": dec_graph_audit,
        },
        "onnxRuntimeAudit": ort_audit,
        "tokenizerAudit": tok_audit,
        "files": files,
    }

    manifest_path = out_dir / "pack_release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[PASSED] Exported & validated {PACK_ID} v{pack_version} -> {manifest_path} "
        f"({total_bytes / (1024 * 1024):.2f} MiB total, 0 ConvInteger, "
        f"{enc_graph_audit['matMulIntegerNodes']} MatMulInteger, "
        f"ORT {ort_audit['onnxruntimeVersion']}, "
        f"{tok_audit['supportedLanguageCount']} Indic languages, "
        f"validation VmHWM={read_process_vm_hwm_mb()} MiB)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Memory-safe process-isolated MatMul-only INT8 export & ORT 1.20.0 validation "
            "for AI4Bharat IndicConformer 600M Multilingual (CTC)"
        )
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for verified release artifacts")
    parser.add_argument(
        "--revision",
        default=DEFAULT_UPSTREAM_REVISION,
        help=f"Pinned upstream HuggingFace commit SHA (default: {DEFAULT_UPSTREAM_REVISION})",
    )
    parser.add_argument(
        "--pack-version",
        default=DEFAULT_PACK_VERSION,
        help=f"Semantic release version written to pack_release_manifest.json (default: {DEFAULT_PACK_VERSION})",
    )
    parser.add_argument("--cache-dir", default="./.hf_indic_cache", help="Temporary HuggingFace download cache directory")
    parser.add_argument(
        "--cleanup-cache",
        action="store_true",
        help="Delete the 2.35 GB FP32 HuggingFace download cache immediately after quantization to save disk space.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "quantize", "validate"),
        default="all",
        help="Internal process-isolation stage selector (default: all).",
    )
    parser.add_argument("--fp32-encoder", default=None, help="Internal: FP32 encoder path for --stage quantize")
    parser.add_argument("--stage-dir", default=None, help="Internal: staging directory for --stage quantize")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_version = str(args.pack_version).strip() or DEFAULT_PACK_VERSION

    if args.stage == "quantize":
        if not args.fp32_encoder or not args.stage_dir:
            raise ValueError("--fp32-encoder and --stage-dir are required for --stage quantize")
        return run_stage_quantize(
            fp32_encoder=Path(args.fp32_encoder).resolve(),
            q8_encoder=out_dir / "encoder.onnx",
            stage_dir=Path(args.stage_dir).resolve(),
        )

    if args.stage == "validate":
        return run_stage_validate_and_manifest(
            out_dir=out_dir, revision=args.revision, pack_version=pack_version
        )

    # Full orchestrated pipeline with subprocess memory isolation
    token = os.environ.get("HF_TOKEN")
    if not token:
        print(
            "BLOCKED: HF_TOKEN environment variable is required to download gated MIT upstream "
            f"'{UPSTREAM_REPO}'. Configure HF_TOKEN in GitHub Actions Secrets; never hardcode tokens.",
            file=sys.stderr,
        )
        return 2

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(
            f"BLOCKED: Missing required Python dependency ({exc}). "
            "Install with: pip install --no-cache-dir -r scripts/requirements-indic-export.txt",
            file=sys.stderr,
        )
        return 3

    cache_dir = Path(args.cache_dir).resolve()
    print(f"[1/4] Downloading pinned FP32 upstream artifacts from {UPSTREAM_REPO}@{args.revision}...")
    raw_dir = Path(
        snapshot_download(
            repo_id=UPSTREAM_REPO,
            revision=args.revision,
            token=token,
            local_dir=str(cache_dir),
            allow_patterns=[
                "config.json",
                "README.md",
                "model_onnx.py",
                "assets/encoder.onnx",
                "assets/Constant_*",
                "assets/layers.*",
                "assets/onnx__*",
                "assets/pre_encode.*",
                "assets/ctc_decoder.onnx",
                "assets/vocab.json",
                "assets/language_masks.json",
            ],
        )
    )

    fp32_encoder = raw_dir / "assets" / "encoder.onnx"
    if not fp32_encoder.is_file():
        raise FileNotFoundError(f"Expected upstream encoder at {fp32_encoder}")

    print("[2/4] Launching isolated quantization subprocess (ensures full OS RAM reclamation)...")
    stage_dir = cache_dir / "_q8_stage"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "quantize",
            "--out-dir",
            str(out_dir),
            "--fp32-encoder",
            str(fp32_encoder),
            "--stage-dir",
            str(stage_dir),
        ],
        check=True,
    )

    print("[3/4] Copying verified FP32 CTC decoder, 22-language tokenizer/masks, and MIT attribution...")
    ctc_decoder = out_dir / "ctc_decoder.onnx"
    shutil.copy2(raw_dir / "assets" / "ctc_decoder.onnx", ctc_decoder)
    if ctc_decoder.stat().st_size < MIN_REAL_DECODER_BYTES:
        raise RuntimeError(
            f"ctc_decoder.onnx ({ctc_decoder.stat().st_size} bytes) is below "
            f"{MIN_REAL_DECODER_BYTES} bytes minimum real-model threshold."
        )
    shutil.copy2(raw_dir / "assets" / "vocab.json", out_dir / "vocab.json")
    shutil.copy2(raw_dir / "assets" / "language_masks.json", out_dir / "language_masks.json")
    shutil.copy2(raw_dir / "config.json", out_dir / "config.json")
    (out_dir / "LICENSE_AND_ATTRIBUTION.txt").write_text(
        ATTRIBUTION_NOTICE_TEXT, encoding="utf-8"
    )

    if args.cleanup_cache:
        print(f"[3/4] Cleaning temporary FP32 HuggingFace download cache at {cache_dir}...")
        shutil.rmtree(cache_dir, ignore_errors=True)

    print("[4/4] Launching isolated validation & manifest subprocess (ORT 1.20.0 + SHA-256)...")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "validate",
            "--out-dir",
            str(out_dir),
            "--revision",
            args.revision,
            "--pack-version",
            pack_version,
        ],
        check=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
