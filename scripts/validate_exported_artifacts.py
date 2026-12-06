#!/usr/bin/env python3
"""
Independent Artifact Validator for AI4Bharat IndicConformer 600M MatMul-Only INT8 ONNX Packs.

Completely independent of the private Android application repository.
Performs strict end-to-end verification of exported release directories:
  1. All 7 required files exist and are non-empty.
  2. Real-model anti-synthetic binary size thresholds (encoder >= 50 MB, decoder >= 10 MB).
  3. Exact release manifest schema, pinned upstream repo & commit revision, MIT license,
     attribution file content, zero invented CDN URLs (`downloadUrl == null`), and pending
     status flags for Android hardware and real-speech accuracy validation.
  4. Duplicate-free 5 core files, exact byte sizes, `totalBytes` sum parity, and streaming
     SHA-256 verification directly against files on disk.
  5. Live ONNX graph re-inspection (`onnx.checker.check_model`, 0 `ConvInteger` nodes in
     both encoder and decoder, `MatMulInteger > 0` in encoder, manifest consistency).
  6. Live ONNX Runtime 1.20.0 `CPUExecutionProvider` load, tensor signature verification,
     and dynamic sequence length tests (`T_mel = 80, 160, 320, 640`) with finite outputs.
  7. Live 22-language tokenizer and language-mask consistency (`BLANK_ID == 256`, priority
     languages `hi`, `bn`, `ur`, `as`, all 22 languages matching live CTC decoder width).

Note: Passing this validator verifies ONNX/ORT 1.20.0 export integrity ONLY. It does NOT
verify Android device integration, physical ARM64 memory behavior, or real-speech WER/CER.
"""

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


EXPECTED_PACK_ID = "indic-conformer-600m-int8"
EXPECTED_UPSTREAM_REPO = "ai4bharat/indic-conformer-600m-multilingual"
DEFAULT_EXPECTED_REVISION = "2a77d305038dfc502fd9464e7d028b90381976cb"
EXPECTED_ORT_VERSION = "1.20.0"
EXPECTED_BLANK_ID = 256
MIN_REAL_ENCODER_BYTES = 50_000_000
MIN_REAL_DECODER_BYTES = 10_000_000

REQUIRED_ALL_7 = (
    "encoder.onnx",
    "ctc_decoder.onnx",
    "vocab.json",
    "language_masks.json",
    "config.json",
    "LICENSE_AND_ATTRIBUTION.txt",
    "pack_release_manifest.json",
)
REQUIRED_CORE_5 = {
    "encoder.onnx",
    "ctc_decoder.onnx",
    "vocab.json",
    "language_masks.json",
    "config.json",
}
PRIORITY_INDIC_LANGUAGES = ("hi", "bn", "ur", "as")
ALL_22_INDIC_LANGUAGES = (
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
)


class ArtifactValidationError(RuntimeError):
    """Raised when an exported IndicConformer release pack fails any validation gate."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_manifest_and_files(
    model_dir: Path,
    expected_version: str,
    expected_revision: str,
    min_encoder_bytes: int = MIN_REAL_ENCODER_BYTES,
    min_decoder_bytes: int = MIN_REAL_DECODER_BYTES,
) -> Dict[str, Any]:
    """Validates all 7 files, license/attribution, anti-synthetic sizes, manifest, SHA-256, and tokenizer files."""
    model_dir = model_dir.resolve()
    if not model_dir.is_dir():
        raise ArtifactValidationError(f"Model directory does not exist: {model_dir}")

    missing = [
        name
        for name in REQUIRED_ALL_7
        if not (model_dir / name).is_file() or (model_dir / name).stat().st_size == 0
    ]
    if missing:
        raise ArtifactValidationError(f"Missing or empty required release artifacts: {missing}")

    # Verify MIT attribution notice content
    license_text = (model_dir / "LICENSE_AND_ATTRIBUTION.txt").read_text(encoding="utf-8")
    for token in ("AI4Bharat", "MIT License", EXPECTED_UPSTREAM_REPO):
        if token not in license_text:
            raise ArtifactValidationError(
                f"LICENSE_AND_ATTRIBUTION.txt missing required attribution notice text: '{token}'"
            )

    # Anti-synthetic binary size gate
    enc_bytes = (model_dir / "encoder.onnx").stat().st_size
    dec_bytes = (model_dir / "ctc_decoder.onnx").stat().st_size
    if enc_bytes < min_encoder_bytes:
        raise ArtifactValidationError(
            f"encoder.onnx ({enc_bytes} bytes) is below real-model minimum ({min_encoder_bytes} bytes); "
            "synthetic ONNX graphs are strictly prohibited."
        )
    if dec_bytes < min_decoder_bytes:
        raise ArtifactValidationError(
            f"ctc_decoder.onnx ({dec_bytes} bytes) is below real-model minimum ({min_decoder_bytes} bytes); "
            "synthetic ONNX graphs are strictly prohibited."
        )

    manifest = json.loads((model_dir / "pack_release_manifest.json").read_text(encoding="utf-8"))

    # Manifest identity & governance checks
    if manifest.get("packId") != EXPECTED_PACK_ID:
        raise ArtifactValidationError(f"Unexpected packId: {manifest.get('packId')}")
    if manifest.get("version") != expected_version:
        raise ArtifactValidationError(
            f"Manifest version mismatch: manifest={manifest.get('version')}, expected={expected_version}"
        )
    if manifest.get("upstreamRepo") != EXPECTED_UPSTREAM_REPO:
        raise ArtifactValidationError(f"Unexpected upstreamRepo: {manifest.get('upstreamRepo')}")
    if manifest.get("upstreamRevision") != expected_revision:
        raise ArtifactValidationError(
            f"Upstream revision mismatch: manifest={manifest.get('upstreamRevision')}, expected={expected_revision}"
        )
    if manifest.get("upstreamLicense") != "MIT":
        raise ArtifactValidationError(f"Unexpected upstreamLicense: {manifest.get('upstreamLicense')}")
    if manifest.get("attributionRequired") is not True:
        raise ArtifactValidationError("Manifest must set attributionRequired=true")
    if manifest.get("attributionFile") != "LICENSE_AND_ATTRIBUTION.txt":
        raise ArtifactValidationError(f"Unexpected attributionFile: {manifest.get('attributionFile')}")
    if manifest.get("androidHardwareValidationStatus") != "PENDING":
        raise ArtifactValidationError(
            "androidHardwareValidationStatus must remain PENDING in export-only repository."
        )
    if manifest.get("realSpeechAccuracyValidationStatus") != "PENDING":
        raise ArtifactValidationError(
            "realSpeechAccuracyValidationStatus must remain PENDING in export-only repository."
        )

    # Audit metadata checks in manifest
    enc_audit = manifest.get("graphAudit", {}).get("encoder", {})
    dec_audit = manifest.get("graphAudit", {}).get("ctcDecoder", {})
    ort_audit = manifest.get("onnxRuntimeAudit", {})
    tok_audit = manifest.get("tokenizerAudit", {})

    if enc_audit.get("convIntegerNodes") != 0 or dec_audit.get("convIntegerNodes") != 0:
        raise ArtifactValidationError("ConvInteger operator reported in manifest graphAudit.")
    if int(enc_audit.get("matMulIntegerNodes", 0)) <= 0:
        raise ArtifactValidationError("Expected matMulIntegerNodes > 0 in manifest encoder graphAudit.")
    if enc_audit.get("checkerStatus") != "PASSED" or dec_audit.get("checkerStatus") != "PASSED":
        raise ArtifactValidationError("onnx.checker did not report PASSED in manifest graphAudit.")

    if ort_audit.get("onnxruntimeVersion") != EXPECTED_ORT_VERSION:
        raise ArtifactValidationError(
            f"Expected ORT {EXPECTED_ORT_VERSION} in manifest onnxRuntimeAudit, got {ort_audit.get('onnxruntimeVersion')}"
        )
    if ort_audit.get("executionProvider") != "CPUExecutionProvider":
        raise ArtifactValidationError(f"Unexpected executionProvider: {ort_audit.get('executionProvider')}")
    if not {"audio_signal", "length"}.issubset(set(ort_audit.get("encoderInputs", []))):
        raise ArtifactValidationError(f"Missing encoder inputs in manifest: {ort_audit.get('encoderInputs')}")
    if not {"outputs", "encoded_lengths"}.issubset(set(ort_audit.get("encoderOutputs", []))):
        raise ArtifactValidationError(f"Missing encoder outputs in manifest: {ort_audit.get('encoderOutputs')}")
    if "encoder_output" not in ort_audit.get("decoderInputs", []) or "logprobs" not in ort_audit.get("decoderOutputs", []):
        raise ArtifactValidationError("Missing CTC decoder tensor signatures in manifest.")
    if len(ort_audit.get("dynamicSequenceTests", [])) < 4:
        raise ArtifactValidationError("Expected at least 4 dynamic sequence length tests in manifest.")

    # Verify duplicate-free 5 core files, exact byte sizes, totalBytes parity, SHA-256, and null downloadUrl
    manifest_files = manifest.get("files", [])
    if len(manifest_files) != len(REQUIRED_CORE_5):
        raise ArtifactValidationError(
            f"Expected exactly {len(REQUIRED_CORE_5)} core file entries in manifest, got {len(manifest_files)}"
        )
    seen_core = set()
    computed_total_bytes = 0
    verified_hashes: Dict[str, str] = {}
    for entry in manifest_files:
        rel = entry.get("relativePath")
        if rel not in REQUIRED_CORE_5 or rel in seen_core:
            raise ArtifactValidationError(f"Unexpected or duplicate relativePath in manifest: {rel}")
        seen_core.add(rel)
        if entry.get("downloadUrl") is not None:
            raise ArtifactValidationError(
                f"Invented downloadUrl prohibited before CDN provisioning: {rel} -> {entry.get('downloadUrl')}"
            )
        fpath = model_dir / rel
        actual_bytes = fpath.stat().st_size
        computed_total_bytes += actual_bytes
        if actual_bytes != entry.get("expectedBytes"):
            raise ArtifactValidationError(
                f"Byte size mismatch for {rel}: actual={actual_bytes}, manifest={entry.get('expectedBytes')}"
            )
        actual_sha = sha256_file(fpath)
        if actual_sha != entry.get("sha256"):
            raise ArtifactValidationError(
                f"SHA-256 mismatch for {rel}: actual={actual_sha}, manifest={entry.get('sha256')}"
            )
        verified_hashes[rel] = actual_sha

    if seen_core != REQUIRED_CORE_5:
        raise ArtifactValidationError(
            f"Core file set mismatch: seen={sorted(seen_core)}, expected={sorted(REQUIRED_CORE_5)}"
        )
    if manifest.get("totalBytes") != computed_total_bytes:
        raise ArtifactValidationError(
            f"Manifest totalBytes mismatch: manifest={manifest.get('totalBytes')}, computed={computed_total_bytes}"
        )

    # Validate actual vocab.json, language_masks.json, and config.json on disk
    ctc_width = int(ort_audit.get("ctcVocabWidth", -1))
    if ctc_width <= 0:
        raise ArtifactValidationError(f"Invalid ctcVocabWidth in manifest: {ctc_width}")
    tok_disk = validate_tokenizer_files_on_disk(model_dir, ctc_vocab_width=ctc_width)
    if int(tok_audit.get("blankId", -1)) != EXPECTED_BLANK_ID:
        raise ArtifactValidationError(f"Manifest tokenizer BLANK_ID mismatch: {tok_audit.get('blankId')}")
    if not tok_audit.get("all22Present") or int(tok_audit.get("supportedLanguageCount", 0)) < 22:
        raise ArtifactValidationError(
            f"Manifest tokenizerAudit missing full 22-language coverage: {tok_audit.get('supportedLanguageCount')}"
        )

    return {
        "manifest": manifest,
        "computedTotalBytes": computed_total_bytes,
        "verifiedHashes": verified_hashes,
        "tokenizerDiskAudit": tok_disk,
    }


def validate_tokenizer_files_on_disk(model_dir: Path, ctc_vocab_width: int) -> Dict[str, Any]:
    """Independently parses vocab.json, language_masks.json, and config.json and checks all 22 languages."""
    vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
    masks = json.loads((model_dir / "language_masks.json").read_text(encoding="utf-8"))
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))

    blank_id = int(config.get("BLANK_ID", -1))
    if blank_id != EXPECTED_BLANK_ID:
        raise ArtifactValidationError(
            f"config.json BLANK_ID mismatch: expected {EXPECTED_BLANK_ID}, got {blank_id}"
        )

    missing_priority = [
        lang for lang in PRIORITY_INDIC_LANGUAGES if lang not in vocab or lang not in masks
    ]
    if missing_priority:
        raise ArtifactValidationError(
            f"Missing priority Indic language(s) in vocab/masks: {missing_priority}"
        )

    missing_22 = [
        lang for lang in ALL_22_INDIC_LANGUAGES if lang not in vocab or lang not in masks
    ]
    if missing_22:
        raise ArtifactValidationError(
            f"Missing Indic language(s) from 22-language catalog in vocab/masks: {missing_22}"
        )

    per_lang_counts: Dict[str, int] = {}
    for lang in ALL_22_INDIC_LANGUAGES:
        tokens = vocab[lang]
        raw_mask = masks[lang]
        if not isinstance(tokens, list) or len(tokens) == 0:
            raise ArtifactValidationError(f"Empty or invalid vocab token list for '{lang}'")
        if not isinstance(raw_mask, list) or len(raw_mask) == 0:
            raise ArtifactValidationError(f"Empty or invalid language mask for '{lang}'")
        if isinstance(raw_mask[0], bool):
            if len(raw_mask) != ctc_vocab_width:
                raise ArtifactValidationError(
                    f"Boolean mask length mismatch for '{lang}': len={len(raw_mask)}, ctc_vocab_width={ctc_vocab_width}"
                )
            cols = [i for i, flag in enumerate(raw_mask) if flag]
        else:
            cols = [int(c) for c in raw_mask]
            if min(cols) < 0 or max(cols) >= ctc_vocab_width:
                raise ArtifactValidationError(
                    f"Mask index out of bounds for '{lang}' (ctc_vocab_width={ctc_vocab_width})"
                )
        if blank_id >= len(cols):
            raise ArtifactValidationError(
                f"BLANK_ID={blank_id} out of bounds for '{lang}' masked columns={len(cols)}"
            )
        per_lang_counts[lang] = len(tokens)

    return {
        "blankId": blank_id,
        "supportedLanguageCount": len(per_lang_counts),
        "priorityLanguagesVerified": list(PRIORITY_INDIC_LANGUAGES),
        "all22Verified": True,
    }


def validate_live_onnx_and_ort(model_dir: Path, expected_manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Independently re-loads encoder.onnx & ctc_decoder.onnx with onnx + ONNX Runtime 1.20.0."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    if ort.__version__ != EXPECTED_ORT_VERSION:
        raise ArtifactValidationError(
            f"Installed onnxruntime version is {ort.__version__}, expected {EXPECTED_ORT_VERSION}."
        )

    encoder_path = model_dir / "encoder.onnx"
    decoder_path = model_dir / "ctc_decoder.onnx"

    # 1. Independent ONNX graph & checker audit
    def audit_graph(path: Path, require_matmul_int: bool) -> Dict[str, int]:
        model = onnx.load(str(path), load_external_data=False)
        counts = collections.Counter(node.op_type for node in model.graph.node)
        conv_int = int(counts.get("ConvInteger", 0))
        matmul_int = int(counts.get("MatMulInteger", 0))
        if conv_int != 0:
            raise ArtifactValidationError(f"{path.name} contains {conv_int} unsupported ConvInteger node(s).")
        if require_matmul_int and matmul_int <= 0:
            raise ArtifactValidationError(f"{path.name} contains 0 MatMulInteger nodes (quantization missing).")
        onnx.checker.check_model(str(path))
        return {
            "totalNodes": len(model.graph.node),
            "convIntegerNodes": conv_int,
            "matMulIntegerNodes": matmul_int,
        }

    enc_live = audit_graph(encoder_path, require_matmul_int=True)
    dec_live = audit_graph(decoder_path, require_matmul_int=False)

    manifest_enc = expected_manifest["graphAudit"]["encoder"]
    if enc_live["matMulIntegerNodes"] != int(manifest_enc["matMulIntegerNodes"]):
        raise ArtifactValidationError(
            f"Live encoder MatMulInteger count ({enc_live['matMulIntegerNodes']}) differs from "
            f"manifest ({manifest_enc['matMulIntegerNodes']})."
        )

    # 2. Independent ORT 1.20.0 CPUExecutionProvider session & dynamic sequence validation
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True

    t0 = time.perf_counter()
    enc_sess = ort.InferenceSession(
        str(encoder_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    dec_sess = ort.InferenceSession(
        str(decoder_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    load_ms = (time.perf_counter() - t0) * 1000.0

    enc_in = [i.name for i in enc_sess.get_inputs()]
    enc_out = [o.name for o in enc_sess.get_outputs()]
    dec_in = [i.name for i in dec_sess.get_inputs()]
    dec_out = [o.name for o in dec_sess.get_outputs()]

    if not {"audio_signal", "length"}.issubset(set(enc_in)):
        raise ArtifactValidationError(f"Live encoder inputs mismatch: {enc_in}")
    if not {"outputs", "encoded_lengths"}.issubset(set(enc_out)):
        raise ArtifactValidationError(f"Live encoder outputs mismatch: {enc_out}")
    if "encoder_output" not in dec_in or "logprobs" not in dec_out:
        raise ArtifactValidationError(f"Live decoder signature mismatch: in={dec_in}, out={dec_out}")

    prev_enc_len = 0
    live_ctc_width = -1
    dynamic_latencies_ms: List[Dict[str, Any]] = []
    for t_mel in (80, 160, 320, 640):
        mel = np.zeros((1, 80, t_mel), dtype=np.float32)
        mel_len = np.array([t_mel], dtype=np.int64)
        rs = time.perf_counter()
        e_out, e_lens = enc_sess.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": mel, "length": mel_len},
        )
        lp = dec_sess.run(["logprobs"], {"encoder_output": e_out})[0]
        wall_ms = (time.perf_counter() - rs) * 1000.0

        if not np.all(np.isfinite(e_out)) or not np.all(np.isfinite(lp)):
            raise ArtifactValidationError(f"Non-finite output detected at T_mel={t_mel}")
        cur_enc_len = int(e_lens[0])
        if cur_enc_len <= 0 or cur_enc_len < prev_enc_len:
            raise ArtifactValidationError(
                f"Encoded length did not grow monotonically: prev={prev_enc_len}, cur={cur_enc_len} at T_mel={t_mel}"
            )
        prev_enc_len = cur_enc_len
        live_ctc_width = int(lp.shape[-1])
        dynamic_latencies_ms.append(
            {"tMel": t_mel, "encodedLength": cur_enc_len, "ctcWidth": live_ctc_width, "wallMs": round(wall_ms, 2)}
        )

    # Cross-check live CTC decoder width against tokenizer masks on disk
    validate_tokenizer_files_on_disk(model_dir, ctc_vocab_width=live_ctc_width)

    return {
        "onnxruntimeVersion": ort.__version__,
        "sessionLoadMs": round(load_ms, 2),
        "encoderLiveGraph": enc_live,
        "decoderLiveGraph": dec_live,
        "liveCtcVocabWidth": live_ctc_width,
        "dynamicRuns": dynamic_latencies_ms,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent validator for exported IndicConformer 600M MatMul-only INT8 ONNX artifacts"
    )
    parser.add_argument("--model-dir", required=True, help="Directory containing the 7 exported artifacts")
    parser.add_argument("--expected-version", required=True, help="Expected semantic pack version (e.g. 2.0.0)")
    parser.add_argument(
        "--expected-revision",
        default=DEFAULT_EXPECTED_REVISION,
        help=f"Expected pinned upstream revision SHA (default: {DEFAULT_EXPECTED_REVISION})",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional path to write structured JSON validation summary",
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Unit-test helper ONLY: skip live onnx/onnxruntime loading when validating static metadata fixtures.",
    )
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir).resolve()
    meta_summary = validate_manifest_and_files(
        model_dir=model_dir,
        expected_version=args.expected_version,
        expected_revision=args.expected_revision,
    )

    live_summary: Optional[Dict[str, Any]] = None
    if not args.metadata_only:
        live_summary = validate_live_onnx_and_ort(
            model_dir=model_dir, expected_manifest=meta_summary["manifest"]
        )

    result = {
        "status": "PASSED",
        "mode": "METADATA_ONLY_UNIT_TEST" if args.metadata_only else "FULL_REAL_MODEL_VERIFICATION",
        "modelDir": str(model_dir),
        "packId": EXPECTED_PACK_ID,
        "version": args.expected_version,
        "upstreamRevision": args.expected_revision,
        "totalBytes": meta_summary["computedTotalBytes"],
        "tokenizerAudit": meta_summary["tokenizerDiskAudit"],
        "liveRuntimeAudit": live_summary,
        "androidIntegrationStatus": "PENDING_PRIVATE_REPO_AND_PHYSICAL_ARM64_VALIDATION",
        "realSpeechAccuracyStatus": "PENDING_REAL_SPEECH_CORPUS_EVALUATION",
    }

    if args.report_out:
        out_path = Path(args.report_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"[PASSED] Independent artifact verification succeeded ({result['mode']}): "
        f"7 files, {result['totalBytes'] / (1024 * 1024):.2f} MiB, "
        f"22 Indic languages (hi/bn/ur/as verified), 0 ConvInteger, downloadUrl=null."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ArtifactValidationError as err:
        print(f"[FAILED] {err}", file=sys.stderr)
        raise SystemExit(1)
