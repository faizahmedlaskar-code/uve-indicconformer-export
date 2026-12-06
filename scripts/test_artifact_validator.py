#!/usr/bin/env python3
"""
Unit tests for `scripts/validate_exported_artifacts.py`.

Uses Python standard library only so these tests run locally without requiring
real 600M model weights, HF_TOKEN, or private Android code.

NOTE: These unit tests validate the validator's rejection gates and positive
metadata logic ONLY. They never simulate or claim real 600M ONNX export success.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import validate_exported_artifacts as validator  # noqa: E402


def _build_fixture_pack(root: Path, *, encoder_bytes: bytes = b"E" * 1024, decoder_bytes: bytes = b"D" * 1024) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    ctc_width = 300

    (root / "encoder.onnx").write_bytes(encoder_bytes)
    (root / "ctc_decoder.onnx").write_bytes(decoder_bytes)

    vocab = {lang: [f"tok_{lang}_{i}" for i in range(256)] for lang in validator.ALL_22_INDIC_LANGUAGES}
    masks = {lang: list(range(257)) for lang in validator.ALL_22_INDIC_LANGUAGES}
    config = {"BLANK_ID": 256}

    (root / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (root / "language_masks.json").write_text(json.dumps(masks), encoding="utf-8")
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "LICENSE_AND_ATTRIBUTION.txt").write_text(
        "AI4Bharat IndicConformer 600M Multilingual\n"
        "Upstream Repository: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual\n"
        "Upstream License: MIT License\n",
        encoding="utf-8",
    )

    core_names = ["encoder.onnx", "ctc_decoder.onnx", "vocab.json", "language_masks.json", "config.json"]
    files = []
    total_bytes = 0
    for name in core_names:
        p = root / name
        sz = p.stat().st_size
        total_bytes += sz
        files.append(
            {
                "relativePath": name,
                "downloadUrl": None,
                "expectedBytes": sz,
                "sha256": validator.sha256_file(p),
                "required": True,
            }
        )

    manifest = {
        "packId": validator.EXPECTED_PACK_ID,
        "version": "2.0.0",
        "schemaVersion": 1,
        "minAppVersionCode": 1,
        "upstreamRepo": validator.EXPECTED_UPSTREAM_REPO,
        "upstreamRevision": validator.DEFAULT_EXPECTED_REVISION,
        "upstreamLicense": "MIT",
        "attributionRequired": True,
        "attributionFile": "LICENSE_AND_ATTRIBUTION.txt",
        "totalBytes": total_bytes,
        "androidHardwareValidationStatus": "PENDING",
        "realSpeechAccuracyValidationStatus": "PENDING",
        "hostingStatus": "PENDING_FIRST_PARTY_CDN_URL",
        "graphAudit": {
            "encoder": {"convIntegerNodes": 0, "matMulIntegerNodes": 240, "checkerStatus": "PASSED"},
            "ctcDecoder": {"convIntegerNodes": 0, "matMulIntegerNodes": 0, "checkerStatus": "PASSED"},
        },
        "onnxRuntimeAudit": {
            "onnxruntimeVersion": "1.20.0",
            "executionProvider": "CPUExecutionProvider",
            "encoderInputs": ["audio_signal", "length"],
            "encoderOutputs": ["outputs", "encoded_lengths"],
            "decoderInputs": ["encoder_output"],
            "decoderOutputs": ["logprobs"],
            "ctcVocabWidth": ctc_width,
            "dynamicSequenceTests": [
                {"inputMelFrames": 80},
                {"inputMelFrames": 160},
                {"inputMelFrames": 320},
                {"inputMelFrames": 640},
            ],
        },
        "tokenizerAudit": {
            "blankId": 256,
            "supportedLanguageCount": 22,
            "all22Present": True,
            "languages": {lang: {"vocabTokens": 256, "maskedColumns": 257} for lang in validator.ALL_22_INDIC_LANGUAGES},
        },
        "files": files,
    }
    (root / "pack_release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


class TestArtifactValidator(unittest.TestCase):
    def test_rejects_tiny_synthetic_onnx_binaries_under_default_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = _build_fixture_pack(Path(td) / "tiny_pack")
            with self.assertRaises(validator.ArtifactValidationError) as ctx:
                validator.validate_manifest_and_files(
                    pack_dir,
                    expected_version="2.0.0",
                    expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                )
            self.assertIn("synthetic ONNX graphs are strictly prohibited", str(ctx.exception))

    def test_accepts_consistent_fixture_when_testing_metadata_with_explicit_size_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = _build_fixture_pack(Path(td) / "valid_meta_pack")
            summary = validator.validate_manifest_and_files(
                pack_dir,
                expected_version="2.0.0",
                expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                min_encoder_bytes=512,
                min_decoder_bytes=512,
            )
            self.assertTrue(summary["tokenizerDiskAudit"]["all22Verified"])
            self.assertEqual(22, summary["tokenizerDiskAudit"]["supportedLanguageCount"])

    def test_rejects_missing_required_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = _build_fixture_pack(Path(td) / "missing_file")
            (pack_dir / "LICENSE_AND_ATTRIBUTION.txt").unlink()
            with self.assertRaises(validator.ArtifactValidationError) as ctx:
                validator.validate_manifest_and_files(
                    pack_dir,
                    expected_version="2.0.0",
                    expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                    min_encoder_bytes=512,
                    min_decoder_bytes=512,
                )
            self.assertIn("LICENSE_AND_ATTRIBUTION.txt", str(ctx.exception))

    def test_rejects_tampered_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = _build_fixture_pack(Path(td) / "bad_sha")
            mpath = pack_dir / "pack_release_manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            manifest["files"][0]["sha256"] = "0" * 64
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(validator.ArtifactValidationError) as ctx:
                validator.validate_manifest_and_files(
                    pack_dir,
                    expected_version="2.0.0",
                    expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                    min_encoder_bytes=512,
                    min_decoder_bytes=512,
                )
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_rejects_invented_cdn_url(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = _build_fixture_pack(Path(td) / "fake_cdn")
            mpath = pack_dir / "pack_release_manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            manifest["files"][0]["downloadUrl"] = "https://cdn.example.invalid/encoder.onnx"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(validator.ArtifactValidationError) as ctx:
                validator.validate_manifest_and_files(
                    pack_dir,
                    expected_version="2.0.0",
                    expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                    min_encoder_bytes=512,
                    min_decoder_bytes=512,
                )
            self.assertIn("Invented downloadUrl prohibited", str(ctx.exception))

    def test_rejects_conv_integer_or_zero_matmul_integer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = _build_fixture_pack(Path(td) / "bad_ops")
            mpath = pack_dir / "pack_release_manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            manifest["graphAudit"]["encoder"]["convIntegerNodes"] = 1
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(validator.ArtifactValidationError) as ctx:
                validator.validate_manifest_and_files(
                    pack_dir,
                    expected_version="2.0.0",
                    expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                    min_encoder_bytes=512,
                    min_decoder_bytes=512,
                )
            self.assertIn("ConvInteger", str(ctx.exception))

            manifest["graphAudit"]["encoder"]["convIntegerNodes"] = 0
            manifest["graphAudit"]["encoder"]["matMulIntegerNodes"] = 0
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(validator.ArtifactValidationError) as ctx2:
                validator.validate_manifest_and_files(
                    pack_dir,
                    expected_version="2.0.0",
                    expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                    min_encoder_bytes=512,
                    min_decoder_bytes=512,
                )
            self.assertIn("matMulIntegerNodes", str(ctx2.exception))

    def test_rejects_missing_priority_language_assamese(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pack_dir = _build_fixture_pack(Path(td) / "missing_as")
            vocab_path = pack_dir / "vocab.json"
            vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
            del vocab["as"]
            vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
            # Recompute manifest hash/size for vocab.json so tokenizer check is exercised directly
            mpath = pack_dir / "pack_release_manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            total = 0
            for entry in manifest["files"]:
                p = pack_dir / entry["relativePath"]
                entry["expectedBytes"] = p.stat().st_size
                entry["sha256"] = validator.sha256_file(p)
                total += entry["expectedBytes"]
            manifest["totalBytes"] = total
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(validator.ArtifactValidationError) as ctx:
                validator.validate_manifest_and_files(
                    pack_dir,
                    expected_version="2.0.0",
                    expected_revision=validator.DEFAULT_EXPECTED_REVISION,
                    min_encoder_bytes=512,
                    min_decoder_bytes=512,
                )
            self.assertIn("Missing priority Indic language", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
