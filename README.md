# uve-indicconformer-export

Independent, minimal GitHub Actions export and validation pipeline for packaging **AI4Bharat IndicConformer 600M Multilingual (CTC)** as a **MatMul-only dynamic INT8 ONNX** model pack compatible with **ONNX Runtime 1.20.0 CPU Execution Provider** (zero `ConvInteger` operators).

> **Strict Separation Notice:** This public repository contains **only** the model export and independent Python validation pipeline. It contains **no** Android application code, Gradle build files, or private secrets from `Ultimate-Video-Editor`.

---

## 1. Memory-Safe Design for Free Public `ubuntu-latest`

Standard GitHub-hosted `ubuntu-latest` runners for **public** repositories provide **4 vCPUs (x86_64), 16 GB RAM (~15,600 MiB `MemTotal`), and >= 14 GB SSD**.

To export the 2.35 GB FP32 upstream encoder safely inside 16 GB RAM without weakening validation:
1. **Strict Preflight Guard (No Bypass):** The workflow inspects `/proc/meminfo` and `df` before downloading anything, requiring `MemTotal >= 14,500 MiB`, `MemAvailable >= 10,000 MiB`, and `>= 10 GB` free disk on both `$GITHUB_WORKSPACE` and `$RUNNER_TEMP`. If run on an under-provisioned (e.g., 7 GB) runner, it halts immediately with a clear diagnostic.
2. **External-Data Intermediate Staging:** `quantize_dynamic` stages quantized weights with `use_external_data_format=True` to avoid >2 GiB Protobuf serialization crashes on the 2.35 GB FP32 input, then consolidates the quantized (~840 MB) encoder into a single self-contained `encoder.onnx` (`< 1.85 GiB`).
3. **Subprocess Memory Isolation:** Quantization (`--stage quantize`) and ONNX Runtime 1.20.0 validation (`--stage validate`) execute in separate child Python processes so the OS reclaims 100% of quantization memory (~4.5–6.5 GB peak) before ONNX Runtime validation (~2–3 GB peak) begins.
4. **Immediate Cache Cleanup:** `--cleanup-cache` deletes the 2.35 GB FP32 download cache as soon as `encoder.onnx`, `ctc_decoder.onnx`, `vocab.json`, `language_masks.json`, and `config.json` are staged.

---

## 2. Repository Setup (One-Time)

### Step A — Accept Upstream Model Terms on Hugging Face
1. Sign in to Hugging Face and accept the MIT license gating prompt on:
   `https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual`
2. Create a **Read-only** Hugging Face Access Token under `Settings -> Access Tokens`.

### Step B — Configure GitHub Actions Secret (`HF_TOKEN`)
1. Open `https://github.com/faizahmedlaskar-code/uve-indicconformer-export`
2. Navigate to **Settings → Secrets and variables → Actions → New repository secret**
3. Set:
   - **Name:** `HF_TOKEN`
   - **Secret:** your read-only Hugging Face token
4. Click **Add secret**. Never commit, print, or paste `HF_TOKEN` into source files or logs.

---

## 3. Manual Workflow Execution (`workflow_dispatch` Only)

Automatic `push` and `pull_request` triggers are intentionally disabled.

1. Open the **Actions** tab of `faizahmedlaskar-code/uve-indicconformer-export`.
2. Select **Export IndicConformer 600M MatMul-Only INT8 Model**.
3. Click **Run workflow**.
4. Verify inputs:
   - `upstream_revision`: `2a77d305038dfc502fd9464e7d028b90381976cb` (pinned upstream commit SHA)
   - `pack_version`: `2.0.0` (or your target semantic release tag)
5. Click **Run workflow**.

---

## 4. Exported Artifacts & Strict Verification Gates

When the run completes, download the staging artifact **`indic-conformer-600m-int8-v<pack_version>`** containing all **7 verified files**:

```text
indic-conformer-600m-int8-v2.0.0/
├── encoder.onnx                 # MatMul-only dynamic QInt8 (0 ConvInteger, MatMulInteger > 0)
├── ctc_decoder.onnx             # FP32 CTC linear head
├── vocab.json                   # 22-language SentencePiece vocabulary
├── language_masks.json          # 22-language CTC output masks
├── config.json                  # BLANK_ID=256 metadata
├── LICENSE_AND_ATTRIBUTION.txt  # AI4Bharat MIT License & attribution notice
└── pack_release_manifest.json   # Exact byte sizes, SHA-256 digests, ORT 1.20.0 audit, downloadUrl=null
```

Every run independently enforces:
- Real-model binary size floors (`encoder.onnx >= 50 MB`, `ctc_decoder.onnx >= 10 MB` — rejects synthetic graphs)
- `0` `ConvInteger` nodes and `MatMulInteger > 0`
- `onnx.checker.check_model` PASS
- Live ONNX Runtime `1.20.0` `CPUExecutionProvider` tensor signatures and 4 dynamic sequence tests (`T_mel = 80, 160, 320, 640`)
- All 22 Indic languages verified on disk (`BLANK_ID == 256`), including priority languages **Hindi (`hi`)**, **Bengali (`bn`)**, **Urdu (`ur`)**, and **Assamese (`as`)**
- Exact byte sizes, `totalBytes` parity, streaming SHA-256 digests, MIT attribution text, and `downloadUrl: null` (zero invented CDN URLs)

---

## 5. Explicit Scope & Remaining External Validation

Passing this workflow verifies **ONNX export and ORT 1.20.0 CPU compatibility only**. It does **not** prove:
- Private Android app integration (`Ultimate-Video-Editor`) — `PENDING`
- Real recorded speech accuracy (WER/CER across Hindi, Bengali, Urdu, Assamese, Hinglish, Bengali-English) — `PENDING`
- Physical Android ARM64 memory, latency, thermal, and unload validation (4 GB / 6 GB / 8 GB+ RAM devices) — `PENDING`
- First-party HTTPS CDN hosting — `PENDING`
