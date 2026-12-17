#!/usr/bin/env bash
# Downloads and SHA-256-verifies the default on-device bilingual caption models
# (Portuguese + English) into src/vendor/bundled-models/ for packaging into the
# APK when built with -Pcapcraft.bundleModels=true.
#
#   src/scripts/bundle-bilingual-models.sh [out-dir]
set -euo pipefail

workspace=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$workspace/vendor/bundled-models}
mkdir -p "$out"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

size_of() {
  if stat -c%s "$1" >/dev/null 2>&1; then
    stat -c%s "$1"
  else
    stat -f%z "$1"
  fi
}

fetch_checked() {
  local rel="$1"
  local url="$2"
  local expected_sha="$3"
  local target="$out/$rel"
  mkdir -p "$(dirname "$target")"

  if [ -f "$target" ]; then
    local existing_sha
    existing_sha=$(sha256_of "$target")
    if [ "$existing_sha" = "$expected_sha" ]; then
      echo "ok (cached): $rel"
      return 0
    fi
    echo "digest mismatch for cached $rel; re-downloading"
    rm -f "$target"
  fi

  local part="$target.part"
  echo "downloading: $rel"
  curl -fsSL --retry 5 --retry-all-errors -C - -o "$part" "$url"
  local actual_sha
  actual_sha=$(sha256_of "$part")
  if [ "$actual_sha" != "$expected_sha" ]; then
    rm -f "$part"
    echo "ERROR: sha256 mismatch for $rel: expected $expected_sha, got $actual_sha" >&2
    exit 1
  fi
  mv "$part" "$target"
  echo "verified: $rel"
}

# 1. Compact multilingual Whisper model (PT, EN and 97 other languages, ~60 MB)
fetch_checked \
  "whisper-models/ggml-base-q5_1.bin" \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base-q5_1.bin" \
  "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"

# 2. English -> Portuguese (and ES/FR/IT/RO) OPUS-MT INT8 ONNX (~113 MB)
EN_ROMANCE="https://huggingface.co/Xenova/opus-mt-en-ROMANCE/resolve/9d2ba69ac80c8e8453c3d9a1e2323a0e7b8ca3cd"
fetch_checked "translation-models/en-romance/config.json" "$EN_ROMANCE/config.json" "dc4f6f9ffbbf1196ff9e8329e5666fe190aef1b1c6806649d86b962b9bde292c"
fetch_checked "translation-models/en-romance/tokenizer.json" "$EN_ROMANCE/tokenizer.json" "31cabbd7e3857f21bcde266b0e84585ef3282133acce42d3765e8f31cb5f4040"
fetch_checked "translation-models/en-romance/onnx/encoder.onnx" "$EN_ROMANCE/onnx/encoder_model_int8.onnx" "f26bc5cd040987159e82a7e65d047de4a302e44cc9676ed240a44d5866b8cbe5"
fetch_checked "translation-models/en-romance/onnx/decoder_merged.onnx" "$EN_ROMANCE/onnx/decoder_model_merged_int8.onnx" "dc25e58bd664fb9a23c6e962cbb5fc078f68de59654d9dff41573c7dcd1453e9"

# 3. Portuguese (and ES/FR/IT/RO) -> English OPUS-MT INT8 ONNX (~113 MB)
ROMANCE_EN="https://huggingface.co/Xenova/opus-mt-ROMANCE-en/resolve/f60feaabe8bb435a5871e7702b25f53a01e770f8"
fetch_checked "translation-models/romance-en/config.json" "$ROMANCE_EN/config.json" "df1876a346b1852ef4590bc74c6e180eb2ba10193cf2bded24c31876f357d83c"
fetch_checked "translation-models/romance-en/tokenizer.json" "$ROMANCE_EN/tokenizer.json" "34979cc78f4dfa92f7b39ad8f0d4068dc7d1be61940f09db5ac77818e013bd99"
fetch_checked "translation-models/romance-en/onnx/encoder.onnx" "$ROMANCE_EN/onnx/encoder_model_int8.onnx" "df97d2f70156a0e3b993c75877e7710831e3f9fc30e6f26f7cad25e0466806c6"
fetch_checked "translation-models/romance-en/onnx/decoder_merged.onnx" "$ROMANCE_EN/onnx/decoder_model_merged_int8.onnx" "61729b29859d821786fa85ddbb44c7d04bcf7deb6d14e9b614bd6c5f6aedb31f"

# Write exact uncompressed size manifest so BundledModels.kt verifies extraction
# even when assets are compressed inside the APK.
manifest="$out/manifest.tsv"
: > "$manifest"
for rel in \
  "whisper-models/ggml-base-q5_1.bin" \
  "translation-models/en-romance/config.json" \
  "translation-models/en-romance/tokenizer.json" \
  "translation-models/en-romance/onnx/encoder.onnx" \
  "translation-models/en-romance/onnx/decoder_merged.onnx" \
  "translation-models/romance-en/config.json" \
  "translation-models/romance-en/tokenizer.json" \
  "translation-models/romance-en/onnx/encoder.onnx" \
  "translation-models/romance-en/onnx/decoder_merged.onnx"
do
  printf '%s\t%s\n' "$rel" "$(size_of "$out/$rel")" >> "$manifest"
done

echo "Bundled PT/EN bilingual models ready in $out"
