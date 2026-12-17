#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="${QWEN3_TTS_DIR:-/opt/qwen3-tts-turbo}"
MODEL="${QWEN3_TTS_MODEL:-$BASE_DIR/models/qwen3-tts-12hz-0.6b-base-q8_0.gguf}"
HOST="${QWEN3_TTS_HOST:-127.0.0.1}"
PORT="${QWEN3_TTS_PORT:-8099}"
THREADS="${QWEN3_TTS_THREADS:-4}"

if [ ! -f "$MODEL" ]; then
  echo "[ERROR] Model not found: $MODEL" >&2
  exit 1
fi

exec "$BASE_DIR/audiocpp_server" \
  --ui \
  --host "$HOST" \
  --port "$PORT" \
  --models-root "$BASE_DIR/models" \
  --voice-dir "$BASE_DIR/refs" \
  --model-spec-override "$BASE_DIR/model_specs" \
  --model "$MODEL" \
  --family qwen3_tts \
  --model-id qwen3-tts \
  --task clon \
  --backend cpu \
  --threads "$THREADS" \
  --min-free-memory-mb "${QWEN3_TTS_MIN_FREE_MEM_MB:-0}" \
  --idle-unload-ms 600000 \
  --session-option qwen3_tts.mem_saver=true \
  --session-option qwen3_tts.stitch_decode=true \
  --session-option qwen3_tts.packed_projections=true \
  --session-option qwen3_tts.kv_cache_type=f16 \
  --session-option qwen3_tts.kv_cache_write=optimized \
  --session-option qwen3_tts.talker_kv_cache_alignment=256 \
  --session-option qwen3_tts.conv_weight_type=f16 \
  --session-option qwen3_tts.voice_prompt_cache_slots=2 \
  --request-option language=Chinese \
  --request-option text_chunk_size=8192 \
  --request-option x_vector_only_mode=true \
  --temperature 0.9 \
  --top-k 50 \
  --top-p 1.0 \
  --repetition-penalty 1.05
