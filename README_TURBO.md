# Qwen3-TTS Turbo (Based on audio.cpp)

High-performance lossless optimization fork of [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp) (`v0.9.8-mr3-acemusic`), focused on **Qwen3-TTS 0.6B Base** Chinese voice cloning without lowering weight precision.

## Key Optimizations

1. **Heterogeneous Execution (`qwen3_tts.exec_plan`)**
   - Unlocks cross-backend `speech_decoder` execution in `Qwen3TTSSession` (`include/engine/models/qwen3_tts/session.h`, `src/models/qwen3_tts/session.cpp`).
   - Run **Talker + Code Predictor on AVX-512 VNNI CPU** (low per-step latency) while offloading **Speech Decoder (Vocoder) to Vulkan GPU** (3x+ faster Conv1D/Transformer decoding):
     ```bash
     --backend cpu --threads 6 \
       --session-option qwen3_tts.kv_cache_type=f16 \
       --session-option qwen3_tts.packed_projections=true \
       --session-option qwen3_tts.kv_cache_write=optimized \
       --session-option qwen3_tts.talker_kv_cache_alignment=256 \
       --session-option qwen3_tts.conv_weight_type=f16 \
       --session-option qwen3_tts.stitch_decode=true \
       --session-option 'qwen3_tts.exec_plan={"speech_decoder":{"impl":"ggml","backend":"vulkan"}}'
     ```
2. **AVX-512F + AVX-512 VNNI Streamlined Builds**
   - Compiles only `qwen3_tts` (`-DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=qwen3_tts`) with AVX-512 VNNI enabled for 11th Gen+ Intel desktop/laptop CPUs and Intel Xeon Cascade Lake (e.g. Xeon Platinum 8255C).
3. **Ready-to-Use Deployment Profiles**
   - `deploy/windows/`: PowerShell scripts supporting `-Backend hybrid|vulkan|cpu`, `-Quality high|fast`, `-Stream`, and ICL/X-Vector voice cloning.
   - `deploy/linux/`: Debian 12 server launch script & `systemd` unit tuned for 4C / 7.5 GiB RAM (`mem_saver=true`, `idle-unload-ms=600000`, `min-free-memory-mb=512`).

## License

Retains the upstream `LICENSE` from `0xShug0/audio.cpp`.
