param(
    [ValidateSet("high", "fast")]
    [string]$Quality = "high",
    [ValidateSet("hybrid", "vulkan", "cpu")]
    [string]$Backend = "hybrid",
    [switch]$Stream,
    [int]$Port = 8099,
    [int]$Threads = 6,
    [string]$DefaultRefAudio = "T:\audio-tts-bench\refs\Meilin_zh-energetic_F_1.wav",
    [string]$DefaultRefText = ""
)

$ErrorActionPreference = "Stop"
$root = "T:\audio-tts-bench"
$server = "$root\bin\audiocpp_server.exe"
$specs = "$root\bin\model_specs"
$model = if ($Quality -eq "fast") {
    "$root\models\Qwen3-TTS-12Hz-0.6B-Base-GGUF\qwen3-tts-12hz-0.6b-base-q4_k.gguf"
} else {
    "$root\models\Qwen3-TTS-12Hz-0.6B-Base-GGUF\qwen3-tts-12hz-0.6b-base-q8_0.gguf"
}

$sessionBackend = if ($Backend -eq "vulkan") { "vulkan" } else { "cpu" }
$bindHost = "127.0.0.1"

$args = @(
    "--ui",
    "--host", $bindHost,
    "--port", "$Port",
    "--models-root", "$root\models",
    "--voice-dir", "$root\refs",
    "--model-spec-override", $specs,
    "--model", $model,
    "--family", "qwen3_tts",
    "--model-id", "qwen3-tts",
    "--task", "clon",
    "--backend", $sessionBackend,
    "--threads", "$Threads",
    "--session-option", "qwen3_tts.stitch_decode=true",
    "--session-option", "qwen3_tts.packed_projections=true",
    "--session-option", "qwen3_tts.kv_cache_write=optimized",
    "--session-option", "qwen3_tts.talker_kv_cache_alignment=256",
    "--session-option", "qwen3_tts.conv_weight_type=f16",
    "--session-option", "qwen3_tts.voice_prompt_cache_slots=4",
    "--request-option", "language=Chinese",
    "--request-option", "text_chunk_size=8192",
    "--temperature", "0.9",
    "--top-k", "50",
    "--top-p", "1.0",
    "--repetition-penalty", "1.05"
)

if ($Backend -eq "hybrid") {
    $args += @(
        "--session-option", "qwen3_tts.kv_cache_type=f16",
        "--session-option", 'qwen3_tts.exec_plan={"speech_decoder":{"impl":"ggml","backend":"vulkan"}}'
    )
} elseif ($Backend -eq "vulkan") {
    $args += @(
        "--device", "0",
        "--session-option", "qwen3_tts.attention=flash",
        "--session-option", "qwen3_tts.kv_cache_type=f32"
    )
} else {
    $args += @(
        "--session-option", "qwen3_tts.kv_cache_type=f16"
    )
}

if ($Stream) {
    $args += @(
        "--mode", "streaming",
        "--session-option", "qwen3_tts.stream_decoder=stateful"
    )
}

if ($DefaultRefAudio -and (Test-Path $DefaultRefAudio)) {
    $args += @("--voice-ref", $DefaultRefAudio)
    if ($DefaultRefText) {
        $args += @("--reference-text", $DefaultRefText)
    } else {
        $args += @("--request-option", "x_vector_only_mode=true")
    }
}

Write-Host "Starting Qwen3-TTS Turbo Server ($Quality | $Backend | Stream=$Stream) on ${bindHost}:${Port} ..." -ForegroundColor Cyan
& $server @args
