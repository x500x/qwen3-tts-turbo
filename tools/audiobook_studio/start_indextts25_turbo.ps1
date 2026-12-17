param(
    [ValidateSet("vulkan", "hybrid", "cpu")]
    [string]$Backend = "vulkan",
    [int]$Port = 8100,
    [int]$Threads = 6,
    [string]$DefaultRefAudio = "T:\audio-tts-bench\refs\ref_audiobook_narrator.wav"
)

$ErrorActionPreference = "Stop"
$root = "T:\audio-tts-bench"

# Prefer custom turbo build (supports s2mel/vocoder hybrid offload + diffusion_steps), fallback to bin_full
$turboServer = "$root\bin_indextts_turbo\audiocpp_server.exe"
$fullServer  = "$root\bin_full\audiocpp_server.exe"
if (Test-Path $turboServer) {
    $server = $turboServer
    $specs  = "$root\bin_indextts_turbo\model_specs"
    $isTurbo = $true
} else {
    $server = $fullServer
    $specs  = "$root\bin_full\model_specs"
    $isTurbo = $false
}

$model = "$root\models\IndexTTS2.5-GGUF\index-tts2_5-q8_0.gguf"
if (-not (Test-Path $model)) { throw "Model not found: $model" }

$baseBackend = if ($Backend -eq "vulkan") { "vulkan" } else { "cpu" }

$args = @(
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--models-root", "$root\models",
    "--voice-dir", "$root\refs",
    "--model-spec-override", $specs,
    "--model", $model,
    "--family", "index_tts2",
    "--model-id", "indextts25",
    "--task", "clon",
    "--backend", $baseBackend,
    "--threads", "$Threads",
    "--voice-ref", $DefaultRefAudio,
    "--session-option", "index_tts2.conv_weight_type=f16",
    "--session-option", "index_tts2.speaker_cache_slots=16",
    "--session-option", "index_tts2.emotion_cache_slots=16"
)

if ($Backend -eq "hybrid" -and $isTurbo) {
    # AVX-512 VNNI CPU for autoregressive GPT + Iris Xe Vulkan FP16 for S2Mel & BigVGAN
    $args += @(
        "--session-option", "index_tts2.s2mel_backend=vulkan",
        "--session-option", "index_tts2.vocoder_backend=vulkan"
    )
} elseif ($Backend -eq "vulkan") {
    $args += @("--device", "0")
}

Write-Host "Starting IndexTTS 2.5 Server (Turbo=$isTurbo | Backend=$Backend | Threads=$Threads) on 127.0.0.1:$Port ..." -ForegroundColor Cyan
& $server @args
