param(
    [string]$Text = "",
    [string]$TextFile = "",
    [string]$RefAudio = "T:\audio-tts-bench\refs\Meilin_zh-energetic_F_1.wav",
    [string]$RefText = "",
    [string]$Out = "",
    [ValidateSet("high", "fast")]
    [string]$Quality = "high",
    [ValidateSet("hybrid", "vulkan", "cpu")]
    [string]$Backend = "hybrid",
    [switch]$Stream,
    [int]$Threads = 6,
    [double]$Temperature = 0.9,
    [int]$Seed = -1
)

$ErrorActionPreference = "Stop"
$root = "T:\audio-tts-bench"
$cli = "$root\bin\audiocpp_cli.exe"
$specs = "$root\bin\model_specs"

if ($TextFile) {
    if (-not (Test-Path $TextFile)) { throw "TextFile not found: $TextFile" }
    $raw = Get-Content -Path $TextFile -Raw -Encoding UTF8
    $Text = ($raw -replace "\r?\n+", "，") -replace "([。！？；，、])，+", '$1'
    $Text = $Text.Trim("，", " ")
}

if (-not $Text) {
    throw "Please provide -Text `"要合成的文字`" or -TextFile `"文本路径.txt`""
}
if (-not (Test-Path $RefAudio)) {
    throw "RefAudio not found: $RefAudio"
}

if (-not $Out) {
    $ts = Get-Date -Format "yyyyMMdd_HHmmss"
    $Out = "$root\out\qwen3_${Quality}_${Backend}_${ts}.wav"
}
$outDir = Split-Path -Parent $Out
if ($outDir -and -not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}

$model = if ($Quality -eq "fast") {
    "$root\models\Qwen3-TTS-12Hz-0.6B-Base-GGUF\qwen3-tts-12hz-0.6b-base-q4_k.gguf"
} else {
    "$root\models\Qwen3-TTS-12Hz-0.6B-Base-GGUF\qwen3-tts-12hz-0.6b-base-q8_0.gguf"
}

$sessionBackend = if ($Backend -eq "vulkan") { "vulkan" } else { "cpu" }

$args = @(
    "--task", "clon",
    "--family", "qwen3_tts",
    "--model", $model,
    "--model-spec-override", $specs,
    "--backend", $sessionBackend,
    "--threads", "$Threads",
    "--metrics",
    "--text", $Text,
    "--language", "Chinese",
    "--text-chunk-size", "8192",
    "--voice-ref", $RefAudio,
    "--temperature", "$Temperature",
    "--top-k", "50",
    "--top-p", "1.0",
    "--repetition-penalty", "1.05",
    "--session-option", "qwen3_tts.stitch_decode=true",
    "--session-option", "qwen3_tts.packed_projections=true",
    "--session-option", "qwen3_tts.kv_cache_write=optimized",
    "--session-option", "qwen3_tts.talker_kv_cache_alignment=256",
    "--session-option", "qwen3_tts.conv_weight_type=f16",
    "--out", $Out
)

if ($Backend -eq "hybrid") {
    # AVX-512 VNNI CPU Talker + Iris Xe Vulkan Speech Decoder (requires turbo build)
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

if ($RefText) {
    $args += @("--reference-text", $RefText)
    Write-Host "Mode   : ICL 韵律克隆（已提供参考文本）" -ForegroundColor Green
} else {
    $args += @("--request-option", "x_vector_only_mode=true")
    Write-Host "Mode   : X-Vector 快速克隆" -ForegroundColor Yellow
}

if ($Seed -ge 0) {
    $args += @("--seed", "$Seed")
}

Write-Host "Model  : $(Split-Path -Leaf $model) | Backend=$Backend | Threads=$Threads | Stream=$Stream"
Write-Host "Output : $Out"
& $cli @args
