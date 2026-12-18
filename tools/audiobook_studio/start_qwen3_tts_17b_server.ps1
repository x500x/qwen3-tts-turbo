$ErrorActionPreference = "Stop"
$Root = "T:\audio-tts-bench"
$Bin = Join-Path $Root "bin_indextts_turbo\audiocpp_server.exe"
$Model = Join-Path $Root "models\Qwen3-TTS-12Hz-1.7B-Base-GGUF\qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf"
$Ref = Join-Path $Root "refs\ref_solo_dry_icl.wav"
$RefText = "七十张饼，买的话得七十点筹码，就算砍价，六十点筹码也是少不了的。这样一来，自己的预算就不够了。"
$VoiceDir = Join-Path $Root "refs"
$LogFile = Join-Path $Root "out\qwen3_tts_17b_server.log"

New-Item -ItemType Directory -Force -Path (Join-Path $Root "out") | Out-Null

$ArgsList = @(
    "--host", "127.0.0.1",
    "--port", "8101",
    "--backend", "vulkan",
    "--threads", "4",
    "--model", $Model,
    "--family", "qwen3_tts",
    "--model-id", "qwen3_tts",
    "--task", "tts",
    "--voice-dir", $VoiceDir,
    "--voice-ref", $Ref,
    "--reference-text", $RefText,
    "--session-option", "qwen3_tts.voice_prompt_cache_slots=4",
    "--no-ui",
    "--log",
    "--log-file", $LogFile
)

Write-Host "Starting Qwen3-TTS-12Hz-1.7B-Base-Q8_0_v2 ICL Server on http://127.0.0.1:8101 ..."
& $Bin @ArgsList
