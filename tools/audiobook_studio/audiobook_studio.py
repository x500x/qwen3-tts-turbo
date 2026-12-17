#!/usr/bin/env python3
"""
Audiobook Studio for T:\\audio-tts-bench (IndexTTS 2.5)
-------------------------------------------------------
Features:
  1. Accepts either raw novel .txt OR structured .json script.
  2. Auto-parses narrator vs dialogue ("..." / 「...」), infers emotions & pacing
     from punctuation + Chinese dramatic cues, and merges adjacent same-speaker/
     same-emotion short sentences into optimal 45-95 char batches (cuts per-call
     overhead dramatically).
  3. Multi-role / multi-emotion voice pool via voices.json (supports per-speaker
     reference WAV + 8-dim emotion_vector + duration_scale + gain_db + inner
     monologue micro-reverb).
  4. Persistent server reuse (speaker/emotion cache slots) + disk-level segment
     caching (resume on interrupt, or re-render only edited lines).
  5. Studio 48kHz spectral-matched mastering chain calibrated to the reference
     audiobook (restores 2.5k-9kHz presence/air, preserves directed LRA ~4-5 LU,
     zero clipping, -15.8 LUFS), exporting .m4a (AAC 128k 48kHz) and/or .wav.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import numpy as np

ROOT = r"T:\audio-tts-bench"
DEFAULT_VOICES = os.path.join(ROOT, "voices.json")
DEFAULT_SERVER = "http://127.0.0.1:8100"

# Heuristic Chinese cue -> emotion mapping for automatic .txt direction
EMOTION_CUES = [
    ("tense",     r"寒光|骤然|猛地|瞬间|暴起|杀意|破空|咽喉|轰然|惊变|来不及|话音未落|剑拔弩张"),
    ("angry",     r"怒喝|暴怒|咆哮|厉声|咬牙|滚开|混账|找死|放肆|拍案|喝道|冷哼"),
    ("mock",      r"冷笑|嗤笑|嘲讽|玩味|讥讽|坐不住|哼哼|戏谑|嘴角一勾|似笑非笑"),
    ("low",       r"压低|低声|耳语|喃喃|悄悄|轻声|阴沉|悄然|暗自|心中暗道|心想"),
    ("ominous",   r"森然|阴冷|杀机|诡异|幽幽|死寂|寒意|毛骨悚然|不祥"),
    ("sad",       r"叹息|叹了口气|凄然|黯然|悲凉|泪|哽咽|苦笑|寂寥|无奈"),
    ("surprised", r"震惊|惊呼|骇然|瞳孔一缩|倒吸一口凉气|怎么可能|竟是|居然"),
    ("bright",    r"笑道|欣喜|眉眼一弯|欢快|爽朗|哈哈|轻快|明媚"),
]

# Speaker hint heuristics in surrounding narration
FEMALE_HINTS = r"少女|女子|姑娘|师姐|师妹|夫人|小姐|她笑道|她轻声|她说道|她冷声|娇喝|清脆"
ELDER_HINTS  = r"老者|长老|宗主|老祖|老头|苍老|沙哑|沉声道|冷喝|反派|黑衣人"


def infer_emotion(text: str, is_dialogue: bool) -> str:
    for emo, pat in EMOTION_CUES:
        if re.search(pat, text):
            return emo
    if "！" in text or "!" in text:
        return "tense" if len(text) > 12 else "angry"
    if "？" in text or "?" in text:
        return "mock" if is_dialogue else "low"
    if "……" in text or "..." in text:
        return "low"
    return "mock" if is_dialogue else "calm"


def infer_speaker(prev_narration: str, is_dialogue: bool) -> str:
    if not is_dialogue:
        return "narrator"
    if re.search(FEMALE_HINTS, prev_narration):
        return "female_lead"
    if re.search(ELDER_HINTS, prev_narration):
        return "elder_villain"
    if re.search(r"心想|暗道|心中默念|内心", prev_narration):
        return "whisper_inner"
    return "protagonist"


def split_paragraph_to_beats(para: str):
    """Split a paragraph into alternating narration and quoted dialogue segments."""
    para = para.strip()
    if not para:
        return []
    # Match Chinese/English quotes: “...” or 「...」 or "..."
    tokens = re.split(r'(“[^”]+”|「[^」]+」|"[^"]+")', para)
    beats = []
    last_narr = ""
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        is_dlg = (
            (tok.startswith("“") and tok.endswith("”"))
            or (tok.startswith("「") and tok.endswith("」"))
            or (tok.startswith('"') and tok.endswith('"'))
        )
        clean = tok[1:-1].strip() if is_dlg else tok
        if not clean:
            continue
        speaker = infer_speaker(last_narr, is_dlg)
        emotion = infer_emotion(clean if not is_dlg else (last_narr[-18:] + clean), is_dlg)
        if not is_dlg:
            last_narr = clean
        beats.append({
            "speaker": speaker,
            "emotion": emotion,
            "text": clean,
            "is_dialogue": is_dlg,
            "pause_after_ms": 480 if is_dlg else 360,
        })
    if beats:
        beats[-1]["pause_after_ms"] = 800  # paragraph break
    return beats


def parse_txt_to_script(txt_path: str, max_batch_chars: int = 85):
    """Parse novel .txt into directed beats, merging adjacent same-speaker/emotion narration."""
    with open(txt_path, "r", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()

    raw_beats = []
    for line in lines:
        raw_beats.extend(split_paragraph_to_beats(line))

    # Merge adjacent beats with identical (speaker, emotion) up to max_batch_chars
    # to maximize GPU throughput and cut per-request overhead!
    merged = []
    for b in raw_beats:
        if (
            merged
            and merged[-1]["speaker"] == b["speaker"]
            and merged[-1]["emotion"] == b["emotion"]
            and not merged[-1]["is_dialogue"]
            and not b["is_dialogue"]
            and len(merged[-1]["text"]) + len(b["text"]) <= max_batch_chars
        ):
            sep = "" if merged[-1]["text"][-1] in "。！？…；，" else "，"
            merged[-1]["text"] += sep + b["text"]
            merged[-1]["pause_after_ms"] = max(merged[-1]["pause_after_ms"], b["pause_after_ms"])
        else:
            merged.append(b)

    script = []
    for idx, b in enumerate(merged, 1):
        script.append({
            "id": f"{idx:04d}_{b['speaker']}_{b['emotion']}",
            "speaker": b["speaker"],
            "emotion": b["emotion"],
            "text": b["text"],
            "pause_after_ms": b["pause_after_ms"],
        })
    return script


def synth_segment(server_url: str, seg: dict, voices_cfg: dict, out_wav: str,
                  diffusion_steps: int, cfg_rate: float, seed: int):
    spk_cfg = voices_cfg["speakers"].get(seg["speaker"], voices_cfg["speakers"][voices_cfg["default_speaker"]])
    emo_name = seg.get("emotion", spk_cfg.get("default_emotion", "calm"))
    emo_cfg = voices_cfg["emotions"].get(emo_name, voices_cfg["emotions"]["calm"])

    emo_alpha = seg.get("emotion_alpha", emo_cfg["alpha"])
    req_opts = {
        "language": "zh",
        "num_beams": 1,
        "do_sample": True,
        "use_emotion_text": False,
        "duration_scale": seg.get("duration_scale", emo_cfg["duration_scale"]),
        "temperature": seg.get("temperature", emo_cfg["temperature"]),
        "top_p": 0.8,
        "top_k": 30,
        "repetition_penalty": 10.0,
        "seed": seg.get("seed", seed),
    }
    if emo_alpha > 0.0:
        req_opts["emotion_vector"] = seg.get("emotion_vector", emo_cfg["vector"])
        req_opts["emotion_alpha"] = emo_alpha
    if diffusion_steps > 0:
        req_opts["diffusion_steps"] = diffusion_steps
    if cfg_rate >= 0:
        req_opts["cfg_rate"] = cfg_rate

    payload = {
        "model": "indextts25",
        "input": seg["text"],
        "response_format": "wav",
        "voice": os.path.splitext(os.path.basename(spk_cfg["voice_ref"]))[0],
        "options": req_opts,
    }

    url = server_url.rstrip("/") + "/v1/audio/speech"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=360) as resp:
            wav_bytes = resp.read()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        # Compatibility fallback: if non-turbo server rejects diffusion_steps/cfg_rate or voice filename
        if e.code in (400, 500) and ("diffusion_steps" in err_body or "cfg_rate" in err_body or "voice" in err_body):
            req_opts.pop("diffusion_steps", None)
            req_opts.pop("cfg_rate", None)
            payload.pop("voice", None)
            req2 = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                          headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req2, timeout=360) as resp2:
                wav_bytes = resp2.read()
        else:
            raise RuntimeError(f"HTTP {e.code} on {seg['id']}: {err_body}")

    with open(out_wav, "wb") as f:
        f.write(wav_bytes)
    dt = time.time() - t0
    audio_dur = max(0.01, (len(wav_bytes) - 44) / (22050 * 2))
    return dt, audio_dur


def load_f32_48k(path: str) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "quiet", "-i", path, "-ar", "48000", "-ac", "1", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.check_output(cmd), dtype=np.float32).copy()


def apply_inner_monologue_fx(x: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Warm, intimate close-mic rolloff for inner monologue (zero metallic echo)."""
    p = subprocess.Popen(
        [
            "ffmpeg", "-v", "quiet",
            "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
            "-af", "highpass=f=110:poles=2,lowpass=f=5600:poles=2,equalizer=f=220:t=q:w=1.2:g=1.8",
            "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    out, _ = p.communicate(x.astype(np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).copy()


def trim_silence(x: np.ndarray, sr: int = 48000, thresh_db: float = -42.0, pad_ms: int = 35) -> np.ndarray:
    thresh = 10 ** (thresh_db / 20.0)
    win = int(sr * 0.01)
    n_frames = len(x) // win
    if n_frames == 0:
        return x
    rms = np.sqrt(np.mean(x[: n_frames * win].reshape(n_frames, win) ** 2, axis=1))
    idx = np.where(rms > thresh)[0]
    if len(idx) == 0:
        return x
    pad = int(sr * pad_ms / 1000)
    s = max(0, idx[0] * win - pad)
    e = min(len(x), (idx[-1] + 1) * win + pad)
    y = x[s:e].copy()
    fade = min(int(sr * 0.015), len(y) // 4)
    if fade > 0:
        y[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return y


def normalize_segment_rms(x: np.ndarray, target_rms: float = 0.11, gain_db: float = 0.0) -> np.ndarray:
    cur = float(np.sqrt(np.mean(x**2))) + 1e-9
    scale = (target_rms / cur) * (10 ** (gain_db / 20.0))
    return np.clip(x * scale, -0.98, 0.98)


def master_chain(assembled_wav: str, final_out: str, target_lufs: float = -15.8):
    pre_wav = assembled_wav.replace(".wav", "_eq.wav")
    af_eq = ",".join([
        "volume=-6dB",
        "highpass=f=70:poles=2",
        "equalizer=f=240:t=q:w=1.2:g=1.5",
        "equalizer=f=2400:t=q:w=1.2:g=2.2",
        "equalizer=f=4800:t=q:w=1.3:g=2.4",
        "treble=g=1.8:f=7500:t=q:w=0.8",
        "lowpass=f=10500:poles=2",
    ])
    subprocess.run(
        ["ffmpeg", "-y", "-v", "warning", "-i", assembled_wav, "-af", af_eq,
         "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le", pre_wav],
        check=True,
    )
    probe = subprocess.run(
        ["ffmpeg", "-i", pre_wav, "-af", "loudnorm=print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    txt = probe.stderr
    j = json.loads(txt[txt.rfind("{"):txt.rfind("}") + 1])
    gain = target_lufs - float(j["input_i"])
    af_final = f"volume={gain:+.2f}dB,alimiter=limit=0.89:attack=3:release=50:level=false"

    ext = os.path.splitext(final_out)[1].lower()
    if ext == ".m4a":
        codec = ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart"]
    elif ext == ".mp3":
        codec = ["-c:a", "libmp3lame", "-b:a", "192k"]
    else:
        codec = ["-c:a", "pcm_s16le"]

    subprocess.run(
        ["ffmpeg", "-y", "-v", "warning", "-i", pre_wav, "-af", af_final,
         "-ar", "48000", "-ac", "1", *codec, final_out],
        check=True,
    )
    os.remove(pre_wav)


def main():
    ap = argparse.ArgumentParser(description="IndexTTS 2.5 Audiobook Studio (Multi-role + Spectral Mastering)")
    ap.add_argument("input", help="Input novel .txt or directed .json script")
    ap.add_argument("-o", "--out", default="", help="Output audio path (.m4a / .wav / .mp3)")
    ap.add_argument("--voices", default=DEFAULT_VOICES, help="Path to voices.json")
    ap.add_argument("--server", default=DEFAULT_SERVER, help="audiocpp_server base URL")
    ap.add_argument("--work-dir", default="", help="Cache directory for per-segment wavs")
    ap.add_argument("--max-batch-chars", type=int, default=85, help="Merge adjacent narration up to N chars")
    ap.add_argument("--diffusion-steps", type=int, default=16, help="CFM diffusion steps (12 fast, 16 balanced studio, 25 max)")
    ap.add_argument("--cfg-rate", type=float, default=0.7, help="CFG rate (0.7 studio natural voice — do NOT set 0.0 or voice turns metallic)")
    ap.add_argument("--dump-script", action="store_true", help="Save auto-parsed JSON script next to input and exit")
    args = ap.parse_args()

    with open(args.voices, "r", encoding="utf-8") as f:
        voices_cfg = json.load(f)

    if args.input.lower().endswith(".json"):
        with open(args.input, "r", encoding="utf-8") as f:
            script = json.load(f)
    else:
        script = parse_txt_to_script(args.input, max_batch_chars=args.max_batch_chars)
        if args.dump_script:
            out_json = os.path.splitext(args.input)[0] + ".script.json"
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(script, f, ensure_ascii=False, indent=2)
            print(f"Script dumped ({len(script)} beats): {out_json}")
            return

    stem = os.path.splitext(os.path.basename(args.input))[0]
    work_dir = args.work_dir or os.path.join(ROOT, "out", f"work_{stem}")
    os.makedirs(work_dir, exist_ok=True)
    final_out = args.out or os.path.join(ROOT, "out", f"{stem}_mastered.m4a")

    sr = 48000
    pieces = []
    total_wall = 0.0
    total_audio = 0.0

    print(f"=== Audiobook Studio: {len(script)} beats | steps={args.diffusion_steps} | cfg={args.cfg_rate} ===", flush=True)
    for i, seg in enumerate(script, 1):
        spk_cfg = voices_cfg["speakers"].get(seg["speaker"], voices_cfg["speakers"][voices_cfg["default_speaker"]])
        emo_cfg = voices_cfg["emotions"].get(seg.get("emotion", "calm"), voices_cfg["emotions"]["calm"])
        # Content hash key so editing a line invalidates only that line's cache
        key = hashlib.md5(
            json.dumps([seg, args.diffusion_steps, args.cfg_rate], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:10]
        seg_wav = os.path.join(work_dir, f"{seg['id']}_{key}.wav")

        if os.path.exists(seg_wav):
            print(f"[{i}/{len(script)}] CACHE {seg['id']} ({len(seg['text'])} chars)", flush=True)
        else:
            dt, adur = synth_segment(
                args.server, seg, voices_cfg, seg_wav,
                diffusion_steps=args.diffusion_steps, cfg_rate=args.cfg_rate, seed=100 + i
            )
            total_wall += dt
            total_audio += adur
            print(f"[{i}/{len(script)}] SYNTH {seg['id']} | {len(seg['text'])}字 | {dt:.1f}s -> {adur:.1f}s (RTF {dt/adur:.2f}x)", flush=True)

        x = load_f32_48k(seg_wav)
        x = trim_silence(x, sr=sr)
        if spk_cfg.get("inner_monologue") or seg.get("inner_monologue"):
            x = apply_inner_monologue_fx(x, sr=sr)
        gain_db = seg.get("gain_db", spk_cfg.get("gain_db", 0.0) + emo_cfg.get("gain_db", 0.0))
        x = normalize_segment_rms(x, target_rms=0.11, gain_db=gain_db)
        pieces.append(x)

        pause_ms = seg.get("pause_after_ms", 420)
        pause_samples = int(sr * pause_ms / 1000)
        rng = np.random.default_rng(1000 + i)
        pieces.append(rng.normal(0.0, 0.0008, pause_samples).astype(np.float32))

    assembled = os.path.join(work_dir, "_assembled_dry.wav")
    full = np.concatenate(pieces)
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "quiet", "-f", "f32le", "-ar", str(sr), "-ac", "1",
         "-i", "pipe:0", "-c:a", "pcm_s16le", assembled],
        stdin=subprocess.PIPE,
    )
    p.communicate(full.astype(np.float32).tobytes())

    master_chain(assembled, final_out)
    if total_audio > 0:
        print(f"Summary: synth_wall={total_wall:.1f}s, synth_audio={total_audio:.1f}s, avg_RTF={total_wall/total_audio:.2f}x", flush=True)
    print(f"DONE -> {final_out}", flush=True)


if __name__ == "__main__":
    main()
