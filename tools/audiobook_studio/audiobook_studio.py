#!/usr/bin/env python3
"""
Audiobook Studio v3 (Humanized) for T:\\audio-tts-bench (IndexTTS 2.5)
----------------------------------------------------------------------
Anti-TTS humanization upgrades:
  1. Long-arc continuous phrasing (merges narration & inline lead quotes up to
     135 chars so GPT keeps natural breath, pitch continuity, and storytelling
     momentum instead of cold-resetting every 10 chars).
  2. Native prosody beam search (num_beams=3) + full CFG (cfg_rate=0.7) +
     pure human reference-audio emotion transfer (minimal synthetic emotion_alpha,
     locked duration_scale=1.0).
  3. Breath-preserving assembly (-52 dB silence threshold, 110ms tail pad,
     35ms cosine fade, real studio room-tone bed extracted from reference
     audiobook instead of synthetic white noise, organic pause cadence).
  4. Data-calibrated 10-band studio spectral match: restores the -3.7 dB
     midrange human vowel core (500-1400 Hz) & +2 dB chest warmth (130 Hz)
     while taming 3.6-6.5 kHz neural vocoder glare, aligned to -15.8 LUFS.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

ROOT = r"T:\audio-tts-bench"
DEFAULT_VOICES = os.path.join(ROOT, "voices.json")
DEFAULT_ROOMTONE = os.path.join(ROOT, "refs", "studio_roomtone.wav")
DEFAULT_SERVER = "http://127.0.0.1:8100"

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
    para = para.strip()
    if not para:
        return []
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
        # Unhurried human storytelling pauses (matched to REF 0:30-1:30: med~350-440ms, p75~600ms)
        if clean.endswith(("！", "!")):
            pause = 520
        elif clean.endswith(("？", "?", "……", "...")):
            pause = 460
        elif clean.endswith(("：", ":")):
            pause = 180
        else:
            pause = 360 if is_dlg else 300
        beats.append({
            "speaker": speaker,
            "emotion": emotion,
            "text": clean,
            "is_dialogue": is_dlg,
            "pause_after_ms": pause,
            "para_end": False,
        })
    if beats:
        beats[-1]["pause_after_ms"] = 620
        beats[-1]["para_end"] = True
    return beats


def parse_txt_solo(txt_path: str, max_batch_chars: int = 160, speaker: str = "solo_narrator", pause_after_ms: int = 520):
    """
    Pure solo-narrator long-arc mode:
    Keeps original punctuation intact, merges consecutive paragraphs & dialogue into
    natural continuous storytelling arcs using one unified voice_ref.
    """
    with open(txt_path, "r", encoding="utf-8-sig") as f:
        paras = [line.strip() for line in f.read().splitlines() if line.strip()]

    chunks = []
    cur = ""
    for p in paras:
        if cur and len(cur) + len(p) > max_batch_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip() if cur else p
    if cur:
        chunks.append(cur)

    return [
        {
            "id": f"{idx:04d}_solo_calm",
            "speaker": speaker,
            "emotion": "calm",
            "text": text,
            "pause_after_ms": pause_after_ms,
        }
        for idx, text in enumerate(chunks, 1)
    ]


def parse_txt_to_script(txt_path: str, max_batch_chars: int = 135):
    """
    Parse novel .txt into long-arc humanized beats:
    - Merges consecutive narrator lines up to max_batch_chars so prosody flows naturally.
    - Merges short narrator lead-ins (e.g. '他冷笑一声，压低了声音说道：') directly into
      same-voice protagonist dialogue so the voice actor performs the arc in one breath.
    - Keeps distinct characters (elder_villain, female_lead, whisper_inner) cleanly separated.
    """
    with open(txt_path, "r", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()

    raw_beats = []
    for line in lines:
        raw_beats.extend(split_paragraph_to_beats(line))

    merged = []
    for b in raw_beats:
        if merged:
            prev = merged[-1]
            same_voice_arc = (
                prev["speaker"] == b["speaker"]
                and not prev["para_end"]
                and len(prev["text"]) + len(b["text"]) <= max_batch_chars
            )
            # Fold short narrator colon lead-in into protagonist dialogue for seamless human flow
            narr_into_protag = (
                prev["speaker"] == "narrator"
                and b["speaker"] == "protagonist"
                and not prev["para_end"]
                and len(prev["text"]) <= 28
                and len(prev["text"]) + len(b["text"]) <= max_batch_chars
            )
            if same_voice_arc or narr_into_protag:
                sep = "" if prev["text"][-1] in "。！？…；，：:" else "，"
                prev["text"] += sep + b["text"]
                if narr_into_protag:
                    prev["speaker"] = "protagonist"
                    prev["emotion"] = b["emotion"]
                prev["pause_after_ms"] = b["pause_after_ms"]
                prev["para_end"] = b["para_end"]
                continue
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


def inject_storytelling_prosody(text: str, emotion: str = "calm") -> str:
    """
    Insert natural Chinese sense-group breathing ('意群停连') into long unbroken
    clauses so IndexTTS 2.5 produces organic fast-slow storytelling rhythm
    instead of uniform metronome delivery.
    """
    # Split on existing Chinese/English punctuation while keeping delimiters
    parts = re.split(r'([，。！？；：……,.!?;:])', text)
    out = []
    for seg in parts:
        if not seg or re.fullmatch(r'[，。！？；：……,.!?;:]+', seg):
            out.append(seg)
            continue
        s = seg
        # For dramatic/calm suspense phrases, add subtle breath before pivot adverbs
        if emotion in ("calm", "ominous", "low", "sad") and len(s) >= 7:
            s = re.sub(r'(静得|沉了|只剩|竟然|居然|原来|却)(?=[\u4e00-\u9fff]{2,})',
                       lambda m: (m.group(1) + "……") if m.group(1) == "静得" else ("，" + m.group(1)), s, count=1)
        # Break long unbroken clauses (>= 9 Han chars) at natural locative/subject boundaries
        if len(s) >= 9 and "，" not in s and "……" not in s:
            m = re.search(r'^([\u4e00-\u9fff]{2,5}(?:里|上|中|下|后|前|时|的声音|的少女|的老者|府邸|院子里))([\u4e00-\u9fff]{4,})$', s)
            if m:
                s = m.group(1) + "，" + m.group(2)
            else:
                m2 = re.search(r'^([\u4e00-\u9fff]{3,5})(缓缓|骤然|突然|猛地|隐约|瞬间|果然|竟然|轻快地|压低了)([\u4e00-\u9fff]{3,})$', s)
                if m2:
                    s = m2.group(1) + "，" + m2.group(2) + m2.group(3)
        out.append(s)
    res = "".join(out)
    res = re.sub(r'，{2,}', '，', res)
    res = re.sub(r'^[，、]+', '', res)
    return res


def synth_segment(server_url: str, seg: dict, voices_cfg: dict, out_wav: str,
                  diffusion_steps: int, cfg_rate: float, num_beams: int,
                  repetition_penalty: float, prosody: bool, seed: int):
    spk_cfg = voices_cfg["speakers"].get(seg["speaker"], voices_cfg["speakers"][voices_cfg["default_speaker"]])
    emo_name = seg.get("emotion", spk_cfg.get("default_emotion", "calm"))
    emo_cfg = voices_cfg["emotions"].get(emo_name, voices_cfg["emotions"]["calm"])

    spoken_text = inject_storytelling_prosody(seg["text"], emo_name) if prosody else seg["text"]
    emo_alpha = seg.get("emotion_alpha", emo_cfg["alpha"])
    req_opts = {
        "language": "zh",
        "num_beams": num_beams,
        "do_sample": True,
        "use_emotion_text": False,
        "duration_scale": seg.get("duration_scale", emo_cfg["duration_scale"]),
        "temperature": seg.get("temperature", emo_cfg["temperature"]),
        "top_p": 0.90,
        "top_k": 50,
        "repetition_penalty": repetition_penalty,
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
        "input": spoken_text,
        "response_format": "wav",
        "voice": os.path.splitext(os.path.basename(spk_cfg["voice_ref"]))[0],
        "options": req_opts,
    }

    url = server_url.rstrip("/") + "/v1/audio/speech"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    t0 = time.time()
    with urllib.request.urlopen(req, timeout=480) as resp:
        wav_bytes = resp.read()

    with open(out_wav, "wb") as f:
        f.write(wav_bytes)
    dt = time.time() - t0
    audio_dur = max(0.01, (len(wav_bytes) - 44) / (22050 * 2))
    return dt, audio_dur


def synth_segment_qwen3_icl(server_url: str, seg: dict, voices_cfg: dict, out_wav: str,
                            temperature: float, repetition_penalty: float,
                            max_tokens: int, seed: int):
    spk_cfg = voices_cfg["speakers"].get(seg["speaker"], voices_cfg["speakers"]["solo_dry_icl"])
    ref_text = seg.get("reference_text") or spk_cfg.get("reference_text", "")
    req_opts = {
        "language": "zh",
        "temperature": seg.get("temperature", temperature),
        "top_p": 0.90,
        "top_k": 50,
        "repetition_penalty": repetition_penalty,
        "max_tokens": max_tokens,
        "seed": seg.get("seed", seed),
    }
    if ref_text:
        req_opts["reference_text"] = ref_text

    payload = {
        "model": "qwen3_tts",
        "input": seg["text"],
        "response_format": "wav",
        "voice": os.path.splitext(os.path.basename(spk_cfg["voice_ref"]))[0],
        "options": req_opts,
    }

    url = server_url.rstrip("/") + "/v1/audio/speech"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")

    t0 = time.time()
    with urllib.request.urlopen(req, timeout=480) as resp:
        wav_bytes = resp.read()

    with open(out_wav, "wb") as f:
        f.write(wav_bytes)
    dt = time.time() - t0
    audio_dur = max(0.01, (len(wav_bytes) - 44) / (24000 * 2))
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
            "-af", "highpass=f=105:poles=2,lowpass=f=5200:poles=2,equalizer=f=200:t=q:w=1.2:g=2.0",
            "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    out, _ = p.communicate(x.astype(np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).copy()

def apply_hybrid_dialogue_warm_eq(x: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Gentle warm mic-match EQ on IndexTTS 2.5 dialogue so it blends seamlessly with Qwen3-1.7B narration."""
    af = ",".join([
        "equalizer=f=220:t=q:w=1.0:g=2.2",
        "equalizer=f=1400:t=q:w=1.1:g=-1.8",
        "equalizer=f=3600:t=q:w=1.2:g=-1.5",
        "treble=f=5500:t=q:w=0.8:g=-3.2",
    ])
    p = subprocess.Popen(
        [
            "ffmpeg", "-v", "quiet",
            "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
            "-af", af,
            "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    out, _ = p.communicate(x.astype(np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).copy()


def apply_tempo_rubberband(x: np.ndarray, tempo: float, sr: int = 48000) -> np.ndarray:
    """Formant-preserving dynamic tempo shaping via RubberBand (zero neural stretching artifacts)."""
    if abs(tempo - 1.0) < 0.01:
        return x
    af = f"rubberband=tempo={tempo:.3f}:formant=preserved:pitchq=quality:transients=crisp"
    p = subprocess.Popen(
        [
            "ffmpeg", "-v", "quiet",
            "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
            "-af", af,
            "-f", "f32le", "-ar", str(sr), "-ac", "1", "pipe:1",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    out, _ = p.communicate(x.astype(np.float32).tobytes())
    return np.frombuffer(out, dtype=np.float32).copy()


def tighten_internal_pauses(x: np.ndarray, sr: int = 48000, thresh_db: float = -44.0,
                            min_pause_ms: int = 160, keep_ratio: float = 0.52) -> np.ndarray:
    """Compress sluggish internal TTS comma gaps into crisp, natural human breath pauses."""
    win = int(sr * 0.01)  # 10ms frames
    n = len(x) // win
    if n < 20:
        return x
    thresh = 10 ** (thresh_db / 20.0)
    rms = np.sqrt(np.mean(x[:n * win].reshape(n, win) ** 2, axis=1))
    is_sil = rms < thresh

    out_chunks = []
    i = 0
    xfade = int(sr * 0.012)
    while i < n:
        if not is_sil[i]:
            j = i
            while j < n and not is_sil[j]:
                j += 1
            out_chunks.append(x[i * win : j * win])
            i = j
        else:
            j = i
            while j < n and is_sil[j]:
                j += 1
            dur_ms = (j - i) * 10
            seg = x[i * win : j * win]
            if dur_ms >= min_pause_ms and i > 0 and j < n:
                target_ms = int(min_pause_ms * 0.7 + (dur_ms - min_pause_ms) * keep_ratio)
                target_ms = max(90, min(target_ms, 340))
                target_n = int(sr * target_ms / 1000)
                if target_n < len(seg):
                    half = target_n // 2
                    left = seg[:half]
                    right = seg[-(target_n - half):]
                    if len(left) > xfade and len(right) > xfade:
                        w = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
                        blend = left[-xfade:] * (1.0 - w) + right[:xfade] * w
                        seg = np.concatenate([left[:-xfade], blend, right[xfade:]])
                    else:
                        seg = np.concatenate([left, right])
            out_chunks.append(seg)
            i = j
    if n * win < len(x):
        out_chunks.append(x[n * win :])
    return np.concatenate(out_chunks)


def trim_silence_breath_safe(x: np.ndarray, sr: int = 48000, thresh_db: float = -52.0,
                             lead_pad_ms: int = 45, tail_pad_ms: int = 95) -> np.ndarray:
    """Preserve natural breath intakes & word-final glottal tails with cosine fades."""
    thresh = 10 ** (thresh_db / 20.0)
    win = int(sr * 0.01)
    n_frames = len(x) // win
    if n_frames == 0:
        return x
    rms = np.sqrt(np.mean(x[: n_frames * win].reshape(n_frames, win) ** 2, axis=1))
    idx = np.where(rms > thresh)[0]
    if len(idx) == 0:
        return x
    s = max(0, idx[0] * win - int(sr * lead_pad_ms / 1000))
    e = min(len(x), (idx[-1] + 1) * win + int(sr * tail_pad_ms / 1000))
    y = x[s:e].copy()
    fade = min(int(sr * 0.035), len(y) // 4)
    if fade > 0:
        t = np.linspace(0.0, np.pi, fade, dtype=np.float32)
        y[:fade] *= 0.5 * (1.0 - np.cos(t))
        y[-fade:] *= 0.5 * (1.0 + np.cos(t))
    return y


def normalize_segment_rms(x: np.ndarray, target_rms: float = 0.11, gain_db: float = 0.0) -> np.ndarray:
    # Measure RMS on active speech frames only so quiet pauses don't skew loudness
    win = 960  # 20ms @ 48k
    n = len(x) // win
    if n > 0:
        frm = np.sqrt(np.mean(x[:n*win].reshape(n, win)**2, axis=1))
        active = frm[frm > 0.006]
        cur = float(np.sqrt(np.mean(active**2))) if len(active) > 0 else float(np.sqrt(np.mean(x**2)))
    else:
        cur = float(np.sqrt(np.mean(x**2)))
    scale = (target_rms / (cur + 1e-9)) * (10 ** (gain_db / 20.0))
    return np.clip(x * scale, -0.98, 0.98)


def make_roomtone_bed(total_samples: int, sr: int = 48000) -> np.ndarray:
    """Loop real studio room-tone extracted from the reference audiobook continuously."""
    if os.path.exists(DEFAULT_ROOMTONE):
        rt = load_f32_48k(DEFAULT_ROOMTONE)
        if len(rt) > sr // 4:
            reps = (total_samples // len(rt)) + 2
            return np.tile(rt, reps)[:total_samples]
    rng = np.random.default_rng(2026)
    return rng.normal(0.0, 10 ** (-62.0 / 20.0), total_samples).astype(np.float32)


def extend_studio_air(sig: np.ndarray, sr: int = 48000, air_mix: float = 0.34) -> np.ndarray:
    """Speech-gated 2nd-harmonic bandwidth extension (5.5-8.5 kHz -> 11.2-16.8 kHz) for 24 kHz TTS."""
    sos_src = butter(4, [5500, 8500], btype="bandpass", fs=sr, output="sos")
    hf_src = sosfiltfilt(sos_src, sig).astype(np.float32)

    harm = np.abs(hf_src)
    sos_air = butter(4, [11200, 16800], btype="bandpass", fs=sr, output="sos")
    air = sosfiltfilt(sos_air, harm).astype(np.float32)

    sos_env = butter(2, 35, btype="lowpass", fs=sr, output="sos")
    env_src = np.sqrt(np.maximum(sosfilt(sos_env, hf_src ** 2), 0.0) + 1e-12)
    env_air = np.sqrt(np.maximum(sosfilt(sos_env, air ** 2), 0.0) + 1e-12)
    gate = np.clip((env_src - 2.0e-4) / 1.0e-3, 0.0, 1.0)
    air_norm = air * (env_src / (env_air + 1e-6)) * gate

    out = sig + air_mix * air_norm
    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak > 0.95:
        out *= (0.95 / peak)
    return out.astype(np.float32)


def master_chain(assembled_wav: str, final_out: str, target_lufs: float = -15.8, engine: str = "qwen3_icl"):
    """
    Engine-calibrated 48 kHz studio mastering chain:
    - qwen3_icl (V9 HQ): preserves clean -84 dB noise floor, restores vocal clarity (1.25/2.6/10.6 kHz)
      & extended 12-16 kHz air, 2-pass linear loudnorm + -1.0 dBTP true-peak limiter, 192k AAC.
    - indextts25: de-metallic mid-core spectral match + 10.2 kHz rolloff.
    """
    ext = os.path.splitext(final_out)[1].lower()
    if engine == "qwen3_icl":
        eq = ",".join([
            "highpass=f=65:poles=2",
            "equalizer=f=1250:t=q:w=1.2:g=1.2",
            "equalizer=f=2600:t=q:w=1.5:g=1.0",
            "equalizer=f=10600:t=q:w=1.6:g=2.8",
            "lowpass=f=17500:poles=2",
            "acompressor=threshold=0.10:ratio=1.5:attack=15:release=160:makeup=1.05:knee=4",
        ])
        probe = subprocess.run(
            ["ffmpeg", "-v", "info", "-i", assembled_wav,
             "-af", f"{eq},loudnorm=I={target_lufs:.1f}:TP=-1.2:LRA=7:print_format=json",
             "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr, re.S)
        st = json.loads(m.group(0))
        ln = (
            f"loudnorm=I={target_lufs:.1f}:TP=-1.2:LRA=7:linear=true:"
            f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
            f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:offset={st['target_offset']},"
            f"alimiter=limit=0.87:attack=3:release=40:level=false"
        )
        if ext == ".m4a":
            codec = ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
        elif ext == ".mp3":
            codec = ["-c:a", "libmp3lame", "-b:a", "256k"]
        else:
            codec = ["-c:a", "pcm_s24le"]
        subprocess.run(
            ["ffmpeg", "-y", "-v", "warning", "-i", assembled_wav, "-af", f"{eq},{ln}",
             "-ar", "48000", "-ac", "1", *codec, final_out],
            check=True,
        )
        return

    pre_wav = assembled_wav.replace(".wav", "_eq.wav")
    af_eq = ",".join([
        "volume=-6dB",
        "highpass=f=65:poles=2",
        "equalizer=f=130:t=q:w=1.0:g=2.0",
        "equalizer=f=500:t=q:w=0.9:g=2.2",
        "equalizer=f=1050:t=q:w=0.9:g=3.0",
        "equalizer=f=3600:t=q:w=1.1:g=-1.2",
        "equalizer=f=6500:t=q:w=1.0:g=-1.0",
        "lowpass=f=10200:poles=2",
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
    af_final = f"volume={gain:+.2f}dB,alimiter=limit=0.89:attack=4:release=60:level=false"

    if ext == ".m4a":
        codec = ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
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
    ap = argparse.ArgumentParser(description="Audiobook Studio v9 HQ (Qwen3-TTS ICL + IndexTTS 2.5)")
    ap.add_argument("input", help="Input novel .txt or directed .json script")
    ap.add_argument("-o", "--out", default="", help="Output audio path (.m4a / .wav / .mp3)")
    ap.add_argument("--engine", choices=["qwen3_icl", "indextts25", "hybrid"], default="qwen3_icl",
                    help="TTS engine: qwen3_icl, indextts25, or hybrid (per-beat engine routing)")
    ap.add_argument("--qwen-server", default="http://127.0.0.1:8101", help="[hybrid] Qwen3-TTS server URL")
    ap.add_argument("--index-server", default="http://127.0.0.1:8100", help="[hybrid] IndexTTS 2.5 server URL")
    ap.add_argument("--only-engine", choices=["", "qwen3_icl", "indextts25"], default="",
                    help="[hybrid] Synthesize only beats matching this engine and skip missing other-engine beats")
    ap.add_argument("--synth-only", action="store_true", help="Synthesize segments into work-dir without assembling final audio")
    ap.add_argument("--voices", default=DEFAULT_VOICES, help="Path to voices.json")
    ap.add_argument("--server", default="", help="audiocpp_server base URL (auto: :8101 for qwen3_icl, :8100 for indextts25)")
    ap.add_argument("--speaker", default="", help="Override speaker key in solo mode (default: solo_dry_icl for qwen3_icl)")
    ap.add_argument("--work-dir", default="", help="Cache directory for per-segment wavs")
    ap.add_argument("--max-batch-chars", type=int, default=0, help="Merge continuous narration up to N chars (0=auto)")
    ap.add_argument("--num-beams", type=int, default=1, help="[indextts25] GPT beam width")
    ap.add_argument("--repetition-penalty", type=float, default=0.0, help="Repetition penalty (0=auto: 1.05 qwen3_icl, 2.8 indextts25)")
    ap.add_argument("--temperature", type=float, default=0.85, help="[qwen3_icl] Sampling temperature (default 0.85)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="[qwen3_icl] Max codec tokens per arc")
    ap.add_argument("--diffusion-steps", type=int, default=18, help="[indextts25] CFM diffusion steps")
    ap.add_argument("--cfg-rate", type=float, default=0.7, help="[indextts25] CFG rate")
    ap.add_argument("--solo", action="store_true", help="Pure solo-narrator continuous storytelling arc mode")
    ap.add_argument("--no-prosody", action="store_true", help="[indextts25] Disable automatic Chinese sense-group breath insertion")
    ap.add_argument("--speed", type=float, default=1.0, help="Global speaking rate multiplier (default 1.0 untouched)")
    ap.add_argument("--reuse-cache", action="store_true", help="Reuse cached segment wavs by beat id without re-synthesizing")
    ap.add_argument("--fast", action="store_true", help="[indextts25] Fast preview preset")
    ap.add_argument("--dump-script", action="store_true", help="Save auto-parsed JSON script next to input and exit")
    args = ap.parse_args()

    if not args.server:
        args.server = "http://127.0.0.1:8101" if args.engine == "qwen3_icl" else DEFAULT_SERVER
    if args.repetition_penalty <= 0.0:
        args.repetition_penalty = 1.05 if args.engine == "qwen3_icl" else 2.8
    if args.engine == "qwen3_icl" and not args.input.lower().endswith(".json"):
        args.solo = True
    if args.max_batch_chars <= 0:
        if args.engine == "qwen3_icl":
            args.max_batch_chars = 95
        elif args.solo:
            args.max_batch_chars = 160
        else:
            args.max_batch_chars = 135
    if args.solo:
        args.no_prosody = True
    if args.fast:
        args.num_beams = 1
        args.diffusion_steps = 14

    solo_speaker = args.speaker or ("solo_dry_icl" if args.engine == "qwen3_icl" else "solo_narrator")

    with open(args.voices, "r", encoding="utf-8") as f:
        voices_cfg = json.load(f)

    if args.input.lower().endswith(".json"):
        with open(args.input, "r", encoding="utf-8") as f:
            script = json.load(f)
    else:
        script = (
            parse_txt_solo(args.input, max_batch_chars=args.max_batch_chars,
                           speaker=solo_speaker, pause_after_ms=480 if args.engine == "qwen3_icl" else 580)
            if args.solo
            else parse_txt_to_script(args.input, max_batch_chars=args.max_batch_chars)
        )
        if args.dump_script:
            out_json = os.path.splitext(args.input)[0] + ".script.json"
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(script, f, ensure_ascii=False, indent=2)
            print(f"Script dumped ({len(script)} beats): {out_json}")
            return

    stem = os.path.splitext(os.path.basename(args.input))[0]
    work_dir = args.work_dir or os.path.join(ROOT, "out", f"work_{stem}_{'v8_qwen' if args.engine == 'qwen3_icl' else 'v6'}")
    os.makedirs(work_dir, exist_ok=True)
    final_out = args.out or os.path.join(ROOT, "out", f"{stem}_mastered.m4a")

    sr = 48000
    pieces = []
    total_wall = 0.0
    total_audio = 0.0

    print(
        f"=== Audiobook Studio v9 HQ ({args.engine}): {len(script)} beats | rep={args.repetition_penalty} | temp={args.temperature} | max_chars={args.max_batch_chars} ===",
        flush=True,
    )
    for i, seg in enumerate(script, 1):
        seg_engine = seg.get("engine") if args.engine == "hybrid" else args.engine
        if not seg_engine:
            seg_engine = "qwen3_icl" if seg["speaker"] in ("solo_dry_icl", "solo_narrator") else "indextts25"
        spk_cfg = voices_cfg["speakers"].get(seg["speaker"], voices_cfg["speakers"][voices_cfg["default_speaker"]])
        emo_cfg = voices_cfg["emotions"].get(seg.get("emotion", "calm"), voices_cfg["emotions"]["calm"])
        rep_qwen = 1.05 if args.engine == "hybrid" else args.repetition_penalty
        rep_idx = 2.8 if args.engine == "hybrid" else args.repetition_penalty
        if seg_engine == "qwen3_icl":
            key = hashlib.md5(
                json.dumps(["qwen3_icl", seg["speaker"], spk_cfg.get("reference_text", ""),
                            seg["text"], args.temperature, rep_qwen, args.max_tokens],
                           ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()[:10]
        else:
            eff_vec = seg.get("emotion_vector", emo_cfg["vector"])
            eff_alpha = seg.get("emotion_alpha", emo_cfg["alpha"])
            eff_dur = seg.get("duration_scale", emo_cfg["duration_scale"])
            eff_temp = seg.get("temperature", emo_cfg["temperature"])
            key = hashlib.md5(
                json.dumps([seg["speaker"], seg["emotion"], seg["text"], args.num_beams, rep_idx,
                            args.diffusion_steps, args.cfg_rate, not args.no_prosody,
                            eff_vec, eff_alpha, eff_dur, eff_temp],
                           ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()[:10]
        seg_wav = os.path.join(work_dir, f"{seg['id']}_{key}.wav")
        if not os.path.exists(seg_wav):
            existing = [f for f in os.listdir(work_dir) if f.startswith(seg["id"] + "_") and f.endswith(".wav")]
            if existing and args.reuse_cache:
                seg_wav = os.path.join(work_dir, existing[0])

        if args.only_engine and seg_engine != args.only_engine:
            if not args.synth_only and not os.path.exists(seg_wav):
                raise RuntimeError(f"Missing cached wav for {seg['id']} ({seg_engine}); run --only-engine {seg_engine} --synth-only first")
            if args.synth_only:
                print(f"[{i}/{len(script)}] SKIP {seg['id']} ({seg_engine})", flush=True)
                continue

        if os.path.exists(seg_wav):
            print(f"[{i}/{len(script)}] CACHE {seg['id']} [{seg_engine}] ({len(seg['text'])} chars)", flush=True)
        else:
            if seg_engine == "qwen3_icl":
                srv = args.qwen_server if args.engine == "hybrid" else args.server
                dt, adur = synth_segment_qwen3_icl(
                    srv, seg, voices_cfg, seg_wav,
                    temperature=args.temperature, repetition_penalty=rep_qwen,
                    max_tokens=args.max_tokens, seed=200 + i
                )
            else:
                srv = args.index_server if args.engine == "hybrid" else args.server
                dt, adur = synth_segment(
                    srv, seg, voices_cfg, seg_wav,
                    diffusion_steps=args.diffusion_steps, cfg_rate=args.cfg_rate,
                    num_beams=args.num_beams, repetition_penalty=rep_idx,
                    prosody=not args.no_prosody, seed=100 + i
                )
            total_wall += dt
            total_audio += adur
            print(f"[{i}/{len(script)}] SYNTH {seg['id']} [{seg_engine}] | {len(seg['text'])}字 | {dt:.1f}s -> {adur:.1f}s (RTF {dt/adur:.2f}x)", flush=True)

        if args.synth_only:
            continue

        x = load_f32_48k(seg_wav)
        x = trim_silence_breath_safe(x, sr=sr)
        tempo = (1.0 if seg_engine == "qwen3_icl" else seg.get("tempo", emo_cfg.get("tempo", 1.0))) * args.speed
        x = apply_tempo_rubberband(x, tempo=tempo, sr=sr)
        if args.engine == "hybrid" and seg_engine == "indextts25":
            x = apply_hybrid_dialogue_warm_eq(x, sr=sr)
        if spk_cfg.get("inner_monologue") or seg.get("inner_monologue"):
            x = apply_inner_monologue_fx(x, sr=sr)
        gain_db = seg.get("gain_db", spk_cfg.get("gain_db", 0.0) + (0.0 if seg_engine == "qwen3_icl" else emo_cfg.get("gain_db", 0.0)))
        x = normalize_segment_rms(x, target_rms=0.11, gain_db=gain_db)
        pieces.append(x)

        pause_ms = seg.get("pause_after_ms", 480)
        pieces.append(np.zeros(int(sr * pause_ms / 1000), dtype=np.float32))

    if args.synth_only:
        if total_audio > 0:
            print(f"Synth-only Summary: synth_wall={total_wall:.1f}s, synth_audio={total_audio:.1f}s, avg_RTF={total_wall/total_audio:.2f}x", flush=True)
        return

    full = np.concatenate(pieces)
    master_eng = "qwen3_icl" if args.engine in ("qwen3_icl", "hybrid") else "indextts25"
    if master_eng == "qwen3_icl":
        # Preserve clean -84 dB silence floor (no artificial roomtone hiss) and restore 12-16 kHz air
        full = extend_studio_air(full, sr=sr)
        pcm_codec = "pcm_s24le"
    else:
        full = np.clip(full + make_roomtone_bed(len(full), sr=sr), -0.98, 0.98)
        pcm_codec = "pcm_s16le"

    assembled = os.path.join(work_dir, "_assembled_dry.wav")
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "quiet", "-f", "f32le", "-ar", str(sr), "-ac", "1",
         "-i", "pipe:0", "-c:a", pcm_codec, assembled],
        stdin=subprocess.PIPE,
    )
    p.communicate(full.astype(np.float32).tobytes())

    master_chain(assembled, final_out, engine=master_eng)
    if total_audio > 0:
        print(f"Summary: synth_wall={total_wall:.1f}s, synth_audio={total_audio:.1f}s, avg_RTF={total_wall/total_audio:.2f}x", flush=True)
    print(f"DONE -> {final_out}", flush=True)


if __name__ == "__main__":
    main()
