# Qwen3-TTS Turbo API 文档

基于 **Qwen3-TTS Turbo**（`qwen3-tts-12hz-0.6b-base-q8_0.gguf`，AVX-512 VNNI 加速），提供 OpenAI 兼容的语音合成与零样本音色克隆 HTTP API。

- **API Base URL**：`http://127.0.0.1:8099`
- **模型 ID**：`qwen3-tts`
- **默认输出格式**：`24000 Hz` 单声道 `16-bit PCM WAV`
- **鉴权**：当前无需 API Key（使用 OpenAI SDK 时 `api_key` 可填任意非空占位符）

---

## 端点一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查，返回运行状态、后端与 Git 版本 |
| `GET` | `/v1/models` | 列出已加载模型及状态；`?include_params=true` 可查询全部可调参数 |
| `GET` | `/v1/audio/voices` | 返回服务器内置参考音色列表（不含 `.wav` 后缀） |
| `GET` | `/v1/ui/voice-preview?voice=<name>` | 获取内置参考音色的原始 WAV 音频（支持试听与 Range） |
| `POST` | `/v1/audio/speech` | 核心语音合成与音色克隆接口 |

---

## `POST /v1/audio/speech`

请求头：`Content-Type: application/json`。必须通过 `voice` 或 `voice_ref` 提供参考音色。

### 请求参数

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `model` | `string` | 是 | - | 固定填 `"qwen3-tts"` |
| `input` | `string` | 是 | - | 要合成的文本内容 |
| `voice` | `string` | 二选一 | - | 服务器内置音色名称，如 `"Meilin_zh-energetic_F_1"`（通过 `GET /v1/audio/voices` 获取） |
| `voice_ref` | `object` | 二选一 | - | 自定义内联参考音频：`{"type":"base64","data":"<WAV_BASE64>"}`（支持 `data:audio/wav;base64,...`，解码后上限 5 MiB） |
| `reference_text` | `string` | 否 | - | 参考音频对应的文本；填写并配合 `options.x_vector_only_mode: false` 可启用 ICL 韵律克隆 |
| `language` | `string` | 否 | `"Chinese"` | `Chinese` / `English` / `Japanese` / `Korean` / `auto` |
| `response_format` | `string` | 否 | `"wav"` | `"wav"` 返回 `audio/wav` 二进制；`"json"` 或 `"b64_json"` 返回 JSON 内嵌 Base64 WAV |
| `temperature` | `number` | 否 | `0.9` | 采样温度 |
| `top_k` | `integer` | 否 | `50` | Top-K 采样 |
| `top_p` | `number` | 否 | `1.0` | Top-P 核采样 |
| `repetition_penalty` | `number` | 否 | `1.05` | 重复惩罚系数 |
| `seed` | `integer \| string` | 否 | `-1` | 随机种子；`-1` 为每次随机 |
| `options` | `object` | 否 | `{}` | 模型扩展选项，如 `{"x_vector_only_mode": false}` |

### 响应头（HTTP 200 · `audio/wav`）

- `X-AudioCPP-Wall-Ms`：服务端推理耗时（毫秒）
- `X-AudioCPP-Audio-Duration-Ms`：生成音频时长（毫秒）
- `X-AudioCPP-RTF`：实时率（Wall Time / Audio Duration）

---

## 调用示例

### 1. cURL（内置音色快速克隆）

```bash
curl -X POST http://127.0.0.1:8099/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-tts",
    "input": "你好，欢迎使用千问语音极速克隆服务。",
    "voice": "Meilin_zh-energetic_F_1",
    "language": "Chinese",
    "response_format": "wav"
  }' \
  --output output.wav
```

### 2. cURL（自定义 Base64 WAV + ICL 韵律克隆）

```bash
REF_B64=$(base64 -w 0 ref.wav)
curl -X POST http://127.0.0.1:8099/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"qwen3-tts\",
    \"input\": \"这是一段使用自定义参考音频克隆的语音。\",
    \"voice_ref\": { \"type\": \"base64\", \"data\": \"${REF_B64}\" },
    \"reference_text\": \"这里填写参考音频对应的原文。\",
    \"options\": { \"x_vector_only_mode\": false }
  }" \
  --output cloned.wav
```

### 3. Python（OpenAI SDK 兼容调用）

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8099/v1", api_key="not-needed")
with client.audio.speech.with_streaming_response.create(
    model="qwen3-tts",
    voice="Meilin_zh-energetic_F_1",
    input="你好，这是通过 OpenAI Python SDK 调用的结果。",
    response_format="wav",
) as resp:
    resp.stream_to_file("out.wav")
```

### 4. Python（`requests` + 自定义参考音频）

```python
import base64
import requests

with open("ref.wav", "rb") as f:
    ref_b64 = base64.b64encode(f.read()).decode("ascii")

r = requests.post(
    "http://127.0.0.1:8099/v1/audio/speech",
    json={
        "model": "qwen3-tts",
        "input": "你好，欢迎使用千问语音极速克隆服务。",
        "voice_ref": {"type": "base64", "data": ref_b64},
        "language": "Chinese",
    },
    timeout=120,
)
r.raise_for_status()
with open("out.wav", "wb") as f:
    f.write(r.content)
print("RTF:", r.headers.get("X-AudioCPP-RTF"))
```

---

## 错误码说明

| HTTP 状态码 | 说明 |
|---|---|
| `400` | JSON 格式错误、缺少必填字段、参数非法或内联 Base64 音频超过 5 MiB |
| `500` | 未传 `voice` / `voice_ref`（`Qwen3 base TTS requires voice clone reference audio`）或推理失败 |
| `503` | 服务空闲卸载后正在重新加载模型，或当前并发繁忙，稍后重试即可 |
