# Docker ASR 接口文档

**服务地址：** `http://localhost:18104`  
**镜像：** `qwen3-asr-ov:agi-compat`  
**接口类型：** OpenAI Audio Transcriptions 的常用子集。当前服务只有一个固定的 Qwen ASR 模型。

## 1. 转写接口

```text
POST /v1/audio/transcriptions
Content-Type: multipart/form-data
```

### 请求参数

| 字段 | 类型 | 必传 | 默认值 | 行为 |
|---|---|---:|---|---|
| `file` | 文件 | 是 | — | 音频文件。服务先尝试 libsndfile；失败后写入带原扩展名的 seekable 临时文件，再交给 FFmpeg，以支持 MP4/M4A 等需要 seek 的容器。上传上限 80 MiB，时长上限 300 秒。 |
| `model` | 字符串 | 否（本地服务允许省略） | `qwen3-asr-0.6b-ov` | 省略时使用默认模型；显式传入时必须与 `/v1/models` 公布的 ID 完全一致，其他值返回 404 `model_not_found`。 |
| `response_format` | 字符串 | 否 | `json` | 支持 `json`、`text`。其它格式会返回 400。 |
| `language` | 字符串 | 否 | 自动检测 | 当前引擎仅自动检测；显式传入语言会返回 400。 |
| `prompt` | 字符串 | 否 | 空 | 非空提示词暂不支持，会返回 400。 |
| `temperature` | 数值 | 否 | `0` | 仅支持 `0`；非零值返回 400。 |
| `stream` | 布尔值 | 否 | `false` | 不支持流式；传 `true` 返回 400。 |

**调用方只需准备 `file` 和 `model`；本服务也允许省略 `model`，使用默认 Qwen 模型。** `Content-Type` 的 multipart boundary 应由 HTTP 客户端自动生成，不要手动写死。

### cURL 示例

```bash
curl -X POST 'http://localhost:18104/v1/audio/transcriptions' \
  -F 'file=@sample.wav' \
  -F 'model=qwen3-asr-0.6b-ov'
```

默认响应：

```json
{"text":"识别出的文本"}
```

请求纯文本格式：

```bash
curl -X POST 'http://localhost:18104/v1/audio/transcriptions' \
  -F 'file=@sample.wav' \
  -F 'model=qwen3-asr-0.6b-ov' \
  -F 'response_format=text'
```

该请求返回原始文本，响应头为 `Content-Type: text/plain; charset=utf-8`。

### 成功响应字段

| 位置 | 字段 | 类型 | 说明 |
|---|---|---|---|
| JSON body | `text` | 字符串 | 识别文本。当前 JSON body 只返回此字段。 |
| HTTP header | `X-ASR-Model` | 字符串 | 实际服务模型 ID。 |
| HTTP header | `X-ASR-Duration` | 数值字符串 | 输入音频时长，单位秒。 |
| HTTP header | `X-ASR-Elapsed` | 数值字符串 | 服务端处理耗时，单位秒，包含服务内部排队等待。 |
| HTTP header | `X-ASR-RTF` | 数值字符串 | 服务端耗时 / 音频时长。 |

`response_format=text` 时 body 是纯文本，仍会返回上述 `X-ASR-*` 诊断头。

## 2. 裸机兼容 PCM 接口

此路由用于把现有调用从裸机 `agi-asr` 切到 Docker ASR；它是自定义接口，不是 OpenAI 标准转写路由。

```text
POST /v1/asr
Content-Type: application/json
```

| 字段 | 类型 | 必传 | 默认值 / 约束 |
|---|---|---:|---|
| `request_id` | 字符串 | 是 | 32 位小写十六进制字符；建议用 `uuid.uuid4().hex` 生成。 |
| `pcm_base64` | 字符串 | 是 | 原始 PCM16 little-endian 音频采样的 Base64，不能带 WAV 文件头。 |
| `sample_rate` | 整数 | 是 | 必须为 `16000`。 |
| `channels` | 整数 | 是 | 必须为 `1`。 |
| `sample_width` | 整数 | 是 | 必须为 `2` 字节。 |
| `context` | 字符串 | 否 | 默认空；Docker 引擎暂不支持非空 context。 |
| `language` | 字符串 | 否 | 默认自动识别；只接受空字符串或 `auto`。 |
| `deadline_seconds` | 整数 | 否 | 默认 `30`，范围 `1–45`。用于限制排队/请求耗时；Docker 推理本身不能中途取消，若推理超过期限，会在推理结束后返回 409。 |

解码后 PCM 长度必须大于 400 字节、为偶数字节，且不超过 120 秒（3,840,000 字节）；JSON 请求体上限约 5.2 MB。

```json
{
  "request_id": "0123456789abcdef0123456789abcdef",
  "pcm_base64": "<raw PCM16 Base64，不含 WAV 头>",
  "sample_rate": 16000,
  "channels": 1,
  "sample_width": 2,
  "context": "",
  "language": "",
  "deadline_seconds": 30
}
```

### Python 示例（从 WAV 取出裸 PCM）

```python
import base64
import json
import uuid
import wave
from urllib.request import Request, urlopen

with wave.open("sample-16k-mono-pcm16.wav", "rb") as wav:
    assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
    pcm = wav.readframes(wav.getnframes())  # 只取采样数据，不含 WAV 文件头

payload = {
    "request_id": uuid.uuid4().hex,
    "pcm_base64": base64.b64encode(pcm).decode("ascii"),
    "sample_rate": 16000,
    "channels": 1,
    "sample_width": 2,
    "context": "",
    "language": "",
    "deadline_seconds": 30,
}
request = Request(
    "http://localhost:18104/v1/asr",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request, timeout=60) as response:
    result = json.loads(response.read().decode("utf-8"))
    print(result["text"])
```

成功响应与裸机接口字段对齐：

```json
{
  "request_id": "0123456789abcdef0123456789abcdef",
  "text": "识别出的文本",
  "seconds": 1.23,
  "backend": "qwen3-asr-0.6b-openvino-decoder-int8"
}
```

错误响应使用 FastAPI 兼容的 `{"detail":"..."}` 结构；常见状态码为 400（参数/PCM 错误）、409（deadline 超时）、429（忙）、503（推理失败）。当前 Docker 没有实现裸机的 `POST /v1/cancel`；Engine6 正在推理时无法被 request_id 中断，deadline 超时可能要等推理结束后才返回 409。

## 3. 模型列表

```text
GET /v1/models
```

当前返回：

```json
{
  "object": "list",
  "data": [
    {"id":"qwen3-asr-0.6b-ov","object":"model","created":0,"owned_by":"local"}
  ]
}
```

## 4. 错误响应

OpenAI 路由的错误统一为嵌套 JSON：

```json
{
  "error": {
    "message": "this Qwen ASR model supports response_format=json or text",
    "type": "invalid_request_error",
    "param": "response_format",
    "code": "unsupported_value"
  }
}
```

| HTTP 状态 | `error.type` | 常见 `code` | 说明 |
|---:|---|---|---|
| 400 | `invalid_request_error` | `empty_body`、`invalid_file`、`unsupported_value` | 请求字段缺失、音频解码失败或请求了当前不支持的选项。 |
| 404 | `invalid_request_error` | `not_found`、`model_not_found` | 路由不存在，或请求的模型 ID 不受支持。 |
| 413 | `invalid_request_error` | `file_too_large`、`audio_too_long` | 文件超过 80 MiB 或音频超过 300 秒。 |
| 429 | `rate_limit_error` | `concurrency_limit`、`queue_timeout` | 并发槽位已满或排队超时；可稍后重试。 |
| 500 | `server_error` | `server_error` | ASR 推理内部错误。 |

## 5. 当前支持范围与注意事项

- 本机服务不要求 API token；客户端如果固定发送 `Authorization: Bearer ...`，服务会忽略该头。
- `verbose_json`、`srt`、`vtt`、说话人分离、时间戳、VAD 分块、logprobs、显式语言提示、非空 prompt、非零 temperature、`stream=true` 当前不支持；请求会明确报错，不返回伪造的时间戳或置信度。
- Qwen3-ASR 时间戳需要额外加载并集成 `Qwen3-ForcedAligner-0.6B`；当前镜像没有该对齐组件。参考 [Qwen3-ASR 官方说明](https://github.com/QwenLM/Qwen3-ASR)。
- 本地服务在 OpenAI 路由上允许省略 `model` 并回退到 Qwen 默认模型；显式传值时严格校验。使用 OpenAI SDK 时仍建议传 `/v1/models` 返回的 `qwen3-asr-0.6b-ov`。参考 [OpenAI 转写接口文档](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create)。
- 旧的 `POST /asr`、`POST /transcribe` 仍保留自定义 JSON/Base64 请求格式；它们不是 OpenAI 标准路由。
- `/health` 是额外的本地健康检查接口，不属于 Audio Transcriptions API。
