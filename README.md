# Qwen3-ASR OpenVINO 推理服务

本服务专门针对 Qwen3-ASR-0.6B 的 CPU 推理进行了优化，使用 ONNX INT8 编码器和 OpenVINO INT8 权重解码图。推理引擎针对该模型的词表映射、嵌入表和有状态解码设计。

## 模型

从 [ModelScope 模型仓库](https://modelscope.cn/models/liguoyu3564/qwen3-asr-ov-int8) 下载模型。模型许可与来源见该仓库的 LICENSE、MODIFICATIONS 和 PROVENANCE 文件。模型文件无需提交到 GitHub。

## 部署

先将模型下载到当前目录的 models 文件夹。需要 Python 和 ModelScope SDK。

~~~python
from modelscope import snapshot_download
snapshot_download(
    "liguoyu3564/qwen3-asr-ov-int8",
    revision="master",
    local_dir="models",
)
~~~

下载后请按 models/SHA256SUMS.txt 核对模型文件，确认文件完整。

随后执行

~~~bash
docker compose up -d --build
docker compose ps
curl http://localhost:18104/health
~~~

Compose 将 models 目录只读挂载到容器。当前版本需提前下载模型。

## 接口

- POST /v1/audio/transcriptions 使用 multipart 文件上传，支持 json 和 text。
- GET /v1/models 和 GET /health 用于查询模型与健康状态。

请求示例

~~~bash
curl http://localhost:18104/v1/audio/transcriptions -F "file=@sample.wav" -F "model=qwen3-asr-0.6b-ov"
~~~

更多参数和限制见 [接口说明](OPENAI_API.md)。

## 优化与适用场景

模型使用 INT8 ONNX 编码器、OpenVINO 解码图和卷积图，解码权重为 INT8，激活为 FP32。引擎使用单张有状态解码图，支持批量预填充和解码，避免重复加载模型图。模型文件经过词表映射和嵌入表提取，来源与数值比对见 ModelScope 仓库。

适用于有 CPU 推理资源的语音转写服务、批量录音转写和语音助手的分段识别。服务接收完整音频片段，当前未提供流式增量转写。实际延迟和准确率取决于音频、并发和硬件。

## 性能测试

测试服务器配备 Intel Core Ultra 5 225H、14 个逻辑 CPU、15 GiB 内存和 8 GiB swap。CPU 0–3 为 P 核，4–11 为 E 核，12–13 为低功耗 E 核。操作系统为 Linux 6.18.18.c1186-trim，Docker Compose 版本为 2.40.3。

使用 Docker OpenAI 转写接口进行测试，语料为 Google FLEURS 普通话、英语、日语、韩语各 50 条，共 200 条。CPU 范围为 0–13，容器内存上限为 4 GiB，并发为 1，每种语言预热一条。测试镜像为 qwen3-asr-ov:openai。

| 指标 | 结果 |
|---|---:|
| 请求成功率 | 100% |
| 平均延迟 | 1,118 ms |
| p50 / p95 / p99 | 1,070 / 1,803 / 1,983 ms |
| 平均 RTF | 0.097 |
| 请求期内存采样峰值 | 1,706 MiB |

RTF 是处理时间与音频时长之比。CER 是字符错误率，WER 是词错误率，数值越低通常越好。上述记录未提供可复核的本版本 CER/WER 汇总，因此不列准确率排名。

## 目录

- app/ 推理引擎和 HTTP 服务
- Dockerfile 和 docker-compose.yml 部署配置
- OPENAI_API.md 接口说明

## 许可证

服务源码使用 [MIT](LICENSE)。模型使用上游 Apache 2.0 许可，见 [模型仓库](https://modelscope.cn/models/liguoyu3564/qwen3-asr-ov-int8)和 [上游许可](licenses/QWEN-APACHE-2.0.txt)。
