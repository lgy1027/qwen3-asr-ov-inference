"""Qwen3-ASR OpenVINO CPU server with an OpenAI transcription-compatible endpoint.

OpenAI-compatible subset:
  POST /v1/audio/transcriptions (multipart file; response_format=json|text)
  GET  /v1/models

Optional OpenAI fields default to automatic language detection, empty prompt,
zero temperature, non-streaming, and JSON output. Unsupported non-default
features return an OpenAI-shaped error instead of being silently fabricated.
Legacy /asr and /transcribe routes retain the server's previous JSON contract.
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import sys
import threading
import time
import warnings
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from engine6 import Engine6  # noqa: E402

MODEL_PATH = os.environ.get("ASR_MODEL", "/app/models")
MODEL_ID = os.environ.get("ASR_MODEL_ID", "qwen3-asr-0.6b-ov")
PORT = int(os.environ.get("ASR_PORT", "18104"))
THREADS = int(os.environ.get("ASR_THREADS", "4"))
ENC_THREADS = int(os.environ.get("ASR_ENC_THREADS", "8"))
MAX_CONC = int(os.environ.get("ASR_MAX_CONC", "4"))
QUEUE_TIMEOUT = float(os.environ.get("ASR_QUEUE_TIMEOUT", "0"))
SEG = float(os.environ.get("ASR_SEG", "25"))
MAX_BATCH = int(os.environ.get("ASR_MAX_BATCH", "4"))
MAXLEN = float(os.environ.get("ASR_MAX_AUDIO_S", "300"))
MAX_BODY = 80 * 1024 * 1024
NATIVE_MAX_BODY = 5_200_000
NATIVE_MAX_SECONDS = 120
NATIVE_BACKEND = "qwen3-asr-0.6b-openvino-decoder-int8"
FFMPEG_TIMEOUT = float(os.environ.get("ASR_FFMPEG_TIMEOUT", "120"))

print(f"[ov-asr] loading {MODEL_PATH} ...", flush=True)
t0 = time.time()
ENG = Engine6(threads=THREADS, max_batch=MAX_BATCH, enc_threads=ENC_THREADS)
print(f"[ov-asr] loaded in {time.time() - t0:.1f}s", flush=True)

SLOTS = threading.BoundedSemaphore(MAX_CONC)
EXEC = threading.Lock()
WAITING = 0
WAITING_LOCK = threading.Lock()


def parse_multipart(body, content_type):
    """Parse multipart/form-data using the standard library, without temp files."""
    headers = (
        f"Content-Type: {content_type}\r\n"
        "MIME-Version: 1.0\r\n\r\n"
    ).encode("latin-1", "replace")
    message = BytesParser(policy=email_policy).parsebytes(headers + body)
    if message.get_content_type() != "multipart/form-data" or not message.is_multipart():
        raise ValueError("Content-Type must be multipart/form-data")

    fields = {}
    audio = None
    filename = None
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if name == "file":
            if audio is not None:
                raise ValueError("Only one file field is supported")
            audio = payload
            filename = part.get_filename()
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace").strip()
    return fields, audio, filename


def decode_audio(raw, filename=None):
    """Decode uploaded audio; use a seekable temp file for FFmpeg container inputs."""
    try:
        x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    except Exception as direct_error:
        if not shutil.which("ffmpeg"):
            raise ValueError("audio format is not decodable (ffmpeg is unavailable)") from direct_error
        ext = os.path.splitext(os.path.basename(filename or ""))[1].lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,8}", ext):
            ext = ".audio"
        fd, temp_path = tempfile.mkstemp(prefix="asr-audio-", suffix=ext)
        try:
            with os.fdopen(fd, "wb") as temp_file:
                temp_file.write(raw)
            cmd = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", temp_path, "-t", str(MAXLEN + 1), "-vn", "-ac", "1",
                "-ar", "16000", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
            ]
            try:
                converted = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    timeout=FFMPEG_TIMEOUT, check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError("audio decoding timed out") from exc
            if converted.returncode != 0 or not converted.stdout:
                detail = converted.stderr.decode("utf-8", "replace")[-500:]
                raise ValueError("audio decode failed" + (f": {detail}" if detail else ""))
            if len(converted.stdout) % 2:
                raise ValueError("decoded PCM has invalid byte length")
            x = np.frombuffer(converted.stdout, dtype="<i2").astype(np.float32) / 32768.0
            sr = 16000
        finally:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass

    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        import engine6
        x = engine6.to16k(x, sr)
    if len(x) == 0:
        raise ValueError("audio contains no samples")
    duration = len(x) / 16000.0
    if duration > MAXLEN:
        raise OverflowError("audio too long")
    return x, duration


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send_bytes(self, code, data, content_type, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(data)

    def _send(self, code, obj, headers=None):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, data, "application/json; charset=utf-8", headers)

    def _openai_error(self, status, message, param=None, code=None, error_type=None):
        if error_type is None:
            error_type = "rate_limit_error" if status == 429 else (
                "server_error" if status >= 500 else "invalid_request_error"
            )
        return self._send(status, {"error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }})

    def _native_error(self, status, detail):
        # Match FastAPI's HTTPException response shape used by native agi-asr.
        return self._send(status, {"detail": detail})

    def _request_body(self, is_openai, body, content_type):
        if content_type.lower().startswith("multipart/form-data"):
            return parse_multipart(body, content_type)

        # Keep the old JSON/base64 request usable on the OpenAI route as an
        # extension. file_path remains restricted to legacy endpoints.
        if "application/json" in content_type.lower():
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception as exc:
                raise ValueError("request body is not valid JSON") from exc
            fields = {k: str(v) for k, v in payload.items()
                      if k in ("model", "response_format", "language", "prompt", "stream",
                               "temperature", "segment_sec") and v is not None}
            audio_b64 = payload.get("audio_base64")
            if audio_b64:
                try:
                    audio = base64.b64decode(audio_b64, validate=True)
                except Exception as exc:
                    raise ValueError("audio_base64 is invalid") from exc
                return fields, audio, None
            file_path = payload.get("file_path")
            if not is_openai and file_path:
                with open(file_path, "rb") as f:
                    return fields, f.read(), os.path.basename(file_path)
            raise ValueError("missing file field")

        raise ValueError("Content-Type must be multipart/form-data")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/health", "/healthz"):
            with WAITING_LOCK:
                waiting = WAITING
            return self._send(200, {
                "status": "ok", "backend": "openvino", "model": MODEL_ID,
                "seg": SEG, "max_batch": MAX_BATCH, "max_conc": MAX_CONC,
                "queue_waiting": waiting, "queue_timeout": QUEUE_TIMEOUT,
            })
        if path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{
                "id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local",
            }]})
        if path.startswith("/v1/"):
            return self._openai_error(404, "not found", code="not_found")
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        is_openai = path == "/v1/audio/transcriptions"
        is_native_pcm = path == "/v1/asr"
        is_legacy = path in ("/asr", "/transcribe")
        if not is_openai and not is_native_pcm and not is_legacy:
            if path.startswith("/v1/"):
                return self._openai_error(404, "not found", code="not_found")
            return self._send(404, {"error": "not found"})

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        max_body = NATIVE_MAX_BODY if is_native_pcm else MAX_BODY
        if length <= 0:
            if is_openai:
                return self._openai_error(400, "request body is empty", param="file", code="empty_body")
            if is_native_pcm:
                return self._native_error(400, "Invalid JSON")
            return self._send(400, {"error": "request body is empty"})
        if length > max_body:
            if is_openai:
                return self._openai_error(413, "audio file exceeds the 80 MiB upload limit",
                                          param="file", code="file_too_large")
            if is_native_pcm:
                return self._native_error(413, "Input exceeds local service capacity")
            return self._send(413, {"error": "audio file exceeds the 80 MiB upload limit"})

        body = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        fields, raw, filename = {}, None, None
        native_request_id, native_deadline, native_started = None, None, None
        segment_sec = SEG

        if is_native_pcm:
            if "application/json" not in content_type.lower():
                return self._native_error(400, "Expected application/json")
            try:
                payload = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._native_error(400, "Invalid JSON")
            if not isinstance(payload, dict):
                return self._native_error(400, "Expected an object")

            native_request_id = payload.get("request_id")
            if not isinstance(native_request_id, str) or not re.fullmatch(r"[0-9a-f]{32}", native_request_id):
                return self._native_error(400, "Expected a request identity")
            pcm_b64 = payload.get("pcm_base64")
            if not isinstance(pcm_b64, str):
                return self._native_error(400, "Invalid PCM data")
            try:
                pcm = base64.b64decode(pcm_b64, validate=True)
            except (ValueError, TypeError):
                return self._native_error(400, "Invalid PCM data")
            if (type(payload.get("sample_rate")) is not int or payload.get("sample_rate") != 16000
                    or type(payload.get("channels")) is not int or payload.get("channels") != 1
                    or type(payload.get("sample_width")) is not int or payload.get("sample_width") != 2):
                return self._native_error(400, "Expected 16kHz mono PCM16")
            if not 400 < len(pcm) <= 16000 * 2 * NATIVE_MAX_SECONDS or len(pcm) % 2:
                return self._native_error(400, "Audio duration must exceed 12.5ms and be at most 120s")
            context = payload.get("context", "")
            if not isinstance(context, str) or len(context) > 4096:
                return self._native_error(400, "Invalid transcription options")
            if context.strip():
                return self._native_error(400, "Non-empty context is not supported by the Docker engine")
            language = payload.get("language", "")
            if not isinstance(language, str):
                return self._native_error(400, "Invalid transcription options")
            if language.strip().lower() not in ("", "auto"):
                return self._native_error(400, "Language hints are not supported; omit language for automatic detection")
            native_deadline = payload.get("deadline_seconds", 30)
            if type(native_deadline) is not int or not 1 <= native_deadline <= 45:
                return self._native_error(400, "Invalid ASR deadline")
            x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            duration = len(x) / 16000.0
            native_started = time.perf_counter()
        else:
            try:
                fields, raw, filename = self._request_body(is_openai, body, content_type)
                if not raw:
                    raise ValueError("missing file field")
            except Exception as exc:
                if is_openai:
                    return self._openai_error(400, str(exc), param="file", code="invalid_file")
                return self._send(400, {"error": str(exc)})

            if not is_openai and fields.get("segment_sec"):
                try:
                    segment_sec = float(fields["segment_sec"])
                    if segment_sec <= 0:
                        raise ValueError
                except ValueError:
                    return self._send(400, {"error": "segment_sec must be positive"})

            response_format = fields.get("response_format", "json").strip().lower() or "json"
            if is_openai:
                requested_model = fields.get("model", "").strip() or MODEL_ID
                if requested_model != MODEL_ID:
                    return self._openai_error(404, f"model '{requested_model}' not found",
                                              param="model", code="model_not_found")
                if response_format not in ("json", "text"):
                    return self._openai_error(
                        400,
                        "this Qwen ASR model supports response_format=json or text; "
                        "timestamped and diarized formats are unavailable",
                        param="response_format", code="unsupported_value",
                    )
                if fields.get("language", "").strip():
                    return self._openai_error(
                        400, "language hints are not supported; omit language for automatic detection",
                        param="language", code="unsupported_value",
                    )
                if fields.get("prompt", "").strip():
                    return self._openai_error(400, "prompt is not supported by this model",
                                              param="prompt", code="unsupported_value")
                if fields.get("temperature", "").strip():
                    try:
                        temperature = float(fields["temperature"])
                    except ValueError:
                        temperature = -1
                    if temperature != 0:
                        return self._openai_error(400, "only temperature=0 is supported",
                                                  param="temperature", code="unsupported_value")
                if fields.get("stream", "").strip().lower() in ("true", "1", "yes"):
                    return self._openai_error(400, "streaming is not supported by this model",
                                              param="stream", code="unsupported_value")
                unsupported_fields = {
                    "languages[]": "language lists",
                    "keywords[]": "keywords",
                    "chunking_strategy": "VAD chunking",
                    "include[]": "log probabilities",
                    "known_speaker_names[]": "speaker diarization",
                    "known_speaker_references[]": "speaker diarization",
                    "timestamp_granularities[]": "word or segment timestamps",
                }
                for field, feature in unsupported_fields.items():
                    if fields.get(field, "").strip():
                        return self._openai_error(400, f"{feature} are not supported by this model",
                                                  param=field, code="unsupported_value")

            try:
                x, duration = decode_audio(raw, filename)
            except OverflowError as exc:
                if is_openai:
                    return self._openai_error(413, str(exc), param="file", code="audio_too_long")
                return self._send(413, {"error": str(exc)})
            except Exception as exc:
                if is_openai:
                    return self._openai_error(400, str(exc), param="file", code="invalid_file")
                return self._send(400, {"error": "decode failed: %s" % exc})

        if not SLOTS.acquire(blocking=False):
            if is_openai:
                return self._openai_error(429, "ASR is busy; retry the request", code="concurrency_limit")
            if is_native_pcm:
                return self._native_error(429, "Local speech service is busy")
            return self._send(429, {"error": "busy, retry later"})

        started = native_started if is_native_pcm else time.perf_counter()
        with WAITING_LOCK:
            global WAITING
            WAITING += 1
        locked = False
        try:
            if is_native_pcm:
                remaining = native_deadline - (time.perf_counter() - native_started)
                if remaining <= 0:
                    return self._native_error(409, "Request deadline exceeded")
                locked = EXEC.acquire(timeout=remaining)
                if not locked:
                    return self._native_error(409, "Request deadline exceeded")
            elif QUEUE_TIMEOUT > 0:
                locked = EXEC.acquire(timeout=QUEUE_TIMEOUT)
                if not locked:
                    if is_openai:
                        return self._openai_error(429, "ASR queue timeout; retry the request", code="queue_timeout")
                    return self._send(409, {"error": "queue deadline exceeded"})
            else:
                EXEC.acquire()
                locked = True

            result = ENG.run(seg_sec=segment_sec, audio=x)
            elapsed = time.perf_counter() - started
            if is_native_pcm:
                if elapsed > native_deadline:
                    return self._native_error(409, "Request deadline exceeded")
                return self._send(200, {
                    "request_id": native_request_id,
                    "text": result["text"],
                    "seconds": elapsed,
                    "backend": NATIVE_BACKEND,
                })

            headers = {
                "X-ASR-Model": MODEL_ID,
                "X-ASR-Duration": f"{duration:.3f}",
                "X-ASR-Elapsed": f"{elapsed:.6f}",
                "X-ASR-RTF": f"{elapsed / max(duration, 1e-6):.6f}",
            }
            if is_openai:
                if response_format == "text":
                    return self._send_bytes(200, result["text"].encode("utf-8"),
                                            "text/plain; charset=utf-8", headers)
                return self._send(200, {"text": result["text"]}, headers)
            return self._send(200, {
                "text": result["text"], "duration": round(duration, 2),
                "elapsed": round(elapsed, 2),
                "rtf": round(elapsed / max(duration, 1e-6), 3),
                "model": os.path.basename(MODEL_PATH),
            })
        except Exception as exc:
            if is_openai:
                return self._openai_error(500, "ASR inference failed", code="server_error",
                                          error_type="server_error")
            if is_native_pcm:
                return self._native_error(503, "Local ASR failed; no cloud fallback")
            return self._send(500, {"error": str(exc)})
        finally:
            with WAITING_LOCK:
                if WAITING > 0:
                    WAITING -= 1
            if locked:
                EXEC.release()
            SLOTS.release()


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)
    print(f"[ov-asr] listening :{PORT} conc={MAX_CONC} threads={THREADS} "
          f"enc={ENC_THREADS} seg={SEG} batch={MAX_BATCH}", flush=True)
    srv.serve_forever()