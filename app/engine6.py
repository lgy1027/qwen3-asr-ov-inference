"""Qwen3-ASR OpenVINO inference engine."""

import ctypes
import gc
import json
import os
import re
import time

import numpy as np
import onnxruntime as ort
import openvino as ov
import soundfile as sf

BASE = os.environ.get("ASR_BASE", os.path.dirname(os.path.abspath(__file__)))
MD = os.environ.get("ASR_MODELS", f"{BASE}/models")
ROOT = MD
PF_XML = DEC_XML = f"{ROOT}/dec_v9_i8_emb/openvino_model.xml"
CONV_XML = f"{ROOT}/conv_c23m/m.xml"
EMBED_NPY = f"{MD}/embed.npy"
VOCAB = 81234

BASE_PRE = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
BASE_POST = [151670, 151645, 198, 151644, 77091, 198]
NPRE = len(BASE_PRE)

_CORE = None
_LIBC = ctypes.CDLL("libc.so.6")


def trim():
    """把已释放的堆还给 OS：OV 销毁图后 RSS 不会自己降，切换 batch 档位时尤其明显。"""
    try:
        _LIBC.malloc_trim(0)
    except Exception:
        pass


def _core():
    global _CORE
    if _CORE is None:
        _CORE = ov.Core()
    return _CORE


def ort_session(path, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    for k in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
        so.add_session_config_entry(k, "0")
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


_MEL = np.load(f"{BASE}/mel_128.npy")


def to16k(x, sr):
    if sr == 16000:
        return x.astype(np.float32)
    r = sr / 16000.0
    fc = min(0.9, 7200.0 / (sr / 2))
    n = np.arange(63) - 31.0
    h = np.sinc(fc * n) * np.hamming(63)
    h /= h.sum()
    y = np.convolve(x, h, mode="same")
    return np.interp(np.arange(int(len(x) / r)) * r, np.arange(len(y)), y).astype(np.float32)


def split(x, target=15.0, sr=16000):
    L = int(target * sr)
    n = len(x)
    out, i, win = [], 0, int(0.02 * sr)
    while i < n:
        if n - i <= int(L * 1.25):
            out.append(x[i:])
            break
        idx = list(range(i + int(0.65 * L), i + L, win))
        if not idx:
            out.append(x[i:i + L])
            i += L
            continue
        eng = np.array([np.abs(x[j:j + win]).mean() for j in idx])
        j = idx[int(np.argmin(eng))]
        out.append(x[i:j])
        i = j
    return out


def logmel(x, N_FFT=400, HOP=160):
    w = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    nf = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(nf)[:, None]
    mag = np.abs(np.fft.rfft(xp[idx] * w, n=N_FFT, axis=1)) ** 2
    lg = np.log10(np.maximum(_MEL @ mag[:-1].T, 1e-10)).T
    lg = np.maximum(lg, lg.max() - 8.0)
    return ((lg + 4.0) / 4.0).astype(np.float32)


_LANGS = ("English|Chinese|Japanese|Korean|Cantonese|Mandarin|French|German|Spanish|"
          "Russian|Arabic|Portuguese|Italian|Hindi|Thai|Vietnamese|Indonesian|Malay|"
          "Turkish|Dutch|Polish|Ukrainian|Persian|Hebrew|Filipino|Tagalog|Swedish|"
          "Danish|Finnish|Norwegian|Czech|Greek|Hungarian|Romanian|Bulgarian|Croatian|"
          "Slovak|Slovenian|Serbian|Catalan|Galician|Basque|Welsh|Irish|Icelandic|"
          "Latvian|Lithuanian|Estonian|Macedonian|Bosnian|Albanian|Georgian|Armenian|"
          "Azerbaijani|Kazakh|Uzbek|Mongolian|Nepali|Sinhala|Bengali|Tamil|Telugu|"
          "Kannada|Malayalam|Gujarati|Marathi|Punjabi|Urdu|Burmese|Khmer|Lao|Swahili|"
          "Amharic|Somali|Yoruba|Zulu|Afrikaans|Hausa|Igbo|Javanese|Sundanese|Cebuano|"
          "Maori|Samoan|Esperanto|Latin")


def clean(t):
    """去 "language English<asr_text>" 前缀。

    decode 会跳过 special token，<asr_text> 常常已不在串内；此时不能按"任意字母串"切，
    否则 "language EnglishUm,..." 会被贪婪匹配成 EnglishUm，改用语言白名单。
    """
    t = t.strip()
    t = re.sub(r"^language\s+[A-Za-z]+\s*<asr_text>\s*", "", t)
    return re.sub(r"^language\s+(?:%s)" % _LANGS, "", t, flags=re.I).strip()


class TokLite:
    """只用解码方向：不需要 BPE 编码器，省掉 tokenizers 依赖与 merges 解析。"""

    def __init__(self, d, idmap=None):
        id2 = {i: t for t, i in json.load(open(f"{d}/vocab.json")).items()}
        self.added = {}
        for k, v in json.load(open(f"{d}/tokenizer_config.json")).get(
                "added_tokens_decoder", {}).items():
            tid = int(v.get("id", k))
            self.added[v["content"]] = tid
            id2[tid] = v["content"]
        self.id2 = id2
        self.idmap = idmap or {}
        self.stop = {self.added.get("<|im_end|>", -1), self.added.get("<|endoftext|>", -1)}
        self.stop.discard(-1)
        self.apad = self.added["<|audio_pad|>"]
        bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
              + list(range(ord("®"), ord("ÿ") + 1)))
        cs, n = list(bs), 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.bdec = {chr(c): b for b, c in zip(bs, cs)}
        self._bad = set(self.added.values())

    def _m(self, ids):
        return [self.idmap[i] for i in ids] if self.idmap else list(ids)

    def prompt(self, audio_len):
        return self._m(BASE_PRE) + [self.apad] * audio_len + self._m(BASE_POST)

    def decode(self, ids):
        buf = bytearray()
        for i in ids:
            t = self.id2.get(i)
            if t is None or i in self._bad:
                continue
            try:
                buf += bytes(self.bdec[ch] for ch in t)
            except KeyError:
                buf += t.encode()
        return buf.decode("utf-8", errors="replace")


class Engine6:
    def __init__(self, conv_xml=CONV_XML, threads=4, max_batch=4,
                 pf_xml=PF_XML, dec_xml=DEC_XML, enc_threads=8, split_graph=False):
        self.threads = threads
        self.cfg = {"INFERENCE_NUM_THREADS": threads}
        self.conv_cm = _core().compile_model(_core().read_model(conv_xml), "CPU", self.cfg)
        self.conv_req = self.conv_cm.create_infer_request()
        self.enc = ort_session(f"{MD}/encoder.int8.onnx", enc_threads or threads)
        idmap = None
        try:
            idmap = {int(k): v for k, v in json.load(open(f"{MD}/idmap.json")).items()}
        except FileNotFoundError:
            pass
        self.tok = TokLite(f"{MD}/tokenizer", idmap)
        self.tab = np.load(EMBED_NPY)
        self._g = {}
        self.max_batch = max_batch
        self.pf_xml, self.dec_xml = pf_xml, dec_xml
        self.split_graph = split_graph
        self.warmup()

    def _build(self, xml):
        """一张图服务所有 batch。"""
        c = ov.Core()
        m = c.read_model(xml)
        m.reshape({"inputs_embeds": ov.PartialShape([-1, -1, 1024]),
                   "input_ids": ov.PartialShape([-1, -1])})
        cm = c.compile_model(m, "CPU", self.cfg)
        return cm, cm.create_infer_request(), c

    def graph(self, kind):
        """按 **IR 路径** 缓存，而不是按用途。"""
        xml = self.pf_xml if kind == "pf" else self.dec_xml
        key = f"{kind}:{xml}" if self.split_graph else xml
        if key not in self._g:
            self._g[key] = self._build(xml)
        cm, req, _c = self._g[key]
        return cm, req

    def warmup(self):
        """接流量前预热到最大批大小。

        除了省掉图编译（约 1.5s），更重要是把动态 shape 的内存池按 max_batch 一次性
        撑开：池子只增不减，提前撑到目标值可以让峰值在任何请求到来之前就稳定下来。
        """
        s = np.zeros(16000, dtype=np.float32)
        s[1000:2000] = 0.01
        self.group([s] * self.max_batch, max_tok=2)

    def encode(self, x):
        t0 = time.perf_counter()
        f = logmel(x)[None]
        t_mel = time.perf_counter() - t0
        t0 = time.perf_counter()
        c = self.conv_req.infer({"input_features": f})[self.conv_cm.output(0)]
        A = c.shape[1]
        t_conv = time.perf_counter() - t0
        t0 = time.perf_counter()
        af = self.enc.run(None, {"input_features": c,
                                 "feature_attention_mask": np.ones((1, A), np.bool_)})[0]
        return af, A, (t_mel, t_conv, time.perf_counter() - t0)

    def group(self, segs, max_tok=400):
        B = len(segs)
        embs, Ls, enc_t = [], [], []
        for s in segs:
            af, A, tc = self.encode(s)
            e = self.tab[np.array(self.tok.prompt(A), dtype=np.int64)]
            e[NPRE:NPRE + A] = af[0]
            embs.append(e)
            Ls.append(len(e))
            enc_t.append(tc)
        Lmax = max(Ls)

        # Left padding keeps the final prompt token aligned across the batch.
        emb = np.zeros((B, Lmax, 1024), dtype=np.float32)
        mask = np.zeros((B, Lmax), dtype=np.int64)
        posm = np.zeros((B, Lmax), dtype=np.int64)
        for i, (e, L) in enumerate(zip(embs, Ls)):
            emb[i, Lmax - L:] = e
            mask[i, Lmax - L:] = 1
            posm[i, Lmax - L:] = np.arange(L)
        pf_cm, pf_req = self.graph("pf")
        pf_req.reset_state()
        t0 = time.perf_counter()
        r = pf_req.infer({"input_ids": np.zeros((B, Lmax), np.int64), "inputs_embeds": emb,
                          "attention_mask": mask,
                          "position_ids": posm,
                          "beam_idx": np.arange(B, dtype=np.int32)})
        t_pf = time.perf_counter() - t0
        cur = [int(x) for x in np.array(r[pf_cm.output(0)]).reshape(B, -1, VOCAB)[:, -1].argmax(1)]

        dc_cm, dc_req = self.graph("dec")
        # Separate graphs need the prefill state copied into the decode request.
        if dc_req is not pf_req:
            dc_req.reset_state()
            dst = {s.name: s for s in dc_req.query_state()}
            for st in pf_req.query_state():
                dst[st.name].state = st.state
        out0 = dc_cm.output(0)

        tab, stop = self.tab, self.tok.stop
        seqs = [[t] for t in cur]
        alive = [t not in stop for t in cur]
        # KV cache slots include padding, so decoding starts at Lmax.
        pos0 = [Lmax] * B
        steps, step = [], 0
        while any(alive) and step < max_tok:
            e = np.ascontiguousarray(tab[np.array(cur)[:, None]])
            mask = np.concatenate([mask, np.ones((B, 1), dtype=np.int64)], axis=1)
            for i in range(B):
                if not alive[i]:
                    mask[i, -1] = 0
            t0 = time.perf_counter()
            r = dc_req.infer({"input_ids": np.zeros((B, 1), np.int64),
                              "inputs_embeds": e, "attention_mask": mask,
                              "position_ids": np.array([[pos0[i] + step] for i in range(B)],
                                                       dtype=np.int64),
                              "beam_idx": np.arange(B, dtype=np.int32)})
            steps.append((time.perf_counter() - t0) * 1e3)
            a = np.array(r[out0]).reshape(B, -1, VOCAB)[:, -1]
            for i in range(B):
                if not alive[i]:
                    continue
                tk = int(a[i].argmax())
                if tk in stop:
                    alive[i] = False
                else:
                    seqs[i].append(tk)
                    cur[i] = tk
            step += 1
        return ([clean(self.tok.decode(s)) for s in seqs], t_pf,
                sum(steps) / 1000, step, enc_t)

    def run(self, wav="", seg_sec=25.0, path=None, B=None, audio=None):
        """audio 可直接给 16k 单声道 float32 数组（服务侧用），否则从 path 读。"""
        if audio is not None:
            x = np.asarray(audio, dtype=np.float32)
            sr = 16000
        else:
            p = path or wav
            x, sr = sf.read(p, dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
        x = to16k(x, sr)
        segs = split(x, seg_sec, 16000)
        B = B or self.max_batch
        t0 = time.perf_counter()
        # Group similar lengths to reduce padding within each batch.
        order = sorted(range(len(segs)), key=lambda i: -len(segs[i]))
        got, t_enc, t_pf, t_dec, nsteps = {}, 0.0, 0.0, 0.0, 0
        for i in range(0, len(order), B):
            idx = order[i:i + B]
            out, pf, dt, ns, enc_t = self.group([segs[j] for j in idx])
            trim()
            for j, t in zip(idx, out):
                got[j] = t
            t_enc += sum(sum(t) for t in enc_t)
            t_pf += pf
            t_dec += dt
            nsteps += ns
        texts = [got[i] for i in range(len(segs))]
        return dict(wav=wav, dur=len(x) / sr, nseg=len(segs),
                    wall=time.perf_counter() - t0, text="".join(texts),
                    t_enc=t_enc, t_pf=t_pf, t_dec=t_dec, nsteps=nsteps)
