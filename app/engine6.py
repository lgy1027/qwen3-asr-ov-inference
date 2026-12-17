"""engine6.py — 生产用 ASR 推理引擎（OpenVINO 有状态解码 + 批量 prefill/解码）。

最终选型（均由 30 条标注集 CER 与端到端实测确定）
------------------------------------------------
* 图：**单张** `dec_v9_i8_emb`（int8 权重 + f32 激活），prefill 与 decode 共用。
  单图 = 单份 KV/workspace，常驻内存最小；实测动态 batch 下 prefill 0.9s、decode
  18ms/步（B=1）/ 8.6ms/序列（B=3），与专门特化的图相比不劣。
* 激活量化（W8A8 / W8A8f）**不能**用于解码：会把日/韩识别退化成中韩混写、
  甚至数字复读（ko4 单条 CER 1331%），全量 CER 15.7-15.8% 劣于生产 14.69%。
  i8_emb 全量 CER **12.27%**，优于生产基线 14.69%。
* 动态 batch 而不是按 batch 编译多图：实测动态 batch 的逐步耗时甚至更低
  （B=1 13.6 vs 静态 13.9ms），而每张编译图首次推理会永久吃掉约 0.95GB
  workspace（销毁也不归还），所以"图的数量"就是内存峰值的主因。
* 批量 prefill + 锁步解码：多段按 Lmax 右填充、用 attention_mask 屏蔽填充区。
  decode 吞吐从 18ms/步（单序列）降到 8.6ms/序列（B=3）。
* 编解码内存：max_batch=4 时峰值约 2.5GB（容器限 4GiB=4.29GB，余量充足）。
  实测交替 A/B：B=4 的 a300 为 28.9s，B=3 为 31.1s（1.08x）；B=5/6 反而更慢。
  B=4 把 16 段分成 4 批（B=3 要 6 批），锁步空转更少。

模块自包含：不 import asr_server / asr_engine / fastpipe2。后者在模块级构造生产
Engine（610MB decoder + 一份重复 encoder + conv），一次 import 就白吃约 1.5GB。
"""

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

# 容器版：所有资源相对 /app（可用 ASR_BASE 覆盖），无硬编码宿主路径、无 safetensors 依赖
BASE = os.environ.get("ASR_BASE", os.path.dirname(os.path.abspath(__file__)))
MD = os.environ.get("ASR_MODELS", f"{BASE}/models")
ROOT = MD
# 实测选型：prefill 与 decode 共用 dec_v9_i8_emb（int8 权重 + f32 激活）。
# 30 条标注集全量 CER / 25s 段 prefill（均在填充 bug 修复后重测）：
#   i8_emb 单图  **9.37%**  1126ms  ← 采用
#   w8a8   + i8_emb  12.90%   498ms
#   w8a8f  + i8_emb  13.06%   658ms
# 注意：W8A8 系（激活也量化）会把日/韩识别退化成混写字或复读数字，不可用于解码。
PF_XML = DEC_XML = f"{ROOT}/dec_v9_i8_emb/openvino_model.xml"
CONV_XML = f"{ROOT}/conv_c23m/m.xml"
# embedding 表已预提取为 npy（原 2.0GB safetensors 只用来读这一张表）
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
    # 关自旋：否则 encoder 之后第一个 OV 推理会多花约 270ms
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
        # 编码器与 OV 图不并发，可吃更多线程：25s 段 505ms(4线程) → 440ms(6) → 425ms(8)
        self.enc = ort_session(f"{MD}/encoder.int8.onnx", enc_threads or threads)
        idmap = None
        try:
            idmap = {int(k): v for k, v in json.load(open(f"{MD}/idmap.json")).items()}
        except FileNotFoundError:
            pass
        self.tok = TokLite(f"{MD}/tokenizer", idmap)
        # 容器版：直接读预提取的 fp32 npy，去掉 safetensors 依赖与 2GB 原文件
        self.tab = np.load(EMBED_NPY)
        self._g = {}          # IR 路径 -> (cm, req, core)；同 IR 只编一张图
        self.max_batch = max_batch
        self.pf_xml, self.dec_xml = pf_xml, dec_xml
        # 仅用于对照实验：True 时即使同一份 IR 也各编一张图（旧行为，多花约 0.97GB）
        self.split_graph = split_graph
        self.warmup()

    # ---------- 图管理 ----------
    def _build(self, xml):
        """一张图服务所有 batch。

        实测（本机 OV 2026.4）：动态 batch 的逐步耗时 **不劣于** 静态特化
        （B=1 13.6 vs 13.9ms，B=4 每序列 6.0ms），所以不需要按 batch 编译多张图。
        这一点很关键——每张编译图在首次推理时会固定吃掉约 0.95GB workspace，
        且销毁后不归还 OS，图的数量直接决定常驻内存。
        """
        c = ov.Core()
        m = c.read_model(xml)
        m.reshape({"inputs_embeds": ov.PartialShape([-1, -1, 1024]),
                   "input_ids": ov.PartialShape([-1, -1])})
        cm = c.compile_model(m, "CPU", self.cfg)
        return cm, cm.create_infer_request(), c

    def graph(self, kind):
        """按 **IR 路径** 缓存，而不是按用途。

        pf_xml 与 dec_xml 指向同一份 IR 时（当前默认配置就是），两者共用同一张编译图。
        这不只是省一次编译：实测每张图首次推理会一次性下沉约 0.97GB 权重副本
        （IR 500MB → 约 2×，与序列长度无关，见 /tmp/mem_kv.py），
        同构图各编一次就是白烧 0.97GB 常驻内存。
        """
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

    # ---------- encoder ----------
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
            e = self.tab[np.array(self.tok.prompt(A), dtype=np.int64)]   # 花式索引已拷贝
            e[NPRE:NPRE + A] = af[0]
            embs.append(e)
            Ls.append(len(e))
            enc_t.append(tc)
        Lmax = max(Ls)

        # ---- 批量 prefill（W8A8，数值可信）----
        # **左填充**：lm_head 只算末位（Gather axis=1 取 -1，prefill 提速约 113ms），
        # 所以批内每条序列的末位必须都是它自己的真实末位。右填充会让短段的末位落在
        # 填充区，取到的 logits 无意义，首 token 常直接是停止符，整段不输出。
        # 左填充下 padding 在 [0, Lmax-Ls)，末位天然对齐，且不必放弃末位切片。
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

        # ---- KV：同图时状态本来就在 req 里，无需搬运 ----
        dc_cm, dc_req = self.graph("dec")
        if dc_req is not pf_req:
            # 只有 prefill/decode 用不同 IR 时才需要交接（同批次同形状，直接赋值）
            dc_req.reset_state()
            dst = {s.name: s for s in dc_req.query_state()}
            for st in pf_req.query_state():
                dst[st.name].state = st.state
        out0 = dc_cm.output(0)

        # ---- 锁步解码 ----
        tab, stop = self.tab, self.tok.stop
        seqs = [[t] for t in cur]
        alive = [t not in stop for t in cur]
        # 位置必须与 KV 的实际槽位对齐：prefill 后 state 的长度是 Lmax（短段在
        # [Ls, Lmax) 有右填充），所以续解的 position 应从 Lmax 起算，而不是各自的 Ls。
        # 用 Ls 时批内等长才碰巧正确；qiqiu1（51s→3 段不等长）实测 B=1/CER 18.9%、
        # B=2/45.1%、B=3/53.9%，就是这里错位造成的。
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
        # 曾试过"单段且偏长时再切一半并行解码"：a25 从 3.26s 降到 2.96s，
        # 但真实录音样本 CER 从 12.27% 恶化到 21.59%（en_real 41%），因为切点落在
        # 语义中间会丢上下文。**不要**为了时延做这个切分。
        t0 = time.perf_counter()
        # 按长度分桶再共批：真实录音常是"若干等长段 + 末尾一小段"，顺序切会让
        # 短段与长段同批，Lmax 被长段拉长、短段整段右填充 —— 实测（30 条标注集）
        # 这会让 zh_real 的 CER 从 25.60%(B=2) 升到 29.23%(B=3)。
        # 排序后同批长度接近，批内 Lmax≈Ls，数值上回到接近单条的路径。
        order = sorted(range(len(segs)), key=lambda i: -len(segs[i]))
        got, t_enc, t_pf, t_dec, nsteps = {}, 0.0, 0.0, 0.0, 0
        for i in range(0, len(order), B):
            idx = order[i:i + B]
            out, pf, dt, ns, enc_t = self.group([segs[j] for j in idx])
            # 每批解码结束后立刻把已释放的堆还给 OS（中位 12ms，相对每段秒级可忽略）。
            # OV 内存池 + numpy 临时数组（emb/mask/logits）在 batch 间反复申请释放，
            # glibc 默认攒着不归还，导致峰值随段数一路涨。实测 8 段真实音频：
            # 峰值 HWM 3078MB->2751MB(-327MB)，稳态 2918MB->2479MB，延迟不变。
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
