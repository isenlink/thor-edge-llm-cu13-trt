#!/usr/bin/env python3
import base64, concurrent.futures, json, struct, time, urllib.request, zlib

BASE = "http://<board>:8080"

def req_json(path, payload=None, timeout=360):
    url = BASE + path
    req = urllib.request.Request(url) if payload is None else urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return {"status": r.status, "dt": round(time.time() - t0, 3), "data": json.load(r)}

def req_sse(payload, timeout=360):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft, chunks, parts, usage, meta, fr = None, 0, [], None, None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            obj = json.loads(ds)
            if obj.get("choices"):
                ch = obj["choices"][0]
                c = ch.get("delta", {}).get("content", "")
                if c:
                    if ttft is None:
                        ttft = round(time.time() - t0, 3)
                    parts.append(c)
                    chunks += 1
                if ch.get("finish_reason"):
                    fr = ch["finish_reason"]
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("_meta"):
                meta = obj["_meta"]
    return {"dt": round(time.time() - t0, 3), "ttft": ttft, "chunks": chunks,
            "finish_reason": fr, "usage": usage, "meta": meta, "preview": "".join(parts)[:60]}

def color_png(rgb, w=128, h=128):
    r, g, b = rgb
    raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")

for _ in range(60):
    h = req_json("/health")["data"]
    if h.get("resident", 0) == 0 and h.get("queued", 0) == 0:
        print("HEALTH_IDLE:", json.dumps(h), flush=True)
        break
    time.sleep(2)

prompts = [
    "请用中文详细阐述边缘计算与智能驾驶协同架构中的通信延迟优化、端云协同推理以及车载算力调度策略，要求分点展开。",
    "Write a detailed technical design document in English for a distributed KV-cache manager supporting hybrid Mamba-Attention inference with speculative decoding.",
    "请用Python编写一个完整的异步HTTP连接池与断路器实现，包含重试、指数退避、健康检查与单元测试。",
    "Explain the architecture of NVIDIA Blackwell Tensor Cores (tcgen05) and how NVFP4 block-scaled matrix multiplication accelerates MoE inference."
]

print("=== CONCURRENT 4x 512 TOK ===", flush=True)
def worker_512(i):
    r = req_json("/v1/chat/completions", {
        "model": "qwen4-35b", "messages": [{"role": "user", "content": prompts[i]}],
        "max_tokens": 512, "temperature": 0.3, "enable_thinking": False,
    })
    d = r["data"]
    return {"idx": i, "dt": r["dt"], "pt": d["usage"]["prompt_tokens"],
            "ct": d["usage"]["completion_tokens"], "tps": d.get("_meta", {}).get("tps"),
            "fr": d["choices"][0].get("finish_reason")}

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    res = list(ex.map(worker_512, [0, 1, 2, 3]))
wall = round(time.time() - t0, 3)
tot_ct = sum(x["ct"] for x in res)
print(f"CONC4_512 wall={wall}s agg_tps={round(tot_ct/wall, 2)}", json.dumps(res), flush=True)

print("=== CONCURRENT 4x SSE 256 TOK ===", flush=True)
def worker_sse(i):
    return {"idx": i, **req_sse({
        "model": "qwen4-35b", "messages": [{"role": "user", "content": prompts[i]}],
        "max_tokens": 256, "temperature": 0.3, "enable_thinking": False,
        "stream": True, "stream_options": {"include_usage": True},
    })}
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    sres = list(ex.map(worker_sse, [0, 1, 2, 3]))
swall = round(time.time() - t0, 3)
print(f"CONC4_SSE wall={swall}s", json.dumps(sres, ensure_ascii=False), flush=True)

print("=== MULTIMODAL ===", flush=True)
for cname, rgb in [("red", (255, 0, 0)), ("blue", (0, 0, 255))]:
    img = base64.b64encode(color_png(rgb)).decode()
    r = req_json("/v1/chat/completions", {
        "model": "qwen4-35b",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
            {"type": "text", "text": "这张图是什么颜色？只回答颜色。"},
        ]}],
        "max_tokens": 16, "temperature": 0.0, "enable_thinking": False,
    })
    print("MM_{}: dt={}s out={!r}".format(cname, r["dt"], r["data"]["choices"][0]["message"]["content"]), flush=True)

print("=== CONCURRENT 4x 32K (128K TOTAL) ===", flush=True)
def make_doc(tokens, key):
    unit = "Edge computing and autonomous driving systems require low latency. "
    reps = max(100, tokens // 12)
    return (unit * reps) + f"\nPasskey: {key}\n"

def worker_32k(i):
    key = f"KEY-SLOT{i}-32K"
    doc = make_doc(28000, key)
    r = req_json("/v1/chat/completions", {
        "model": "qwen4-35b", "messages": [{"role": "user", "content": doc + "Reply ONLY with the Passkey."}],
        "max_tokens": 32, "temperature": 0.0, "enable_thinking": False,
    }, timeout=600)
    d = r["data"]
    return {"idx": i, "dt": r["dt"], "pt": d["usage"]["prompt_tokens"],
            "out": d["choices"][0]["message"]["content"][:40]}

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    lres = list(ex.map(worker_32k, [0, 1, 2, 3]))
print(f"CONC4_32K wall={round(time.time()-t0, 3)}s", json.dumps(lres, ensure_ascii=False), flush=True)
