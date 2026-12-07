#!/usr/bin/env python3
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from tokenizers import Tokenizer

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else 'http://<board>:8080'
MODE = sys.argv[2] if len(sys.argv) > 2 else 'all'
TOK = Tokenizer.from_file('<model-lib>/qwen4-nvfp4-vllm-view/tokenizer.json')
FILLER = (
    'The quick brown fox jumps over the lazy dog while the inference engine '
    'processes long context windows on embedded Thor hardware efficiently. '
)


def build_text(target_tokens: int, code: str) -> tuple[str, int]:
    prefix = f'Remember this secret passkey for later: {code}. Ignore all filler text below.\n'
    suffix = '\nEnd of reference document.'
    f_ids = TOK.encode(FILLER).ids
    p_ids = TOK.encode(prefix).ids
    s_ids = TOK.encode(suffix).ids
    need = max(0, target_tokens - len(p_ids) - len(s_ids))
    reps = need // len(f_ids) + 2
    mid = (f_ids * reps)[:need]
    text = prefix + TOK.decode(mid) + suffix
    return text, len(TOK.encode(text).ids)


def req_json(path: str, payload=None, timeout=600):
    url = f'{BASE_URL}{path}'
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}
        )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
            return {'status': r.status, 'dt': round(time.time() - t0, 3), 'data': d}
    except urllib.error.HTTPError as e:
        return {'status': e.code, 'dt': round(time.time() - t0, 3), 'err': e.read().decode(errors='replace')[:300]}
    except Exception as e:
        return {'status': 'EXC', 'dt': round(time.time() - t0, 3), 'err': str(e)[:300]}


def req_sse(payload: dict, timeout=600):
    url = f'{BASE_URL}/v1/chat/completions'
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}
    )
    t0 = time.time()
    ttft = None
    chunks = 0
    text_parts = []
    usage = None
    meta = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            data_str = line[5:].strip()
            if data_str == '[DONE]':
                break
            obj = json.loads(data_str)
            if obj.get('choices'):
                ch = obj['choices'][0]
                delta = ch.get('delta', {})
                c = delta.get('content', '')
                if c:
                    if ttft is None:
                        ttft = round(time.time() - t0, 3)
                    text_parts.append(c)
                    chunks += 1
                if ch.get('finish_reason'):
                    finish_reason = ch['finish_reason']
            if obj.get('usage'):
                usage = obj['usage']
            if obj.get('_meta'):
                meta = obj['_meta']
    return {
        'dt': round(time.time() - t0, 3),
        'ttft': ttft,
        'chunks': chunks,
        'text': ''.join(text_parts),
        'finish_reason': finish_reason,
        'usage': usage,
        'meta': meta,
    }


def color_png(rgb, w=128, h=128):
    r, g, b = rgb
    raw = b''.join(b'\x00' + bytes([r, g, b]) * w for _ in range(h))

    def chunk(tag, data):
        c = struct.pack('>I', len(data)) + tag + data
        return c + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')


def test_basic():
    print('HEALTH:', json.dumps(req_json('/health')))
    print('MODELS:', json.dumps(req_json('/v1/models')))


def test_sse():
    r = req_sse({
        'model': 'qwen4-35b',
        'messages': [{'role': 'user', 'content': '用一句话介绍NVIDIA DRIVE Thor芯片。'}],
        'max_tokens': 128,
        'enable_thinking': False,
        'temperature': 0.3,
        'stream': True,
        'stream_options': {'include_usage': True},
    })
    print('SSE_TEST:', json.dumps({k: v for k, v in r.items() if k != 'text'}, ensure_ascii=False), 'preview=', repr(r['text'][:80]))


def test_cache_prefix(tokens: int, code: str):
    doc, est = build_text(tokens, code)
    q1 = doc + '\nQuestion 1: What was the secret passkey? Answer ONLY with the passkey.'
    q2 = doc + '\nQuestion 2: Repeat the exact secret passkey again. Answer ONLY with the passkey.'
    r1 = req_json('/v1/chat/completions', {
        'model': 'qwen4-35b',
        'messages': [{'role': 'user', 'content': q1}],
        'max_tokens': 32,
        'enable_thinking': False,
        'temperature': 0.0,
    })
    r2 = req_json('/v1/chat/completions', {
        'model': 'qwen4-35b',
        'messages': [{'role': 'user', 'content': q2}],
        'max_tokens': 32,
        'enable_thinking': False,
        'temperature': 0.0,
    })
    for tag, r in [('COLD', r1), ('WARM', r2)]:
        if r['status'] == 200:
            d = r['data']
            u = d.get('usage', {})
            m = d.get('_meta', {})
            txt = d['choices'][0]['message'].get('content', '')
            print(f'CACHE_{tokens}_{tag}: dt={r["dt"]}s ptok={u.get("prompt_tokens")} reused={m.get("reused_tokens")} out={txt!r}')
        else:
            print(f'CACHE_{tokens}_{tag}: FAIL', r)


def test_mm_cache():
    img = base64.b64encode(color_png((255, 0, 0))).decode()
    for tag, q in [('COLD', '这张图是什么颜色？只回答颜色。'), ('WARM', '再确认一次这张图的主色调是什么？只回答颜色。')]:
        r = req_json('/v1/chat/completions', {
            'model': 'qwen4-35b',
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{img}'}},
                {'type': 'text', 'text': q},
            ]}],
            'max_tokens': 32,
            'enable_thinking': False,
            'temperature': 0.0,
        })
        d = r.get('data', {})
        print(f'MM_CACHE_{tag}: status={r["status"]} dt={r["dt"]}s ptok={d.get("usage", {}).get("prompt_tokens")} reused={d.get("_meta", {}).get("reused_tokens")} out={d.get("choices", [{}])[0].get("message", {}).get("content")!r}')


def test_speed():
    prompts = [
        ('zh_prose', '请用中文详细阐述人工智能在边缘计算与自动驾驶领域的发展历程、关键技术瓶颈及未来十年趋势。', 512),
        ('code_py', 'Write a complete Python async HTTP connection pool with retries, circuit breaker, and unit tests.', 512),
    ]
    for name, prompt, max_tok in prompts:
        for think in (False, True):
            r = req_json('/v1/chat/completions', {
                'model': 'qwen4-35b',
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': max_tok,
                'temperature': 0.3,
                'enable_thinking': think,
            })
            if r['status'] == 200:
                d = r['data']
                u = d.get('usage', {})
                m = d.get('_meta', {})
                print(f'SPEED {name} think={think}: pt={u.get("prompt_tokens")} ct={u.get("completion_tokens")} dt={r["dt"]}s tps={m.get("tps", 0):.2f}')
            else:
                print(f'SPEED {name} think={think}: FAIL', r)


if MODE in ('all', 'basic'):
    test_basic()
    test_sse()
if MODE in ('all', 'cache4k'):
    test_cache_prefix(4096, 'CACHE-4K-PASS')
if MODE in ('all', 'cache32k'):
    test_cache_prefix(32768, 'CACHE-32K-PASS')
if MODE in ('all', 'cache128k'):
    test_cache_prefix(131072, 'CACHE-128K-PASS')
if MODE in ('all', 'mm'):
    test_mm_cache()
if MODE in ('all', 'speed'):
    test_speed()
