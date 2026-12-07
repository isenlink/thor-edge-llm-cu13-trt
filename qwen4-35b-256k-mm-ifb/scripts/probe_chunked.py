#!/usr/bin/env python3
import json, sys, time, base64, zlib, struct, urllib.request, urllib.error
from tokenizers import Tokenizer

BASE_URL = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith('http') else 'http://<board>:8080'
ARGS = sys.argv[2:] if len(sys.argv) > 1 and sys.argv[1].startswith('http') else sys.argv[1:]
TOK = Tokenizer.from_file('<model-lib>/qwen4-nvfp4-vllm-view/tokenizer.json')
FILLER = ('The quick brown fox jumps over the lazy dog while the inference engine '
          'processes long context windows on embedded Thor hardware efficiently. ')

def build_needle_text(target_tokens: int, code: str = 'THOR-256K-PASS'):
    prefix = f'Remember this secret passkey for later: {code}. Ignore all filler text below.\n'
    suffix = f'\nQuestion: What was the secret passkey mentioned at the very beginning? Answer ONLY with the passkey.'
    f_ids = TOK.encode(FILLER).ids
    p_ids = TOK.encode(prefix).ids
    s_ids = TOK.encode(suffix).ids
    need = max(0, target_tokens - len(p_ids) - len(s_ids))
    reps = need // len(f_ids) + 2
    mid = (f_ids * reps)[:need]
    text = prefix + TOK.decode(mid) + suffix
    return text, len(TOK.encode(text).ids), len(text.encode('utf-8'))

def post(path, payload=None, timeout=600):
    url = f'{BASE_URL}{path}'
    if payload is None:
        req = urllib.request.Request(url)
    else:
        body = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
            dt = time.time() - t0
            return {'status': r.status, 'dt': round(dt, 2), 'data': d}
    except urllib.error.HTTPError as e:
        return {'status': e.code, 'dt': round(time.time() - t0, 2), 'err': e.read().decode(errors='replace')[:300]}
    except Exception as e:
        return {'status': 'EXC', 'dt': round(time.time() - t0, 2), 'err': str(e)[:300]}

def color_png(rgb, w=128, h=128):
    r, g, b = rgb
    raw = b''.join(b'\x00' + bytes([r, g, b]) * w for _ in range(h))
    def chunk(tag, data):
        c = struct.pack('>I', len(data)) + tag + data
        return c + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b'')

def run_health():
    print('MODELS:', json.dumps(post('/v1/models'), ensure_ascii=False))

def run_speed():
    prompts = [
        ('zh_prose', '请用中文详细阐述人工智能在边缘计算与自动驾驶领域的发展历程、关键技术瓶颈及未来十年趋势。', 512),
        ('code_py', 'Write a complete Python async HTTP connection pool with retries, circuit breaker, and unit tests.', 512),
    ]
    for name, prompt, max_tok in prompts:
        for think in (False, True):
            r = post('/v1/chat/completions', {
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
                ct = u.get('completion_tokens', 0)
                pt = u.get('prompt_tokens', 0)
                tps = m.get('tps', ct / r['dt'] if r['dt'] > 0 else 0)
                print(f'SPEED {name} think={think}: status=200 pt={pt} ct={ct} dt={r["dt"]}s meta_tps={tps:.2f}')
            else:
                print(f'SPEED {name} think={think}: FAIL', r)

def run_mm():
    for cname, rgb in [('red', (255, 0, 0)), ('blue', (0, 0, 255))]:
        img = base64.b64encode(color_png(rgb)).decode()
        r = post('/v1/chat/completions', {
            'model': 'qwen4-35b',
            'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': '这张图片是什么纯色？只回答颜色名称。'},
                {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{img}'}}
            ]}],
            'max_tokens': 32,
            'enable_thinking': False,
            'temperature': 0.0,
        })
        txt = r.get('data', {}).get('choices', [{}])[0].get('message', {}).get('content', '') if r['status'] == 200 else r.get('err')
        print(f'MM {cname}: status={r["status"]} dt={r["dt"]}s out={txt!r}')

def run_mm_long(target_tokens=32000):
    img = base64.b64encode(color_png((0, 200, 0))).decode()
    text, tok_cnt, nbytes = build_needle_text(target_tokens, code='GREEN-CHUNK-77')
    # Put text first (exceeds 16K so image lands in chunk > 0!)
    r = post('/v1/chat/completions', {
        'model': 'qwen4-35b',
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': text + '\n另外请回答下面这张图片是什么颜色？'},
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{img}'}}
        ]}],
        'max_tokens': 64,
        'enable_thinking': False,
        'temperature': 0.0,
    })
    txt = r.get('data', {}).get('choices', [{}])[0].get('message', {}).get('content', '') if r['status'] == 200 else r.get('err')
    pt = r.get('data', {}).get('usage', {}).get('prompt_tokens') if r['status'] == 200 else None
    print(f'MM_LONG target={target_tokens} bytes={nbytes}: status={r["status"]} dt={r["dt"]}s ptok={pt} out={txt!r}')

def run_size(target_tokens: int):
    code = f'KEY-{target_tokens}-OK'
    text, cnt, nbytes = build_needle_text(target_tokens, code=code)
    r = post('/v1/chat/completions', {
        'model': 'qwen4-35b',
        'messages': [{'role': 'user', 'content': text}],
        'max_tokens': 32,
        'enable_thinking': False,
        'temperature': 0.0,
    })
    if r['status'] == 200:
        d = r['data']
        u = d.get('usage', {})
        txt = d['choices'][0]['message'].get('content', '')
        print(f'SIZE target={target_tokens} est={cnt} bytes={nbytes}: status=200 ptok={u.get("prompt_tokens")} dt={r["dt"]}s out={txt!r}')
    else:
        print(f'SIZE target={target_tokens} est={cnt} bytes={nbytes}: FAIL', r)

for a in ARGS:
    if a == 'health': run_health()
    elif a == 'speed': run_speed()
    elif a == 'mm': run_mm()
    elif a.startswith('mmlong:'): run_mm_long(int(a.split(':')[1]))
    else: run_size(int(a))
