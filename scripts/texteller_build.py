# Builds TexTeller 3 as ONNX at int8 and q4 into texteller/3/ and records
# sizes and SHA-256 in texteller/models.json. Run by
# .github/workflows/texteller-builds.yml, or by hand in a scratch folder:
#   OUT=/path/to/spring-models python scripts/texteller_build.py
import hashlib, json, os, shutil
import numpy as np, onnx, onnxruntime as ort
from huggingface_hub import snapshot_download
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer

# TexTeller 3.0 on Hugging Face, 2024-06-22, the commit with its official ONNX export.
V = '3'; rev = '7b96df06b9d81cdb129c3bef68b7250bc3e2b0ea'
# Where texteller/ goes: this repository's checkout.
OUT = os.environ.get('OUT') or os.environ['GITHUB_WORKSPACE']
FILES = ['encoder_model.onnx', 'decoder_model_merged.onnx']
snapshot_download('OleehyO/TexTeller', revision=rev, local_dir='fp32', allow_patterns=FILES + ['tokenizer.json'])
print('fp32', sorted(os.listdir('fp32')))

# shortcut: no fp16. onnxruntime's fp16 converter breaks the merged decoder's If branches, and merging
# fp16 split decoders fails too; add it if a converter that handles If subgraphs is used.
def int8(src, dst): quantize_dynamic(src, dst, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'], extra_options={'EnableSubgraph': True})
def q4(src, dst):
    q = MatMul4BitsQuantizer(onnx.load(src), block_size=32, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=False)
BUILDS = {'fp32': None, 'int8': int8, 'q4': q4}

# A quick check that each build still reads: greedy tokens on a made-up picture, against fp32.
def tokens(d):
    enc = ort.InferenceSession(f'{d}/encoder_model.onnx', providers=['CPUExecutionProvider'])
    dec = ort.InferenceSession(f'{d}/decoder_model_merged.onnx', providers=['CPUExecutionProvider'])
    img = np.ones((1, 1, 448, 448), np.float32)
    img[0, 0, 200:240, 60:380] = 0; img[0, 0, 100:340, 200:240] = 0  # a plus sign
    img = (img - 0.9545467) / 0.15394445
    hs = enc.run(None, {'pixel_values': img})[0]
    names = [o.name for o in dec.get_outputs()]
    past = {i.name: np.zeros((1, 16, hs.shape[1] if 'encoder' in i.name else 0, 64), np.float32) for i in dec.get_inputs() if i.name.startswith('past_key_values')}
    out, tok = [], 0
    for n in range(12):
        r = dict(zip(names, dec.run(None, {**past, 'input_ids': np.array([[tok]], np.int64), 'encoder_hidden_states': hs, 'use_cache_branch': np.array([n > 0])})))
        tok = int(r['logits'][0, -1].argmax()); out.append(tok)
        for k in list(past):
            if '.decoder.' in k or n == 0: past[k] = r[k.replace('past_key_values', 'present')]
        if tok == 2: break
    return out

base = tokens('fp32'); print('fp32 tokens', base)
dest = f'{OUT}/texteller/{V}'
entries = {}
for bits, make in BUILDS.items():
    if make:
        # One bit width that fails is left out; the others still go up.
        try:
            os.makedirs(bits, exist_ok=True)
            for f in FILES: make(f'fp32/{f}', f'{bits}/{f}')
            shutil.copy('fp32/tokenizer.json', f'{bits}/tokenizer.json')
            print(bits, 'tokens', tokens(bits))
        except Exception as e:
            print(bits, 'FAILED', repr(e)[:500])
            continue
    # TexTeller 3's fp32 files stay on Hugging Face; everything else is kept here.
    if V == '3' and bits == 'fp32': continue
    os.makedirs(f'{dest}/{bits}', exist_ok=True)
    files = {}
    for f in FILES + ['tokenizer.json']:
        shutil.copy(f'{bits}/{f}', f'{dest}/{bits}/{f}')
        b = open(f'{bits}/{f}', 'rb').read()
        files[f] = {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}
    entries[bits] = {'rev': rev, 'files': files}
    print(bits, json.dumps(files))

m = f'{OUT}/texteller/models.json'
all = json.load(open(m)) if os.path.exists(m) else {}
all[V] = entries
json.dump(all, open(m, 'w'), indent=1, sort_keys=True)
