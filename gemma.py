from sparse import attend
"""Text-only Gemma 4 E2B inference with explicit single-head KV ownership."""
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from field import Field, Config, rotate


def norm(x, w=None):
    y = x.float()
    y = y * (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    return (y if w is None else y*w.float()).to(x.dtype)


def act(x):
    return F.gelu(x, approximate='tanh')


class Gemma:
    def __init__(self, path='.models/gemma', device='cpu'):
        self.device = device
        self.tok = Tokenizer.from_file(str(Path(path)/'tokenizer.json'))
        with safe_open(str(Path(path)/'model.safetensors'), framework='pt') as file:
            prefix = 'model.language_model.'
            legacy_gpu = str(device).startswith('cuda') and torch.cuda.get_device_capability(device)[0] < 8
            dtype = torch.float16 if legacy_gpu else torch.bfloat16
            self.w = {k[len(prefix):]: file.get_tensor(k).to(device=device, dtype=dtype)
                      for k in file.keys() if k.startswith(prefix)}
        self.freq = {256: 10000. ** (-torch.arange(128, device=device)/128),
                     512: F.pad(1e6 ** (-torch.arange(64, device=device)/256), (0, 192))}
        self.content = {}

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def cache(self, cfg=Config(), full=False):
        return [Field(cfg, self.w['norm.weight'].new_empty(0, 2, 512 if i%5==4 else 256),
                      ('full' if full else 'field') if i%5==4 else 'local') for i in range(15)]

    def useful(self, token):
        if token not in self.content:
            self.content[token] = any(ch.isalnum() for ch in self.tok.decode([token]))
        return self.content[token]

    @torch.inference_mode()
    def feed(self, cache, ids, logits=True):
        ids_t = torch.tensor(ids, device=self.device)
        keep = torch.tensor([self.useful(t) for t in ids], device=self.device)
        return self.feed_tensor(cache,ids_t,keep,logits)

    @torch.inference_mode()
    def feed_tensor(self, cache, ids_t, keep, logits=True):
        w = self.w
        emb = w['embed_tokens.weight']
        x = emb[ids_t] * math.sqrt(1536)
        layer_emb = w['embed_tokens_per_layer.weight'][ids_t].view(-1, 35, 256) * 16
        projected = F.linear(x, w['per_layer_model_projection.weight']) / math.sqrt(1536)
        aux = (layer_emb + norm(projected.view(-1, 35, 256),
                                 w['per_layer_projection_norm.weight'])) / math.sqrt(2)
        shared = {}
        for i in range(35):
            base = f'layers.{i}.'
            def weight(name):
                return w[base + name + '.weight']

            d = 512 if i%5 == 4 else 256
            h = norm(x, weight('input_layernorm'))
            q = F.linear(h, weight('self_attn.q_proj')).view(-1, 8, d)
            q = norm(q, weight('self_attn.q_norm')).transpose(0, 1)
            if i < 15:
                k = norm(F.linear(h, weight('self_attn.k_proj')), weight('self_attn.k_norm'))
                v = norm(F.linear(h, weight('self_attn.v_proj')))
                data, p, positions, mask = cache[i].read(torch.stack((k, v), 1), keep, q, self.freq[d])
                keys = rotate(data[:, 0], p, self.freq[d])
                shared[d] = keys, data[:, 1], positions, mask
            keys, values, positions, mask = shared[d]
            q = rotate(q, positions, self.freq[d])
            y = attend(q, keys, values, mask, cache[min(i,14)] if d==512 else None)
            y = y[0].transpose(0, 1).reshape(len(ids_t), -1)
            x = x + norm(F.linear(y, weight('self_attn.o_proj')), weight('post_attention_layernorm'))
            h = norm(x, weight('pre_feedforward_layernorm'))
            h = act(F.linear(h, weight('mlp.gate_proj'))) * F.linear(h, weight('mlp.up_proj'))
            x = x + norm(F.linear(h, weight('mlp.down_proj')), weight('post_feedforward_layernorm'))
            h = act(F.linear(x, weight('per_layer_input_gate'))) * aux[:, i]
            x = x + norm(F.linear(h, weight('per_layer_projection')), weight('post_per_layer_input_norm'))
            x = x * w[base + 'layer_scalar'].to(x.dtype)
        if logits:
            return 30 * torch.tanh(F.linear(norm(x[-1], w['norm.weight']), emb).float()/30)

    def generate(self, cache, tail, limit=128):
        out = []
        for _ in range(limit):
            token = int(self.feed(cache, tail).argmax())
            if token in (1, 106):
                break
            out.append(token)
            tail = [token]
        return self.tok.decode(out)


if __name__ == '__main__':
    torch.set_num_threads(6)
    model = Gemma()
    print(model.generate(model.cache(), model.ids(
        '<bos><|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n'), 8))
