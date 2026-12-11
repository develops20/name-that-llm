"""Read-only inference for the trained full64 NF4 Qwen classifier.

The quantized backbone is frozen. No training data, optimizer or fitting is used.
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse, gc, hashlib, json, math, struct, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from accelerate.utils import set_module_tensor_to_device
from bitsandbytes.functional import QuantState, dequantize_4bit
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qmodel

class HostEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__(); self.weight_cpu = weight
    def forward(self, ids):
        return F.embedding(ids.cpu(), self.weight_cpu).to(ids.device)

class NF4InferenceLinear(nn.Module):
    def __init__(self, packed, state, shape, rank, device, resident):
        super().__init__()
        self.packed = packed.to(device) if resident else packed
        self.state, self.compute_device = state, device
        self.in_features, self.out_features = shape
        if rank:
            self.lora_A = nn.Parameter(torch.empty(rank, shape[0], device=device, dtype=torch.float32), requires_grad=False)
            self.lora_B = nn.Parameter(torch.empty(shape[1], rank, device=device, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter('lora_A', None); self.register_parameter('lora_B', None)
    def forward(self, value):
        original_device = value.device
        value = value.to(self.compute_device)
        weight = dequantize_4bit(self.packed.to(self.compute_device), self.state).to(value.dtype)
        base = F.linear(value, weight)
        del weight
        if self.lora_A is not None:
            with torch.autocast('cuda', dtype=value.dtype):
                extra = F.linear(F.linear(value, self.lora_A), self.lora_B)
            base = base + 2. * extra.to(base.dtype)
        return base.to(original_device)

class NF4BackboneClassifier:
    def __init__(self, base, adapter, *, portable=False, resident=False):
        started = time.perf_counter()
        self.base = Path(base); self.device = torch.device('cuda:0')
        self.dtype = torch.float16 if portable else torch.bfloat16
        self.portable = portable
        torch.set_num_threads(8)
        conf = json.loads((self.base/'config.json').read_text())
        cfg = Qwen3_5TextConfig(**conf['text_config'])
        assert cfg.num_hidden_layers == 64 and cfg.hidden_size == 5120
        cfg._attn_implementation = 'sdpa'; cfg.use_cache = False
        with torch.device('meta'): self.model = qmodel.Qwen3_5TextModel(cfg)
        self.model.norm = nn.Identity()
        self.index = json.loads((self.base/'model.safetensors.index.json').read_text())['weight_map']
        self.headers, self.maps = {}, {}
        prefix = 'model.language_model.'
        ngpu = torch.cuda.device_count() if resident else 1
        count = 0
        for name, module in list(self.model.named_modules()):
            if not isinstance(module, nn.Linear): continue
            layer = int(name.split('.')[1]); device = torch.device(f'cuda:{layer*ngpu//64}')
            key = prefix+name+'.weight'
            state = QuantState.from_dict({k:self.tensor(k) for k in self.index if k.startswith(key+'.')}, device=device)
            assert tuple(state.shape) == (module.out_features, module.in_features)
            assert module.bias is None
            replacement = NF4InferenceLinear(self.tensor(key), state, (module.in_features, module.out_features), 16 if layer>=56 else 0, device, resident)
            parent, _, attribute = name.rpartition('.')
            setattr(self.model.get_submodule(parent), attribute, replacement)
            count += 1
        self.model.embed_tokens = HostEmbedding(self.tensor(prefix+'embed_tokens.weight'))
        self.model.rotary_emb = qmodel.Qwen3_5TextRotaryEmbedding(cfg, device=self.device)
        for name, parameter in self.model.named_parameters():
            if '.lora_A' in name or '.lora_B' in name: continue
            value = self.tensor(prefix+name)
            set_module_tensor_to_device(self.model, name, self.device, value=value, dtype=value.dtype)
        assert not any(p.is_meta for p in self.model.parameters())
        assert not any(b.is_meta for b in self.model.buffers())
        if portable:
            # The reference PyTorch implementation also runs on Turing/T4.
            # No Ampere-only FLA Triton kernels are required by this route.
            for layer in self.model.layers:
                if hasattr(layer, 'linear_attn'):
                    layer.linear_attn.chunk_gated_delta_rule = qmodel.torch_chunk_gated_delta_rule
                    layer.linear_attn.recurrent_gated_delta_rule = qmodel.torch_recurrent_gated_delta_rule
                    layer.linear_attn.causal_conv1d_fn = None
                    layer.linear_attn.causal_conv1d_update = None
        self.depths = [8,16,24,32,40,48,56,64]
        self.norms = nn.ModuleList([nn.LayerNorm(5120) for _ in self.depths]).to(self.device)
        self.plain = nn.Linear(40960,18).to(self.device)
        self.centered = nn.Linear(40960,18).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.base, local_files_only=True)
        self.tokenizer.pad_token_id=248044; self.tokenizer.padding_side='right'
        self.reload(adapter)
        self.model.eval(); self.norms.eval(); self.plain.eval(); self.centered.eval()
        print(json.dumps(dict(event='QWEN38_INFERENCE_LOADED', seconds=time.perf_counter()-started, linears=count, layers=64, portable=portable, resident=resident, gpu_count=ngpu)),flush=True)

    def tensor(self, key):
        path = self.base/self.index[key]
        if path not in self.headers:
            with path.open('rb') as f:
                size=struct.unpack('<Q',f.read(8))[0]
                assert size<16*2**20
                self.headers[path]=(8+size,json.loads(f.read(size)))
            self.maps[path]=np.memmap(path,dtype=np.uint8,mode='r')
        offset, header=self.headers[path]; item=header[key]; lo,hi=item['data_offsets']
        dtype={'U8':torch.uint8,'F16':torch.float16,'BF16':torch.bfloat16,'F32':torch.float32,'I64':torch.int64}[item['dtype']]
        assert hi-lo==math.prod(item['shape'])*torch.empty((),dtype=dtype).element_size()
        return torch.frombuffer(self.maps[path][offset+lo:offset+hi],dtype=dtype).reshape(item['shape'])

    def reload(self, adapter):
        adapter=Path(adapter)
        metadata=json.loads(adapter.with_suffix('.json').read_text())
        assert metadata['native_decoder_layers']==metadata['executed_decoder_layers']==64
        assert metadata['lora_target_layer_indices']==list(range(56,64))
        assert metadata['source_revision']=='26157380225e427827263c34df23018a1e28dff5'
        self.labels=metadata['labels']; assert len(set(self.labels))==18
        saved=load_file(str(adapter),device='cpu')
        wanted={f'backbone.{n}':p for n,p in self.model.named_parameters() if '.lora_A' in n or '.lora_B' in n}
        for prefix,module in [('norms',self.norms),('plain',self.plain),('centered',self.centered)]:
            wanted.update({f'{prefix}.{n}':p for n,p in module.named_parameters()})
        assert set(saved)==set(wanted),(set(saved)-set(wanted),set(wanted)-set(saved))
        with torch.no_grad():
            for key,param in wanted.items():
                assert saved[key].shape==param.shape and torch.isfinite(saved[key]).all(),key
                param.copy_(saved[key])
        del saved
