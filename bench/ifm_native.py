"""A800 inference compatibility for the pinned IFM source, with fail-closed stubs.

The model classes, checkpoint loader, router, experts, injection, RoPE and norms
come from IFM. Only its RMSNorm extension is built; unsupported training kernels
raise if called. PyTorch Flash SDPA and upstream sequential expert GEMMs replace
the release's Hopper attention and grouped GEMM paths.
"""
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from bench.common import ROOT

SOURCE = ROOT / 'local/ifm/xllm-loop'


def install():
    if 'xllm_extension' in sys.modules:
        return
    import torch
    from torch.utils.cpp_extension import load
    build = ROOT / '.cache/torch_extensions/ifm_norm'
    build.mkdir(parents=True, exist_ok=True)
    binding = build / 'binding.cpp'
    binding_text=('#include <torch/extension.h>\n#include "ops/group_rms_norm.h"\n'
                  'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { xllm::ops::DefineGroupRMSNormOp(m); }\n')
    if not binding.exists() or binding.read_text()!=binding_text:
        binding.write_text(binding_text)
    site=Path(sys.prefix)/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages'
    ext = load('ifm_norm', sources=[str(binding), str(SOURCE/'xllm/csrc/ops/group_rms_norm.cc'),
        str(SOURCE/'xllm/csrc/ops/group_rms_norm_kernel.cu')], extra_include_paths=[str(SOURCE/'xllm/csrc'),
        str(site/'nvidia/cu13/include/cccl')],
        extra_cflags=['-O2'], extra_cuda_cflags=['-O2'], build_directory=str(build), verbose=True)

    def missing(name):
        def fail(*args, **kwargs):
            raise NotImplementedError(f'IFM inference adapter does not implement training operation {name}')
        return fail

    def stub(name):
        module=ModuleType(name)
        module.__file__=__file__
        def get(key):
            if key.startswith('__'):raise AttributeError(key)
            return missing(name+'.'+key)
        module.__getattr__=get
        sys.modules[name]=module
        return module
    extension=stub('xllm_extension')
    ops=stub('xllm_extension.ops')
    for name in ('group_rms_norm_fwd','group_rms_norm_fwd_affine','group_rms_norm_bwd','group_rms_norm_bwd_affine'):
        setattr(ops,name,getattr(ext,name))
    extension.ops=ops
    extension.blas=stub('xllm_extension.blas')
    extension.te=stub('xllm_extension.te')
    extension.te.DType=SimpleNamespace(**{name:i for i,name in enumerate(
        ('kByte','kFloat8E4M3','kFloat8E5M2','kInt32','kFloat32','kFloat16','kBFloat16'))})
    sys.path.insert(0,str(SOURCE))
    os.environ['ENABLE_FLASH_ATTENTION_3']='false'
    os.environ['ENABLE_FLASH_ATTENTION_4']='false'
    # Avoid importing optional training architectures (FLA convolutions, EMA,
    # TransformerEngine) from package initializers. The used symbols still
    # resolve to the original source modules; unsupported symbols fail closed.
    modules=stub('xllm.modules')
    modules.__path__=[str(SOURCE/'xllm/modules')]
    exports={
        'GroupLayerNorm':'layer_norm','GroupRMSNorm':'rms_norm',
        'NormalizedFeedForwardNetwork':'normalized_feedforward_network',
        'MultiheadAttention':'multihead_attention','NormalizedMoE':'moe',
        'MOVAttention':'moe','RotaryEmbedding':'rotary_positional_embedding',
        'apply_rotary_embeddings':'rotary_positional_embedding','repeat_kv':'causal_attention',
    }
    def get_module(key):
        if key.startswith('__'):raise AttributeError(key)
        if key in exports:
            value=getattr(importlib.import_module('xllm.modules.'+exports[key]),key)
            setattr(modules,key,value)
            return value
        return missing('xllm.modules.'+key)
    modules.__getattr__=get_module
    fused=stub('xllm.modules.fused_ops')
    fused.__path__=[str(SOURCE/'xllm/modules/fused_ops')]
    def flash_attention(q,k,v,cu_q,cu_k,max_q,max_k,scale,dropout,causal,deterministic,training):
        assert cu_q is None and cu_k is None and not training and dropout==0
        import torch.nn.functional as F
        qlen,klen=q.shape[1],k.shape[1]
        mask=None
        if causal and 1<qlen<klen:
            from torch.nn.attention.bias import causal_lower_right
            mask=causal_lower_right(qlen,klen)
        return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
            attn_mask=mask,is_causal=bool(causal and qlen==klen),scale=scale,enable_gqa=True).transpose(1,2)
    fused.flash_attention=flash_attention
    def get_fused(key):
        if key.startswith('__'):raise AttributeError(key)
        target=('memory_efficient_dropout' if key.startswith('memory_efficient_dropout') else
                'mgmm.multi_group_matmul' if key in ('mgmm','multi_group_matmul_fwd','multi_group_matmul_bwd') else
                'attention.swift' if key.startswith('swift_efficient_attention') else
                'attention.xattn' if key.startswith('xattn_causal_flash_attn') else None)
        if target:
            value=getattr(importlib.import_module('xllm.modules.fused_ops.'+target),key)
            setattr(fused,key,value)
            return value
        return missing('xllm.modules.fused_ops.'+key)
    fused.__getattr__=get_fused
    models=stub('xllm.models')
    models.__path__=[str(SOURCE/'xllm/models')]
    blocks=stub('xllm.models.fused_blocks')
    blocks.__path__=[str(SOURCE/'xllm/models/fused_blocks')]


def load_model(model_path,expected_parameters=None):
    import torch
    install()
    from xllm.paper_part1.native_inference import load_native_model
    model,tokenizer,config=load_native_model(model_path)
    if expected_parameters is not None:
        assert sum(p.numel() for p in model.parameters())==expected_parameters
    assert all(p.dtype==torch.bfloat16 for p in model.parameters())
    # This is an upstream supported backend; grouped_mm needs newer GPUs.
    for layer in model.layers:
        layer.moe.experts.backend='sequential'
    return model,tokenizer,config


if __name__=='__main__':
    install()
    from xllm.paper_part1.native_inference import load_native_model
    print('IFM native inference imports successfully',flush=True)
