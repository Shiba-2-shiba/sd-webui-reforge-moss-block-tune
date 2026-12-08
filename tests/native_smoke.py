"""Opt-in CPU smoke against a reForge checkout, not a checkpoint or UI test.

Run with the reForge environment and checkout on PYTHONPATH:
    python tests/native_smoke.py --cpu
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import comfy.options

comfy.options.enable_args_parsing()

import torch
from comfy import ops
from comfy.ldm.moss_image.model import MOSSImage
from comfy.model_patcher import ModelPatcher
from comfy.quant_ops import QuantizedTensor
from modules_forge import family_hints, native_pipeline

from moss_block_tune import presets, runtime


def smoke(fused):
    cpu = torch.device('cpu')
    model = torch.nn.Module()
    model.diffusion_model = MOSSImage(dim=16, ffn_dim=24, num_heads=2, text_dim=8,
                                     fused_qkv=fused, operations=ops.disable_weight_init,
                                     dtype=torch.float32, device=cpu)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(.125)
    base = ModelPatcher(model, cpu, cpu)
    probe_key = 'diffusion_model.layers.0.proj.' + ('qkv' if fused else 'q')
    probe = base.get_model_object(probe_key)
    x = torch.ones(1, 16)
    # Synthetic, ordinary additive weight patch: verifies the wrapper sees its output.
    base.add_patches({probe_key + '.weight': (torch.full_like(probe.weight, .0625),)})
    pristine = probe.weight.detach().clone()
    family = NS(name='MOSSImage', sampling_mode='native', defaults=family_hints.HINTS['MOSSImage']['defaults'])
    p = NS(sd_model=NS(family=family, forge_objects=NS(unet=base)), extra_generation_params={})

    def run(patcher, paths=()):
        with torch.no_grad():
            patcher.patch_model(device_to=cpu)
            try:
                for path in paths:
                    projection = patcher.get_model_object('diffusion_model.' + path)
                    projection(torch.ones(1, projection.weight.shape[1]))
                return probe(x).clone()
            finally:
                patcher.unpatch_model(device_to=cpu)

    before = run(base)
    assert before[0, 0].item() == 3.0
    assert native_pipeline.chosen(p, family)['slg']['single_layers'] == '22'
    for preset in (presets.D, presets.C, presets.IMAGE3):
        p.sd_model.forge_objects.unet = base
        proof = runtime.apply_request(p, True, preset, native_pipeline, ModelPatcher, MOSSImage)
        assert proof.state == 'prepared', proof.reason
        assert native_pipeline.chosen(p, family)['slg'] is None
        changed = p.sd_model.forge_objects.unet
        assert not base.clone_has_same_weights(changed)
        actual = run(changed, presets.plan(preset, fused))
        runtime.finish_batch(p)
        assert p.extra_generation_params[runtime.PRESET] == preset
        assert p.extra_generation_params[runtime.SLG] == 'Off'
        assert native_pipeline.chosen(p, family)['slg']['single_layers'] == '22'
        if preset == presets.D:
            q = actual[..., :16]
            torch.testing.assert_close(q, before[..., :16] * 1.7)
            if fused:
                torch.testing.assert_close(actual[..., 16:32], before[..., 16:32])
                torch.testing.assert_close(actual[..., 32:], before[..., 32:] * .8)
    p.sd_model.forge_objects.unet = base
    assert runtime.apply_request(p, False, presets.D, native_pipeline, ModelPatcher, MOSSImage).state == 'off'
    torch.testing.assert_close(run(base), before, atol=0, rtol=0)
    torch.testing.assert_close(probe.weight, pristine, atol=0, rtol=0)
    assert not base.weight_wrapper_patches and not p.extra_generation_params


def smoke_convrot():
    cpu = torch.device('cpu')
    torch.manual_seed(84)
    holder = torch.nn.Module()
    holder.diffusion_model = MOSSImage(dim=16, ffn_dim=24, num_heads=2, text_dim=8,
                                      fused_qkv=True, operations=ops.disable_weight_init,
                                      dtype=torch.float32, device=cpu)
    packed = QuantizedTensor.from_float(torch.randn(48,16), 'TensorWiseINT8Layout',
                                       per_channel=True, is_weight=True, convrot=True,
                                       convrot_groupsize=16)
    linear = ops.mixed_precision_ops(compute_dtype=torch.float32).Linear(16,48,bias=False,device=cpu)
    linear.load_state_dict({
        'weight': packed._qdata,
        'weight_scale': packed._params.scale,
        'comfy_quant': torch.tensor(list(json.dumps({
            'format':'int8_tensorwise', 'convrot':True, 'convrot_groupsize':16
        }).encode()), dtype=torch.uint8),
    })
    holder.diffusion_model.layers[0].proj['qkv'] = linear
    base = ModelPatcher(holder, cpu, cpu)
    family = NS(name='MOSSImage', sampling_mode='native', defaults=family_hints.HINTS['MOSSImage']['defaults'])
    p = NS(sd_model=NS(family=family, forge_objects=NS(unet=base)), recipes={'slg':None}, extra_generation_params={})
    original_codes = linear.weight._qdata.clone()
    original_scale = linear.weight._params.scale.clone()
    x = torch.randn(1,16)
    with torch.no_grad():
        baseline = torch.nn.functional.linear(x, linear.weight.dequantize())
        result = runtime.apply_request(p, True, presets.D, native_pipeline, ModelPatcher, MOSSImage)
        assert result.state == 'prepared', result.reason
        clone = p.sd_model.forge_objects.unet
        clone.patch_model(device_to=cpu)
        try:
            q, k, v = linear(x).chunk(3, dim=-1)
            expected = baseline.chunk(3, dim=-1)
            for actual, value, factor in zip((q,k,v), expected, (1.7,1,.8)):
                torch.testing.assert_close(actual, value * factor)
            assert 'diffusion_model.layers.0.proj.qkv.weight' in result.seen
        finally:
            clone.unpatch_model(device_to=cpu)
    assert torch.equal(linear.weight._qdata, original_codes)
    assert torch.equal(linear.weight._params.scale, original_scale)
    print('Native CPU synthetic INT8 ConvRot projection passed')


if __name__ == '__main__':
    for fused in (False, True):
        smoke(fused)
        print('Native CPU projection cycle passed:', 'fused' if fused else 'split')
    smoke_convrot()
