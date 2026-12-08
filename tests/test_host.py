import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from moss_block_tune import presets, runtime
from test_extension import Native, Patcher, Model, fixture

ROOT = Path(__file__).parents[1]


class Element:
    def __init__(self, **values):
        self.__dict__.update(values)
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False


def entry():
    gradio = ModuleType('gradio')
    for name in ('Accordion','Markdown','Checkbox','Dropdown'):
        setattr(gradio, name, Element)
    scripts = NS(Script=type('Script', (), {}), AlwaysVisible=object())
    modules = NS(scripts=scripts)
    spec = importlib.util.spec_from_file_location('block_tune_entry', ROOT / 'scripts/moss_block_tune_ext.py')
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'gradio':gradio, 'modules':modules}):
        spec.loader.exec_module(mod)
    return mod, scripts


class WeightOperations(unittest.TestCase):
    def test_fused_and_split_agree_and_never_modify_source(self):
        w = torch.arange(48, dtype=torch.bfloat16).view(12, 4)
        old = w.clone()
        factors = (1.7,1.,.8)
        seen = set()
        fused = runtime.Scale('fused', factors, (12, 4), seen)(w)
        split = torch.cat([runtime.Scale(k,(f,),(4,4),seen)(x)
                           for k,f,x in zip('qkv',factors,w.chunk(3))])
        self.assertTrue(torch.equal(w, old))
        self.assertTrue(torch.equal(fused, split))
        self.assertEqual(fused.dtype, w.dtype)
        self.assertEqual(seen, {'fused','q','k','v'})
        identity = runtime.Scale('id',(1.,), (12,4),seen)
        self.assertIs(identity(w), w)
        for bad in (torch.ones(12,4,dtype=torch.int8), torch.ones(4,12)):
            with self.assertRaises(RuntimeError):
                identity(bad)


class ScriptEntry(unittest.TestCase):
    def test_ui_and_two_successive_jobs(self):
        mod, scripts = entry()
        obj = mod.MossBlockTuneScript()
        self.assertIs(obj.show(False), scripts.AlwaysVisible)
        self.assertFalse(obj.show(True))
        self.assertEqual(obj.ui(True), [])
        controls = obj.ui(False)
        self.assertEqual([x.value for x in controls], [False, presets.D])
        self.assertEqual([k for _, k in controls[1].choices[:3]], [presets.D,presets.C,presets.IMAGE3])
        p = fixture()
        base = p.sd_model.forge_objects.unet
        with patch.object(mod, '_load_host', return_value=(Native, Patcher, Model)):
            obj.process_batch(p,True,presets.D)
            obj.process_before_every_sampling(p,True,presets.D)
            self.assertEqual(p.recipes, {'slg': None})
            for [wrapper] in p.sd_model.forge_objects.unet.weight_wrapper_patches.values():
                wrapper(torch.ones(wrapper.shape))
            self.assertNotIn(runtime.PRESET, p.extra_generation_params)
            obj.postprocess_batch(p,True,presets.D,images=None)
            self.assertEqual(p.extra_generation_params[runtime.PRESET], presets.D)
            self.assertEqual(p.extra_generation_params[runtime.APPLICATION], 'static')
            self.assertEqual(p.extra_generation_params[runtime.SLG], 'Off')
            self.assertFalse(hasattr(p, 'recipes'))
            self.assertEqual(obj.infotext_fields[0][1](p.extra_generation_params), True)
            self.assertEqual(obj.infotext_fields[1][1](p.extra_generation_params), presets.D)
            p.sd_model.forge_objects.unet = base
            obj.process_batch(p,False,presets.D)
            obj.process_before_every_sampling(p,False,presets.D)
            obj.postprocess_batch(p,False,presets.D,images=None)
            self.assertEqual(p.extra_generation_params,{})
            self.assertEqual(base.weight_wrapper_patches,{})

    def test_import_failure_is_visible_and_never_claims_application(self):
        mod, _ = entry()
        obj = mod.MossBlockTuneScript()
        p = fixture()
        notes = []
        p.comment = notes.append
        with patch.object(mod, '_load_host', side_effect=ImportError('no native host')):
            obj.process_before_every_sampling(p, True, presets.D)
        self.assertIn('Not applied', notes[0])
        self.assertIn(runtime.STATUS, p.extra_generation_params)
        self.assertNotIn(runtime.ENABLED, p.extra_generation_params)
