import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from moss_block_tune import presets, runtime


class Presets(unittest.TestCase):
    def test_ten_pinned_presets(self):
        self.assertEqual(len(presets.NAMES), 10)
        self.assertEqual(list(presets.LABELS)[:3], [presets.D, presets.C, presets.IMAGE3])
        for filename, sha in {
            'image_1_individual_qkv.json': '159674b0ce4252ba8467e775f9e4af27eb1fbbe1b2d5bc13d7d401654ae41528',
            'image_2_global_qkv.json': '5f06e7ba95d34e95d800bb42f614ae4bdefe2f3dba0f2e8eb4e96bced31d442c',
            'image_3_individual_qkv_partial.json': '12932da0ba08bc8fa963ac669b8dda71b390ece73aa6a7c017d5dd32b877226f',
        }.items():
            self.assertEqual(hashlib.sha256((Path(presets.__file__).parent / 'data' / filename).read_bytes()).hexdigest(), sha)
        for name in presets.NAMES:
            self.assertEqual(len(presets.load(name)['blocks']), 42)

    def test_primary_presets(self):
        d = presets.load(presets.D)['blocks']
        self.assertEqual([r['strength'] for r in d[34:]], [1.05,1.05,1.075,.95,1.025,1,1,.975])
        self.assertTrue(all((r['q'], r['k'], r['v']) == (1.7,1,.8) for r in d))
        self.assertTrue(all(r['v'] == .9 for r in presets.load(presets.C)['blocks']))
        i = presets.load(presets.IMAGE3)['blocks']
        self.assertEqual([r[k] for k in ('q','k','v','strength') for r in [i[18]]], [1,1,1,1])
        self.assertFalse(i[18]['qkv_observed'])
        self.assertFalse(i[18]['strength_observed'])

    def test_paths_and_validation(self):
        self.assertEqual(len(presets.plan(presets.D, True)), 108)
        self.assertEqual(len(presets.plan(presets.D, False)), 150)
        self.assertEqual(presets.plan('image_2_global_v100', False)['layers.0.proj.v'], (1,))
        self.assertEqual(presets.plan(presets.D, True)['layers.0.proj.qkv'], (1.7,1,.8))
        for name in ['off', '../x', '']:
            with self.assertRaises(ValueError):
                presets.load(name)
        for value in (True, float('nan'), -1, float('inf'), 2.1):
            bad = presets.load(presets.D)
            bad['blocks'][0]['q'] = value
            with self.assertRaises(ValueError):
                presets.validate(bad)


@dataclass
class Weight:
    shape: tuple
    def is_floating_point(self):
        return True


class Model:
    def __init__(self, fused=True):
        modules = {'o': NS(weight=Weight((8,8))), 'ffn_down': NS(weight=Weight((8,12)))}
        modules.update({'qkv': NS(weight=Weight((24,8)))} if fused else {
            k: NS(weight=Weight((8,8))) for k in ['q','k','v']})
        for x in modules.values():
            x.weight_function, x.bias_function, x.bias = [], [], None
        self.layers = [NS(num_heads=2, q_norm=NS(weight=Weight((4,))), proj=dict(modules)) for _ in range(42)]
        self.latent_channels = 128


class Patcher:
    def __init__(self, fused=True):
        self.model = NS(diffusion_model=Model(fused))
        self.model_options = {'transformer_options': {}}
        self.attachments, self.object_patches, self.weight_wrapper_patches = {}, {}, {}
        self.patches = {'ordinary_lora': object()}

    def clone(self):
        out = Patcher()
        out.model, out.patches = self.model, self.patches.copy()
        out.model_options = {'transformer_options': dict(self.model_options['transformer_options'])}
        out.attachments = dict(self.attachments)
        out.weight_wrapper_patches = dict(self.weight_wrapper_patches)
        return out

    def get_model_object(self, target):
        _, _, idx, _, name = target.split('.')
        return self.model.diffusion_model.layers[int(idx)].proj[name]

    def add_weight_wrapper(self, key, wrapper):
        self.weight_wrapper_patches[key] = [wrapper]

    def set_attachments(self, key, value):
        self.attachments[key] = value


class Native:
    @staticmethod
    def applies(sd):
        return sd.family.sampling_mode == 'native'

    @staticmethod
    def chosen(p, family):
        return {'slg': {'single_layers': '22'}, 'edit': {'edit_format':'Moss-Image-Edit'}} | getattr(p, 'recipes', {})


def fixture(**fields):
    p = NS(sd_model=NS(family=NS(name='MOSSImage', sampling_mode='native'),
                       forge_objects=NS(unet=Patcher())), extra_generation_params={},
           **fields)
    return p


class Runtime(unittest.TestCase):
    def apply(self, p, enabled=True, preset=presets.D):
        return runtime.apply_request(p, enabled, preset, Native, Patcher, Model)

    def test_default_slg_is_off_only_during_tuned_sampling(self):
        p = fixture()
        base = p.sd_model.forge_objects.unet
        family = p.sd_model.family
        self.assertEqual(self.apply(p, False).state, 'off')
        self.assertEqual(self.apply(p, preset='off').state, 'off')
        self.assertIsNotNone(Native.chosen(p, family)['slg'])
        self.assertIs(p.sd_model.forge_objects.unet, base)
        result = self.apply(p)
        self.assertEqual(result.state, 'prepared')
        self.assertIsNone(Native.chosen(p, family)['slg'])
        result.seen.update(p.sd_model.forge_objects.unet.weight_wrapper_patches)
        runtime.finish_batch(p)
        self.assertEqual(p.extra_generation_params['MOSS Block Tune SLG'], 'Off')
        self.assertFalse(hasattr(p, 'recipes'))
        self.assertIsNotNone(Native.chosen(p, family)['slg'])

    def test_preserves_explicit_recipes_and_cleans_up_aborted_batch(self):
        old = {'slg': {'single_layers': '11'}, 'edit': None}
        p = fixture(recipes=old)
        base = p.sd_model.forge_objects.unet
        self.assertEqual(self.apply(p, preset=presets.C).state, 'prepared')
        self.assertEqual(p.recipes, {'slg': None, 'edit': None})
        self.assertEqual(old['slg'], {'single_layers': '11'})
        runtime.clear_batch(p)
        self.assertIs(p.recipes, old)
        p.sd_model.forge_objects.unet = base
        self.assertEqual(self.apply(p, preset=presets.IMAGE3).state, 'prepared')
        self.assertIsNone(Native.chosen(p, p.sd_model.family)['slg'])
        runtime.finish_batch(p)  # no wrapper calls: not a successful result
        self.assertIs(p.recipes, old)
        self.assertNotIn(runtime.ENABLED, p.extra_generation_params)

    def test_failed_preflight_or_ignored_override_never_changes_host(self):
        p = fixture(enable_hr=True)
        model = p.sd_model.forge_objects.unet
        self.assertEqual(self.apply(p).state, 'skipped')
        self.assertFalse(hasattr(p, 'recipes'))
        p.enable_hr = False
        old = p.recipes = {'slg': {'single_layers': '11'}}
        sticky_host = NS(applies=Native.applies, chosen=lambda *_: {'slg': {}})
        self.assertEqual(runtime.apply_request(p, True, presets.D, sticky_host, Patcher, Model).state, 'skipped')
        self.assertIs(p.recipes, old)
        self.assertIs(p.sd_model.forge_objects.unet, model)

    def test_lora_clone_preserved_and_no_premature_metadata(self):
        p = fixture(recipes={'slg':None})
        original = p.sd_model.forge_objects.unet
        result = self.apply(p)
        tuned = p.sd_model.forge_objects.unet
        self.assertIsNot(tuned, original)
        self.assertEqual(tuned.patches, original.patches)
        self.assertEqual(len(tuned.weight_wrapper_patches), 108)
        self.assertEqual(original.weight_wrapper_patches, {})
        self.assertEqual(original.attachments, {})
        self.assertNotIn(runtime.PRESET, p.extra_generation_params)
        runtime.finish_batch(p)
        self.assertNotIn(runtime.PRESET, p.extra_generation_params)
        self.assertIn('not observed', p.extra_generation_params[runtime.STATUS])
        # A second normal reForge batch begins with the original post-LoRA patcher.
        p.sd_model.forge_objects.unet = original
        self.apply(p, preset=presets.C)
        self.assertNotEqual(tuned.attachments.keys(), p.sd_model.forge_objects.unet.attachments.keys())
        p.sd_model.forge_objects.unet = original
        self.assertEqual(self.apply(p, False).state, 'off')
        self.assertEqual(p.extra_generation_params, {})

    def test_reject_conflicts_and_unsupported_scope(self):
        for fields in [{'enable_hr':True}, {'init_images':[object()]}, {'reference_images':[object()]},
                       {'recipes':{'slg':None,'easycache':{}}}, {'native_controlnets':[object()]}]:
            p = fixture(**({'recipes':{'slg':None}} | fields))
            original = p.sd_model.forge_objects.unet
            self.assertEqual(self.apply(p).state, 'skipped')
            self.assertIs(p.sd_model.forge_objects.unet, original)
        p = fixture(recipes={'slg':None})
        original = p.sd_model.forge_objects.unet
        original.object_patches['diffusion_model.layers.41'] = object()
        self.assertEqual(self.apply(p).state,'skipped')
        self.assertEqual(original.weight_wrapper_patches,{})
        self.assertIs(p.sd_model.forge_objects.unet,original)

    def test_img2img_other_family_and_unknown_preset(self):
        p = fixture(recipes={'slg':None})
        self.assertEqual(self.apply(p, preset='alien').state, 'skipped')
        p.sd_model.family.name = 'Anima'
        self.assertEqual(self.apply(p).state,'skipped')

    def test_png_info_missing_or_unknown_cannot_restore_on(self):
        self.assertFalse(runtime.restore_enabled({}))
        self.assertEqual(runtime.restore_preset({}), presets.D)
        for flag in ['False', False, None]:
            self.assertFalse(runtime.restore_enabled({runtime.ENABLED:flag, runtime.PRESET:presets.C}))
        self.assertFalse(runtime.restore_enabled({runtime.ENABLED:'True', runtime.PRESET:'unknown'}))
        self.assertTrue(runtime.restore_enabled({runtime.ENABLED:'True', runtime.PRESET:presets.C}))
        self.assertEqual(runtime.restore_preset({runtime.PRESET:presets.C}), presets.C)
        self.assertFalse(runtime.restore_enabled({runtime.ENABLED: True, runtime.PRESET:presets.C,
                                                  runtime.APPLICATION:'middle_30_70'}))
        self.assertFalse(runtime.restore_enabled({runtime.ENABLED: True, runtime.PRESET:presets.C,
                                                  runtime.REVISION:'unknown'}))


if __name__ == '__main__':
    unittest.main()
