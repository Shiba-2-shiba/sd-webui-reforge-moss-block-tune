"""Validation and batch-local application; never edit model data in place."""

from dataclasses import dataclass, field
import logging
from uuid import uuid4

from . import presets

logger = logging.getLogger(__name__)
ENABLED = 'MOSS Block Tune Enabled'
PRESET = 'MOSS Block Tune Preset'
APPLICATION = 'MOSS Block Tune Application'
REVISION = 'MOSS Block Tune Revision'
STATUS = 'MOSS Block Tune Status'
SLG = 'MOSS Block Tune SLG'
_PREFIX = 'reforge.moss_block_tune.'
_STATE = '_reforge_moss_block_tune'
_FIELDS = (ENABLED, PRESET, APPLICATION, REVISION, STATUS, SLG)
_MISSING = object()


@dataclass
class Result:
    state: str
    reason: str = ''
    preset: str = ''
    expected: int = 0
    seen: set = field(default_factory=set)
    original_recipes: object = _MISSING
    recipe_override: dict | None = None


@dataclass(frozen=True)
class Scale:
    key: str
    factors: tuple
    shape: tuple
    seen: set

    def __call__(self, weight):
        import torch

        if (not isinstance(weight, torch.Tensor) or type(weight) not in (torch.Tensor, torch.nn.Parameter)
                or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                or weight.layout != torch.strided or tuple(weight.shape) != self.shape):
            raise RuntimeError(f'MOSS Block Tune expected dense floating weight for {self.key}')
        if all(f == 1 for f in self.factors):
            out = weight
        else:
            def mul(x, f):
                return x if f == 1 else (x.float() * f).to(x.dtype)
            if len(self.factors) == 1:
                out = mul(weight, self.factors[0])
            else:
                out = torch.cat([mul(x, f) for x, f in
                                 zip(weight.chunk(len(self.factors), dim=0), self.factors)], dim=0)
        self.seen.add(self.key)
        return out


def _reject(condition, reason):
    if condition:
        raise ValueError(reason)


def _related(key, path):
    return key == path or key.startswith(path + '.') or path.startswith(key + '.')


def _scope(p, sd_model, host):
    family = getattr(sd_model, 'family', None)
    _reject(getattr(family, 'name', None) != 'MOSSImage' or not host.applies(sd_model),
            'requires native MOSS-Image')
    _reject(bool(getattr(p, 'enable_hr', False) or getattr(p, 'is_hr_pass', False)),
            'Hires fix is not supported; disable Hires fix')
    for name in ('init_images', 'init_latent', 'image_mask', 'denoise_mask', 'reference_images',
                 'moss_ref_images', 'ref_images', 'edit_images', 'native_controlnets',
                 'first_frame', 'last_frame', 'video_latent'):
        value = getattr(p, name, None)
        if value is not None and (not isinstance(value, (str, list, tuple, dict)) or len(value)):
            raise ValueError(f'{name}: only text-to-image without references or ControlNet is supported')
    choice = host.chosen(p, family)
    _reject(not isinstance(choice, dict), 'could not verify effective reForge recipes')
    other = sorted(set(k for k, v in choice.items() if v is not None) - {'edit', 'enhancer', 'slg'})
    _reject(other, 'unqualified recipe(s): ' + ', '.join(other))
    return choice.get('slg') is not None


def _shape(module, name, width):
    shape = tuple(module.weight.shape)
    expected = 3 * width if name == 'qkv' else width
    _reject(len(shape) != 2 or shape[0] != expected or shape[1] <= 0
            or (name != 'ffn_down' and shape[1] != width),
            f'unexpected MOSS projection shape for {name}: {shape}')
    _reject(not callable(getattr(module.weight, 'is_floating_point', None))
            or not module.weight.is_floating_point(), f'unsupported parameter storage for {name}')
    return shape


def _prepare(base, patcher_type, model_type, preset):
    _reject(not isinstance(base, patcher_type), 'requires native ModelPatcher')
    native = base.model.diffusion_model
    _reject(not isinstance(native, model_type) or hasattr(native, '_orig_mod'),
            'requires an uncompiled native MOSS model')
    opts = base.model_options
    trans = opts.get('transformer_options', {})
    _reject(any(getattr(base, n, None) for n in ('hook_patches', 'is_multigpu_base_clone'))
            or any(getattr(base, n, None) is not None for n in ('current_hooks', 'forced_hooks'))
            or bool(getattr(base, 'additional_models', {}))
            or any(opts.get(k) is not None for k in
                   ('multigpu_thread_pool', 'sampler_calc_cond_batch_function', 'model_function_wrapper'))
            or any(trans.get(k) for k in ('patches_replace', 'optimized_attention_override'))
            or any(getattr(base, 'wrappers', {}).values())
            or any(getattr(base, 'injections', {}).values()), 'incompatible hook, SLG, compile, cache or multi-GPU patch')
    _reject(any(k.startswith(_PREFIX) for k in base.attachments), 'already prepared on this batch')
    _reject(len(native.layers) != 42 or native.latent_channels != 128, 'unexpected MOSS architecture')
    fused = 'qkv' in native.layers[0].proj
    widths = []
    expected_projections = {'qkv'} if fused else {'q','k','v'}
    for layer in native.layers:
        present = {'q','k','v','qkv'} & set(layer.proj.keys())
        _reject(present != expected_projections, 'mixed or incomplete MOSS QKV layout')
        heads, norm_shape = layer.num_heads, tuple(layer.q_norm.weight.shape)
        _reject(type(heads) is not int or heads <= 0 or len(norm_shape) != 1 or norm_shape[0] <= 0,
                'invalid MOSS head layout')
        widths.append((heads, norm_shape[0]))
    _reject(len(set(widths)) != 1, 'heterogeneous MOSS head layout')
    width = widths[0][0] * widths[0][1]
    result = Result('prepared', preset=preset)
    wrappers = {}
    for path, factors in presets.plan(preset, fused).items():
        root = 'diffusion_model.' + path
        _reject(any(_related(k, root) for k in base.object_patches), f'object patch conflicts at {root}')
        module = base.get_model_object(root)
        shape = _shape(module, path.rsplit('.', 1)[-1], width)
        _reject(not hasattr(module, 'weight_function') or not hasattr(module, 'bias_function'),
                f'unsupported native projection at {root}')
        for param, expected in [('weight', shape), ('bias', (shape[0],))]:
            value = getattr(module, param, None)
            if value is not None:
                key = root + '.' + param
                _reject(key in base.weight_wrapper_patches or tuple(value.shape) != expected,
                        f'conflicting wrapper or shape at {key}')
                wrappers[key] = Scale(key, factors, expected, result.seen)
    _reject(not wrappers, 'preset has no applicable wrappers')
    clone = base.clone()
    _reject(clone is base or clone.weight_wrapper_patches is base.weight_wrapper_patches
            or clone.attachments is base.attachments, 'ModelPatcher did not isolate wrapper state')
    for key, wrapper in wrappers.items():
        clone.add_weight_wrapper(key, wrapper)
    # Native clone weight comparison checks attachment keys, not the wrapper map alone.
    clone.set_attachments(_PREFIX + uuid4().hex, preset)
    result.expected = len(wrappers)
    return clone, result


def _restore_recipes(p, result):
    if (result is None or result.recipe_override is None
            or getattr(p, 'recipes', None) is not result.recipe_override):
        return
    if result.original_recipes is _MISSING:
        del p.recipes
    else:
        p.recipes = result.original_recipes


def cleanup_batch(p):
    result = getattr(p, _STATE, None)
    setattr(p, _STATE, None)
    _restore_recipes(p, result)
    return result


def _disable_slg(p, host, family, result):
    # The native pipeline resolves recipes immediately after the extension hook.
    # Use its per-request override, never mutate the caller's or family's mapping.
    result.original_recipes = getattr(p, 'recipes', _MISSING)
    current = None if result.original_recipes is _MISSING else result.original_recipes
    result.recipe_override = dict(current or {}, slg=None)
    p.recipes = result.recipe_override
    try:
        resolved = host.chosen(p, family)
        _reject(not isinstance(resolved, dict) or resolved.get('slg') is not None,
                'reForge did not honor the request-local SLG override')
    except Exception:
        _restore_recipes(p, result)
        raise


def clear_batch(p):
    cleanup_batch(p)
    for key in _FIELDS:
        p.extra_generation_params.pop(key, None)


def _skip(p, reason):
    text = 'Not applied: ' + reason
    p.extra_generation_params[STATUS] = text
    if callable(getattr(p, 'comment', None)):
        p.comment('MOSS Block Tune: ' + text)
    logger.warning('MOSS Block Tune: %s', text)
    return Result('skipped', reason)


def apply_request(p, enabled, preset, host, patcher_type, model_type):
    clear_batch(p)
    if enabled is not True or preset == 'off':
        return Result('off')
    try:
        _reject(not isinstance(preset, str) or preset not in presets.NAMES, 'unknown preset')
        sd = getattr(p, 'sd_model', None)
        slg_active = _scope(p, sd, host)
        objects = sd.forge_objects
        clone, result = _prepare(objects.unet, patcher_type, model_type, preset)
        if slg_active:
            _disable_slg(p, host, sd.family, result)
    except (ValueError, AttributeError, TypeError, KeyError, OSError) as exc:
        return _skip(p, str(exc))
    except Exception:
        logger.exception('MOSS Block Tune preparation failed')
        return _skip(p, 'unexpected preparation error; see the console')
    objects.unet = clone
    setattr(p, _STATE, result)
    return result


def finish_batch(p):
    result = cleanup_batch(p)
    if result is None:
        return
    if len(result.seen) != result.expected:
        _skip(p, f'not observed on all prepared projections ({len(result.seen)}/{result.expected})')
        return
    p.extra_generation_params.update({ENABLED: True, PRESET: result.preset, APPLICATION: 'static',
                                      REVISION: presets.REVISION, SLG: 'Off'})
    logger.info('MOSS Block Tune applied: %s (static, SLG off, %s wrappers)', result.preset, result.expected)


def restore_enabled(params):
    flag = params.get(ENABLED)
    return ((flag is True or flag == 'True') and params.get(PRESET) in presets.NAMES
            and params.get(APPLICATION, 'static') == 'static'
            and params.get(REVISION, presets.REVISION) == presets.REVISION
            and not params.get(STATUS))


def restore_preset(params):
    value = params.get(PRESET)
    return value if value in presets.NAMES else presets.D


def report_unavailable(p):
    clear_batch(p)
    return _skip(p, 'native reForge MOSS backend is unavailable; see the console')
