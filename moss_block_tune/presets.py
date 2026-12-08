"""Validated static projection factors, independent of the host and PyTorch."""

import json
import math
from pathlib import Path

IMAGE1 = 'image_1_individual_qkv'
IMAGE2 = 'image_2_global_qkv'
IMAGE3 = 'image_3_individual_qkv_partial'
D = 'image_2_b34_41_strength_image3_mix050'
C = 'image_2_global_v090'
REVISION = 'afm-181f227'
_VARIANTS = {
    C: (0, .9, None),
    'image_2_global_v100': (0, 1., None),
    'image_2_b34_41_v090': (34, .9, None),
    'image_2_b34_41_v100': (34, 1., None),
    'image_2_b34_41_strength100': (34, None, 1.),
    'image_2_b34_41_v100_strength100': (34, 1., 1.),
    D: (34, None, None),
}
NAMES = (IMAGE1, IMAGE2, IMAGE3, *_VARIANTS)
LABELS = {
    D: 'D｜バランス調整',
    C: 'C｜明暗差の調整候補',
    IMAGE3: 'Image 3｜元の色合いを保つ候補',
    'off': 'OFF｜無適用',
    IMAGE2: 'Image 2｜全体QKVの比較基準',
    IMAGE1: 'Image 1｜個別QKV',
    'image_2_b34_41_v090': 'A｜後半V 0.90',
    'image_2_b34_41_v100': 'B｜後半V 1.00',
    'image_2_global_v100': '検証用｜全体V 1.00',
    'image_2_b34_41_strength100': '検証用｜後半強度 1.00',
    'image_2_b34_41_v100_strength100': '検証用｜後半V・強度 1.00',
}
_DATA = Path(__file__).parent / 'data'


def validate(data):
    blocks = data.get('blocks')
    if (data.get('mode') != 'residual' or type(data.get('head')) not in (int, float)
            or data['head'] != 1 or not isinstance(blocks, list) or len(blocks) != 42):
        raise ValueError('Expected residual mode, unit head and 42 blocks')
    for i, row in enumerate(blocks):
        if not isinstance(row, dict) or type(row.get('block')) is not int or row['block'] != i:
            raise ValueError(f'Missing, duplicated or out-of-order block {i}')
        for name in ('q', 'k', 'v', 'strength'):
            x = row.get(name)
            if type(x) not in (float, int) or not 0 <= x <= 2 or not math.isfinite(x):
                raise ValueError(f'Invalid {name} multiplier at block {i}')
        for name in ('qkv_observed', 'strength_observed'):
            if type(row.get(name)) is not bool:
                raise ValueError(f'Invalid {name} at block {i}')


def load(name):
    if not isinstance(name, str) or name not in NAMES:
        raise ValueError('Unknown Block Tune preset')
    base = IMAGE2 if name in _VARIANTS else name
    data = json.loads((_DATA / f'{base}.json').read_text(encoding='utf-8'))
    if data.get('name') != base:
        raise ValueError('Preset file ID does not match')
    validate(data)
    if name != base:
        start, v, strength = _VARIANTS[name]
        target = load(IMAGE3)['blocks'] if name == D else None
        data.update(name=name, base_preset=base,
                    qkv_policy='Image 2 reference with explicit experimental overrides')
        for row in data['blocks'][start:]:
            if v is not None:
                row.update(v=v, qkv_observed=False)
            if strength is not None:
                row.update(strength=strength, strength_observed=False)
            if target is not None:
                row.update(strength=round((row['strength'] + target[row['block']]['strength']) * .5, 3),
                           strength_observed=False)
        validate(data)
    return data


def plan(name, fused):
    data = load(name)
    result = {}
    for row in data['blocks']:
        root = f"layers.{row['block']}.proj."
        qkv = {k:(row[k],) for k in ('q', 'k', 'v')}
        values = {'qkv': tuple(x[0] for x in qkv.values())} if fused else qkv
        values.update(o=(row['strength'],), ffn_down=(row['strength'],))
        result.update({root+k: v for k, v in values.items() if any(x != 1 for x in v)})
    if 'base_preset' in data:
        for path, factors in plan(data['base_preset'], fused).items():
            result.setdefault(path, (1.,) * len(factors))
    return result
