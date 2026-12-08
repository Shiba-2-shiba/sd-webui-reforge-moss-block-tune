"""Always-visible native reForge entry point for static MOSS Block Tune."""

import logging
from pathlib import Path
import sys

import gradio as gr
from modules import scripts

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from moss_block_tune import presets, runtime

logger = logging.getLogger(__name__)


def _load_host():
    from comfy.ldm.moss_image.model import MOSSImage
    from comfy.model_patcher import ModelPatcher
    from modules_forge import native_pipeline

    return native_pipeline, ModelPatcher, MOSSImage


class MossBlockTuneScript(scripts.Script):
    def title(self):
        return 'MOSS Image Block Tune'

    def show(self, is_img2img):
        return False if is_img2img else scripts.AlwaysVisible

    def ui(self, is_img2img):
        if is_img2img:
            return []
        with gr.Accordion(label=self.title(), open=False, elem_id='moss_block_tune_panel'):
            enabled = gr.Checkbox(label='Block Tuneを有効化', value=False, elem_id='moss_block_tune_enabled')
            preset = gr.Dropdown(label='プリセット', value=presets.D,
                                 choices=[(label, key) for key, label in presets.LABELS.items()],
                                 elem_id='moss_block_tune_preset')
            gr.Markdown(value='**Block Tuneを適用する生成では、SLGを自動でオフにします。** ネイティブMOSSの参照画像なしT2I専用。'
                        'D：後半の残差強度を調整。C：全ブロックのVを0.90に変更。'
                        'Image 3：画像③の個別設定と補完値。Hires fix非対応。')
        self.infotext_fields = [(enabled, runtime.restore_enabled), (preset, runtime.restore_preset)]
        return [enabled, preset]

    def process_batch(self, p, enabled=False, preset=presets.D, **kwargs):
        runtime.clear_batch(p)

    def process_before_every_sampling(self, p, enabled=False, preset=presets.D, **kwargs):
        if enabled is not True or preset == 'off':
            runtime.clear_batch(p)
            return
        try:
            host = _load_host()
        except Exception:
            logger.exception('MOSS Block Tune could not import the native backend')
            runtime.report_unavailable(p)
            return
        runtime.apply_request(p, enabled, preset, *host)

    def postprocess_batch(self, p, enabled=False, preset=presets.D, **kwargs):
        runtime.finish_batch(p)

    def postprocess(self, p, processed, *args):
        runtime.cleanup_batch(p)
