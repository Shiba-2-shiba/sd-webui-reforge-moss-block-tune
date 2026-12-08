# Static MOSS Block Tune Implementation Plan

> Use incremental red/green tests and verify before publishing.

Goal: port the proven preset definitions and static weight scaling without modifying the host or checkpoints. Spec: design.ja.md.

- [x] tests/test_extension.py: failing regression tests for ten presets, pinned input hashes, D/C/Image 3, fused and split output factors, unknown preset rejection, clone isolation, effective SLG selection, unsafe modes, status reset, and PNG Info restoration.
- [x] moss_block_tune/presets.py and three JSONs: portable validated plan derived from pinned tables; preserve identity overlay paths.
- [x] moss_block_tune/runtime.py: scale only validated dense floating tensors, validate all targets before touching a batch-local patcher clone, attach unique cache discriminator, and return explicit applied/skipped outcome.
- [x] scripts/moss_block_tune_ext.py: bind native reForge gate, UI and Infotext without installing dependencies or changing recipes. Exercise real ScriptRunner, host routing and images save/restore code contracts; clearly distinguish simulation from a live browser/GPU result.
- [x] README.md and NOTICE.md: install/rollback, pinned provenance, INT8 and LoRA validation, explicit distribution caveat. Verify tree before publishing. Update only the requested private main and never force push.
