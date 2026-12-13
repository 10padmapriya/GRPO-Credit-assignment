# Run status — paused 2026-12-11 15:50 ET

User asked to start later. Colab stopped (0 usage).

## Saved locally (do not redo)

### R0 seed0 confirmatory — COMPLETE
- test **67.6%**, challenge **20.5%**, final dev 67.0%
- `runs/confirmatory/r0_seed0/` (logs, predictions, manifests, samples)
- model: `runs/confirmatory/r0_seed0/model/` (~1.2GB)
- pack: `results/colab/r0_seed0_small.tar`
- baseline warm-up test was 60.2%

### Warm-up
- `checkpoints/warmup-self-colab-800/`
- `data/warmup/self.jsonl` (800 fully correct)

## Incomplete (restart from here)

- **R2-scalar**: last attempt reached ~u39 before pause; no durable artifacts
- Then: R2-local → R3-local
- Then: planted-error eval, GSM8K, multi-seed if credits allow

## Resume checklist

1. `$HOME/.local/bin/colab new -s grpo-nlp --gpu T4`
2. Open printed `colab url` and leave that tab open + `caffeinate`
3. Upload source + warm-up checkpoint chunks
4. Start **R2-scalar → R2-local → R3** only (skip R0)
5. Download each `*_small.tar` (and model) immediately after pack
6. Balance at pause: ~17.1 compute units
