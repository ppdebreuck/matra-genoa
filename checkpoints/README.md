# Checkpoints

This repository does not ship large checkpoints in-tree. Public models are downloaded on demand and cached locally.

Hosted models:

- `Matra-Genoa-MPAS`
  [https://alexandria.icams.rub.de/data/matra_checkpoints/matra-v02.ckpt](https://alexandria.icams.rub.de/data/matra_checkpoints/matra-v02.ckpt)
- `Matra-Genoa-MP`
  [https://alexandria.icams.rub.de/data/matra_checkpoints/matraMP.ckpt](https://alexandria.icams.rub.de/data/matra_checkpoints/matraMP.ckpt)

Default behavior:

- `MatraGenoa()` downloads and caches `Matra-Genoa-MPAS`
- `MatraGenoa(model_name="Matra-Genoa-MP")` downloads and caches the MP model

Cache resolution order:

- `$MATRA_CACHE_DIR`
- `$XDG_CACHE_HOME/matra`
- `~/.cache/matra`

You can still bypass the hosted registry and load a local file path with `MatraGenoa.load_from_checkpoint(...)`.
