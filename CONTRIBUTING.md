# Contributing to PriX

Contributions are welcome: bug reports, new protocols or approximations, models, and documentation.

## Development installation

```bash
git clone https://github.com/mugurbil/prix.git && cd prix
python -m venv .venv && source .venv/bin/activate   # Python >= 3.10
pip install -e ".[torch]" pytest
```

## Tests

```bash
JAX_PLATFORMS=cpu python -m pytest tests -q                      # quick suite
PRIX_SLOW_TESTS=1 JAX_PLATFORMS=cpu python -m pytest tests -q    # full suite, as in CI on Python 3.12
python benchmarks/make_tables.py --check                         # generated docs/paper numbers are up to date
```

## Pull requests

1. Fork the repo and create your branch from `main`.
2. Add tests for new code. Protocol changes should be tested in every mode they affect
   (`prix.run(fn, world_size=2, mode=...)`), with both providers (`TFP` and `TTP`) where relevant.
3. If you change an API or a configuration option, update `docs/`.
4. Do not edit numbers in the docs or the paper by hand. They are generated from
   `benchmarks/results/*.json` by `benchmarks/make_tables.py`; commit the results file and rerun it.
5. Make sure CI passes.

## Issues

Use GitHub issues for bugs. Include the mode, the provider, the device (CPU, GPU or TPU) and a minimal
script that reproduces the problem.

## License

By contributing to PriX, you agree that your contributions will be licensed under the MIT license in
the [LICENSE](LICENSE) file.
