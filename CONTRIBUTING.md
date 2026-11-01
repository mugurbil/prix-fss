# Contributing to PriX

## Issues first

Please report bugs, documentation errors, wrong numbers and feature requests as
[GitHub issues](https://github.com/mugurbil/prix/issues). For bugs, include the mode, the provider,
the device (CPU, GPU or TPU) and a minimal script that reproduces the problem. Small fixes are made
by the maintainer from the issue, so you do not need to send a pull request for them.

## Pull requests

PriX accepts pull requests for **substantial, self-contained contributions**, for example:

- a new protocol or approximation from a paper, with tests and its benchmark results;
- reproducing or extending a paper's results with PriX (scripts, results files, docs);
- support for a new backend, transport or model family.

Please **open an issue to discuss the contribution before starting**, so we can agree on its scope.
Small pull requests (typos, refactors, style changes, one-line fixes) will usually be closed in favor
of an issue.

A pull request should:

1. Branch from `main` and pass CI.
2. Test every mode it affects (`prix.run(fn, world_size=2, mode=...)`), with both providers (`TFP` and
   `TTP`) where relevant.
3. Update `docs/` for any API or configuration change.
4. Never edit numbers in the docs or the paper by hand. They are generated from
   `benchmarks/results/*.json` by `benchmarks/make_tables.py`: commit the results file and rerun it.

## Development setup

```bash
git clone https://github.com/mugurbil/prix.git && cd prix
python -m venv .venv && source .venv/bin/activate   # Python >= 3.10
pip install -e ".[torch]" pytest

make test-changed                                                # tests relevant to your diff, as in PR CI
make test-quick                                                  # every test file, without the slow matrices
make test-full                                                   # everything, as CI requires before a release
python benchmarks/make_tables.py --check                         # generated numbers are up to date
```

## License

By contributing to PriX, you agree that your contributions will be licensed under the MIT license in
the [LICENSE](LICENSE) file.
