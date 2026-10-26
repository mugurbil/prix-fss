# Cover letter (JMLR, Machine Learning Open Source Software track)

Dear Editors,

We submit **"PriX: A JAX Library for Private Transformer Inference with Secure Multi-Party Computation"** to the **Machine Learning Open Source Software (MLOSS)** track of JMLR.

- **Software:** PriX, version **TODO (e.g. 0.3.0, the release tagged for review)**
- **Repository:** https://github.com/mugurbil/prix (tag `vTODO`)
- **Package:** `pip install prix-jax` (PyPI)
- **License:** MIT (OSI-approved); every file of the `prix` package and the benchmark scripts carries the license header.
- **Documentation:** README, `docs/` (quickstart, API reference, modes and configuration, transports, security, benchmarks, provenance), seven numbered Colab notebooks under `examples/`.
- **Tests and CI:** `pytest tests` (unit, protocol-correctness, provider, transport and packaging tests) runs on every push via GitHub Actions; `benchmarks/make_tables.py --check` verifies that every documented number matches the versioned result files.

**Contribution.** PriX implements eight nonlinearity paradigms from the private-inference literature (CrypTen, PUMA-style piecewise polynomials, SHAFT, Curl, SIGMA, Wave, Fission and a combined default preset) behind one CrypTen-style API, compiles the protocols into XLA kernels for CPU and GPU, and accounts for online and preprocessing cost uniformly, so that published methods can be compared and combined without porting code between frameworks.

**Relation to other publications.** The underlying protocols are published (cited in the paper). A separate research paper that uses PriX as a testbed for a controlled comparison of these protocols is in preparation / under review at TODO; this submission describes the software only and does not overlap with that paper's protocol analysis. TODO: confirm wording and venue status before submitting.

**Community and usage.** TODO: GitHub stars / forks, PyPI downloads (pypistats), external users, issues or pull requests from others, courses or projects using PriX.

**Suggested reviewers** (no conflicts of interest): TODO, three to five people familiar with MPC frameworks for ML (e.g. developers of CrypTen, SPU/SecretFlow, MP-SPDZ, EzPC or TF-Encrypted), each with a one-line rationale.

Sincerely,
Mehmet Ugurbil
