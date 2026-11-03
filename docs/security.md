# Security, and what PriX is not

> [!WARNING]
> **Research prototype: not suitable for protecting real secrets.** Security is semi-honest, with a non-colluding dealer. Defaults: a real dealer process (`mpc.provider: "TTP"`, started by `prix.run`), cryptographic PRGs (`mpc.prng` / `mpc.fss_prg` = `"auto"`: AES-128 with AES-NI on CPU, otherwise ChaCha12) and 128-bit seeds from OS entropy. The insecure *simulated* dealer (`TFP`) runs only after an explicit opt-in, and `prix.security_profile()` reports it.

- **Threat model.** Semi-honest, dishonest-majority 2PC (and $N$-party additive sharing for the modes that do not use FSS; FSS protocols are 2-party only) in the preprocessing model. The dealer (TTP or offline dealer) and Fission evaluators are semi-honest third parties that must not collude with any party. `cfg.mpc.active_security` is a Beaver-consistency check, not malicious security.

## Correlated randomness (the dealer)

| Source | Config | Security |
|---|---|---|
| **TTP** (default) | `mpc.provider: "TTP"` | A separate dealer process (`TTPServer`, rank `world_size`) answers requests online. `prix.run` starts it automatically; multi-host deployments run `prix.serve(rank=world_size, ...)`. Each party expands only the stream it shares with the dealer. |
| **Offline dealer** | `mpc.dealer: true` (dealer process, `prix.dealer.Job`) or `mpc.dealer: "files"` (bundles loaded from files, no dealer process) | Bundles are generated before any input exists and replayed online ([Offline dealer](dealer.md)). |
| **Simulated dealer** (`TFP`) | `mpc.provider: "TFP"` **plus** an opt-in: `mpc.simulated_dealer: true`, provider `"TFP_INSECURE_SIMULATION"`, or `PRIX_SIMULATED_DEALER=1` | **Insecure.** Both parties derive the dealer's randomness from seeds they share, so each party can compute the other's masks, triples and FSS keys. Kept only to measure costs: its online rounds, bytes and computation equal a real dealer's (a regression test checks this). |

- `prix.init` **raises** for `TFP` with two or more parties unless one of the opt-ins is set; with the opt-in it logs a `PriX SECURITY WARNING`.
- A single party (`world_size=1`) silently uses `TFP`: there is nobody to hide its randomness from.
- **Static weights.** Real dealers never see the model. A layer with secret-shared static weights $[W]$ uses masked weights: the dealer deals shares of a random mask $[b]$ and the parties open $\delta = W - b$ **once per static weight** (a one-time setup cost that the simulated dealer does not have). Either party may own the weights (`.encrypt(src=0)` or `.encrypt(src=1)`).
- **Single use.** Offline bundles carry a random `bundle_id` that every party must agree on at `replay()`; bundles loaded from bytes or files are recorded in a persistent consumed-bundle ledger (`$PRIX_BUNDLE_LEDGER`, default `~/.cache/prix/consumed_bundles`), so a file cannot be replayed twice. `prix.preprocessing.record()` stores fresh randomness that its own dry run never used.
- **Key transfer.** The simulated dealer transfers no key material. Benchmark latencies under it include local key generation but not key transfer (`--online-only` / `prix.preprocessing` time the online phase alone); `prix.provider.get_preproc_stats()` reports the bytes a real dealer would send. SIGMA's published GPU latencies *include* key transfer; do not compare device-local PriX timings against them.

## PRGs

- **Stream PRG** (`cfg.mpc.prng`: triples, masks, PRZS) and **FSS tree PRG** (`cfg.mpc.fss_prg`: DPF/DCF keys) each resolve to one concrete tag:

  | Tag | Construction |
  |---|---|
  | `aes128-ni` | Stream: AES-128 in counter mode. FSS: fixed-key AES-128 in Matyas-Meyer-Oseas mode, $\mathrm{AES}_K(x) \oplus x$ (a correlation-robust hash; not Davies-Meyer). x86-64 AES-NI + AVX-512 VAES and ARM64 NEON Crypto kernels (`csrc/aes_prng.c`), OpenMP-parallel (`PRIX_AES_THREADS`, default `min(8, cores)`); in-`jit` draws call the same C kernel, so host and device streams agree. |
  | `chacha12` (FSS also `chacha8`, `chacha20`; `fss_prg_rounds`) | ChaCha with 128-bit keys; bit-identical NumPy and XLA versions. |
  | `siphash24` | SipHash-2-4 as a counter-mode PRF with the full 128-bit key (stream PRG only). |
  | `splitmix64` | **Not a PRG** (invertible mixer; a party could recover the other party's seeds or DPF keys). Refused by `prix.init`, the TTP and `prix.dealer.generate` unless `mpc.allow_insecure_prng: true` (debugging only). |
  | `auto` (default) | `aes128-ni` on the CPU backend when AES-NI is available, otherwise ChaCha12 (e.g. on GPU/TPU). |

- An **explicit** AES request without AES-NI raises; there is no silent fallback.
- All seeds (party, pairwise PRZS, global, TTP, dealer) are 128 bits from OS entropy.
- The parties exchange their resolved tags at `prix.init`: if every party asked for `auto` but they resolved differently, all fall back to ChaCha; otherwise a mismatch raises. Each party also sends its PRG profile to the TTP, which rejects mismatches. The resolved tags enter `prix.dealer.config_hash()`, so dealer and parties with different PRGs never match.
- The AES library is compiled on first use, named by a hash of its C source, into `$PRIX_CACHE_DIR`, `csrc/` or `~/.cache/prix`; a CPUID check runs before use.

## Truncation security

CrypTen-style local share truncation (`encoder.truncation: "crypten"`, `encoder.lut_indexing: "crypten"`, `encoder.int_div: "local"`) has each party truncate its share independently without communication. This fails with probability $|x|/2^{64}$ per element (causing catastrophic wrap-around of values) and leaks information through MSB correlations. Consequently, it is refused for two or more parties unless explicitly permitted with `mpc.allow_insecure_truncation: true` (only `crypten_paper` and `shaft_paper` presets use it). PriX's default configurations use secure interactive truncation (`[EGK+20]` TruncPr, `encoder.truncation: "egk"`).

## `prix.security_profile()`

Returns the security-relevant settings of the running session as a plain dict (benchmarks store it with every result):

| Key | Meaning |
|---|---|
| `provider` | `"TTP"`, `"TFP"`, or `"dealer"` (offline bundles) |
| `simulated_dealer` | `True` if the insecure simulated dealer provides the randomness |
| `insecure_truncation` | `True` if insecure CrypTen local truncation is permitted |
| `secure` | `False` if the simulated dealer, an insecure PRG, or insecure truncation is in use |
| `prng`, `prng_effective` | requested `cfg.mpc.prng` and its resolved tag |
| `fss_prg`, `fss_prg_effective`, `fss_prg_rounds` | requested `cfg.mpc.fss_prg`, its resolved tag, and the ChaCha rounds (or `None`) |
| `seed_bits` | PRG key size (128) |
| `local_truncation` | `True` if products are rescaled by local share truncation (`encoder.truncation: crypten`; the `crypten_paper` and `shaft_paper` presets) |
| `local_int_div` | `True` if `Array.div(int)` divides shares locally (`encoder.int_div` resolves to `"local"`) |
| `world_size` | number of computing parties |
| `aes` | AES-NI library info |
| `runtime` | `prix.launcher.runtime_env()`: core pinning, thread pools, transport, network emulation |

## Reproduced protocols that are weaker than PriX's defaults

- **Local share truncation** (SecureML; CrypTen's `div_`). Each party shifts its own share. Nothing is opened, but the ±1 rounding error and the rare wrap-around error depend jointly on the input and on that party's share, so the protocol is not simulatable, and once a result is revealed (for example, logits returned to the client) the errors leak information about the input. The `crypten_paper` and `shaft_paper` presets keep it (`encoder.truncation: crypten`) only to reproduce the published protocols, and only with `mpc.allow_insecure_truncation: true`; `security_profile()` reports it as `local_truncation`. `encoder.int_div: local` (and `auto` under those presets) divides shares the same way (`local_int_div`). Every other preset rescales with [EGK+20] `TruncPr` or SIGMA's `Pi^ARS`, whose errors depend only on the input and on dealer randomness that no party sees.
- **SHAFT's Fourier masks.** Upstream SHAFT opens `delta = x - t` with `t ~ U[0, P)` drawn as a real number and not reduced modulo the period, so every opening reveals the input to within one period (`P = 8` for GeLU, `16` for erf; audit #18, pinned in `tests/test_baselines.py`). PriX's `shaft` preset draws `t` uniformly from the whole ring and builds the trigonometric triples from `t mod P*2^f` (`P*2^f` must be a power of two), so the opened value is uniform, at the same cost.

## Other components

- **Transport.** Peer-to-peer TCP with a pickle-free wire format. Multi-host runs require a session secret of at least 16 characters, which authenticates every connection with a mutual HMAC-SHA256 handshake. Mutual TLS binds each certificate to its rank (CN/SAN `prix-rank-{rank}` or pinned fingerprints); the TTP is a rank too and needs its own certificate. TLS is optional but needed for anything beyond experiments ([Transports](transports.md#certificates--mutual-tls-reference)).
- **Hybrid HE linear layers** (`mode="hybrid_he"`, `prix.he`). Secure RNS-BFV backend: $N = 8192$, six 31-bit NTT primes ($\log_2 q \approx 186$), plaintext modulus $t = 2^l$ ($l = 45$ under FSS, 52 otherwise), every returned coefficient masked and flooded with 80 bits of statistical noise, keys/noise/masks from the OS CSPRNG. The server is rank 1, so models must be encrypted with `.encrypt(src=1)`. Each layer costs one HE round trip for all rows plus one secure comparison (the $\mathbb{Z}_t \to \mathbb{Z}_{2^{64}}$ lift), so the dealer is still needed for those comparison keys. The TenSEAL backend (`mpc.he_backend: "seal"`) is an insecure toy and is rejected. Settings: the `mpc.he_*` keys in [`prix/config/hybrid_he.yaml`](../prix/config/hybrid_he.yaml).
- **`prix.security.malicious_audit()` / `TranscriptAuditor`** is a transcript *consistency/debug check*. It offers **no protection against a malicious party**.
- **`prix.security.RSS3Share`** (3-party replicated sharing) is experimental and unused by the presets. It raises unless enabled with `PRIX_EXPERIMENTAL_RSS3=1` or `prix.security.enable_experimental_rss3()`. It supports dealerless 3PC `mul` and `matmul` (`@`) with Party-2-assisted wrap-corrected truncation (exact up to 1 ulp for all $|z| < 2^{62}$; `exact_trunc=False` selects the older ABY3 local truncation with failure probability $|z|/2^{63}$), plus `to_additive()` / `from_additive()` conversions and nonlinearities (`relu`, `ltz`, ` softmax`).
- **Fission.** The evaluator sees randomly *permuted*, not masked, plaintext values: for row-wise ops (softmax, LayerNorm) each row's multiset, under an independent column permutation per row; for elementwise ops the whole tensor's multiset. It computes in float64.
- **Input ranges.** LUT modes are exact only on their configured domains. The `default` preset sizes the softmax reciprocal from the sequence length and uses a range-extended, saturating `inv_sqrt` (variances in $[2^{-16}, 2^{16})$), but every other function's range is documented in [Modes & Configuration](modes_and_configuration.md#5-accuracy-and-valid-input-ranges) and is **not** checked at run time.
