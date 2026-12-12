# Security, and what PriX is not

> [!WARNING]
> **Research prototype: not suitable for protecting real secrets.** Security is semi-honest, with a non-colluding dealer. Defaults: a real online dealer process (`mpc.dealer: "online"`, started by `prix.run`), cryptographic PRGs (`mpc.prng` / `mpc.fss_prg` = `"auto"`: AES-128 with AES-NI on CPU, otherwise ChaCha12) and 128-bit seeds from OS entropy. The insecure *simulated* dealer (`mpc.dealer: "simulated"`) runs only after an explicit opt-in, and `prix.security_profile()` reports it.

- **Threat model.** Semi-honest, dishonest-majority 2PC (and $N$-party additive sharing for the modes that do not use FSS; FSS protocols are 2-party only) in the preprocessing model. The dealer (`"online"` or `"offline"`) is a semi-honest third party that must not collude with any party. `cfg.mpc.active_security` is a Beaver-consistency check, not malicious security.

## Correlated randomness (the dealer)

| Mode | Config | Security |
|---|---|---|
| **Online dealer** (default) | `mpc.dealer: "online"` | A separate dealer process (`OnlineDealerServer`, rank `world_size`) answers per-operation requests online. `prix.run` starts it automatically; multi-host deployments run `prix.serve(rank=world_size, ...)`. Each party expands only the stream it shares with the dealer. |
| **Offline dealer** | `mpc.dealer: "offline"` (dealer process `OfflineDealerServer`, `prix.dealer.Job`) or `mpc.dealer: "files"` (bundles loaded from files, no dealer process) | Bundles are generated before any input exists and replayed online ([Offline dealer](dealer.md)). |
| **Simulated dealer** | `mpc.dealer: "simulated"` **plus** an opt-in: `mpc.simulated_dealer: true` or `PRIX_SIMULATED_DEALER=1` | **Insecure.** Both parties derive the dealer's randomness from seeds they share, so each party can compute the other's masks, triples and FSS keys. Kept only to measure costs: its online rounds, bytes and computation equal a real dealer's (a regression test checks this). |

- `prix.init` **raises** for `mpc.dealer: "simulated"` with two or more parties unless an opt-in (`mpc.simulated_dealer: true` or `PRIX_SIMULATED_DEALER=1`) is set; with the opt-in it logs a `PriX SECURITY WARNING`.
- A single party (`world_size=1`) silently uses `SimulatedDealer`: there is nobody to hide its randomness from.
- **Static weights.** Real dealers never see the model. A layer with secret-shared static weights $[W]$ uses masked weights: the dealer deals shares of a random mask $[b]$ and the parties open $\delta = W - b$ **once per static weight** (a one-time setup cost that the simulated dealer does not have). Either party may own the weights (`.make_private(src=0)` or `.make_private(src=1)`).
- **Single use.** Offline bundles carry a random `bundle_id` that every party must agree on at `replay()`; bundles loaded from bytes or files are recorded in a persistent consumed-bundle ledger (`$PRIX_BUNDLE_LEDGER`, default `~/.cache/prix/consumed_bundles`), so a file cannot be replayed twice. `prix.dealer.record()` stores fresh randomness that its own dry run never used.
- **Key transfer.** The simulated dealer transfers no key material. Benchmark latencies under it include local key generation but not key transfer (`--online-only` / `prix.dealer` record & replay time the online phase alone); `prix.dealer.get_preproc_stats()` reports the bytes a real dealer would send. SIGMA's published GPU latencies *include* key transfer; do not compare device-local PriX timings against them.

## PRGs

- **Stream PRG** (`cfg.mpc.prng`: triples, masks, PRZS) and **FSS tree PRG** (`cfg.mpc.fss_prg`: DPF/DCF keys) each resolve to one concrete tag:

  | Tag | Construction |
  |---|---|
  | `aes128-ni` | Stream: AES-128 in counter mode. FSS: fixed-key AES-128 in Matyas-Meyer-Oseas mode, $\mathrm{AES}_K(x) \oplus x$ (a correlation-robust hash; not Davies-Meyer). x86-64 AES-NI + AVX-512 VAES and ARM64 NEON Crypto kernels (`csrc/aes_prng.c`), parallelized with OpenMP on Linux/x86 and ephemeral `pthreads` on macOS Apple Silicon (`PRIX_AES_THREADS`, default `min(8, cores)`); in-`jit` draws call the same C kernel, so host and device streams agree. |
  | `chacha12` (FSS also `chacha20`; `fss_prg_rounds`) | ChaCha with 128-bit keys; bit-identical NumPy, XLA, and Apple Silicon Metal (`csrc/metal_kernels.metal`) versions. |
  | `siphash24` | SipHash-2-4 as a counter-mode PRF with the full 128-bit key (stream PRG only). |
  | `auto` (default) | `aes128-ni` when the session computes on CPU or unified-memory Apple Silicon Metal and hardware AES is available, otherwise ChaCha12 (e.g. on CUDA/ROCm/TPU, or when negotiated with a CUDA/ROCm/TPU peer). |

- Only these tags are accepted. `prix.init`, `prix.set_mode`, the dealer server and `prix.dealer.generate` reject any other name, and a tag agreed with peers must be on the same allowlist.
- An **explicit** AES request without AES-NI raises; there is no silent fallback.
- All seeds (party, pairwise PRZS, global, dealer) are 128 bits from OS entropy.
- The parties exchange their resolved tags at `prix.init`: if every party asked for `auto` but they resolved differently, all fall back to ChaCha; otherwise a mismatch raises. Each party also sends its PRG profile to the online dealer (`OnlineDealerServer`), which rejects mismatches. The resolved tags enter `prix.dealer.config_hash()`, so dealer and parties with different PRGs never match.
- The AES library is compiled on first use, named by a hash of its C source, into `$PRIX_CACHE_DIR`, `csrc/` or `~/.cache/prix`; a CPUID check runs before use. Compiled XLA kernels are cached in a per-user `0700` directory (`$PRIX_CACHE_DIR/jax` or `~/.cache/prix/jax`); jit static arguments are public shapes, flags and bit widths, so no share, seed or weight is stored there.

## Truncation security

Local share truncation as in SecureML and CrypTen (`encoder.truncation: "crypten"`, `encoder.truncation: "local"`, `encoder.lut_indexing: "crypten"`) has each party shift its own share without communication. It fails with probability about $|x|/2^{64}$ per element (a catastrophic wrap-around), and both the wrap and the rounding are fixed by the secret together with one party's share, so the protocol is not simulatable. PriX rejects these settings unconditionally, in every preset and runtime option, and `encoder.lut_indexing` accepts only the interactive methods `exact`, `prob`, `wave` and `sigma`.

`encoder.truncation` selects the interactive truncation used for every product rescaling, `Array.div(int)` and exact non-deferred LUT shifts. Its choices realize these ideal functionalities:

| `encoder.truncation` | Protocol | Ideal functionality | Parties |
|---|---|---|---|
| `"prob"` (`<preset>_prob` variants) | Probabilistic `TruncPr` `[CdH10, EGK+20]` (1 round): open $x + r$, subtract the dealer's $[r \gg m]$ | Probabilistic truncation that also reveals a uniformly random cutoff $s \in \mathbb{Z}_{2^m}$ and rounds up iff $x \bmod 2^m \ge s$. TruncPr realizes it against a semi-honest adversary (Curl, [ePrint 2024/1127](https://eprint.iacr.org/2024/1127), Theorem 3.1). It does **not** realize the standard functionality with a hidden rounding coin, because the opened $x + r$ fixes the rounding bit (Li et al., [USENIX Security 2023](https://www.usenix.org/conference/usenixsecurity23/presentation/li-yun), Theorem 5.2.1). | any $N \ge 2$ |
| `"sigma_ars"` (`spline`, `sigma`, `fusefss`, `wave`, `grotto`) | SIGMA's faithful arithmetic right shift (1 round) with a local $2^{m-1}$ round-half-up offset on party 0 (FSS DCF) | Deterministic round-half-up $\lfloor (x + 2^{m-1}) / 2^m \rfloor$ with standard simulation-based security, for inputs within the shift's input gap ($|x| < 2^{62} - 2^{m-1}$) | 2 |
| `"sigma_ars_floor"` (`sigma_paper` variant) | SIGMA's faithful arithmetic right shift (1 round) without the half-ULP offset (FSS DCF) | Deterministic exact floor $\lfloor x / 2^m \rfloor$ (`EzPC`'s `TruncateType::TrFloor`) with standard simulation-based security, for inputs within the shift's input gap ($|x| < 2^{62}$) | 2 |
| `"step_ars"` / `"step_ars_floor"` | Fused 2-round $\Pi_{\mathsf{Trunc}}$: reuses the Round-1 opening $c = (x + 2^{62} [+ 2^{m-1}] + r) \bmod 2^{64}$ directly for an $m$-bit unsigned Step borrow (8.375 B/elem online, 128 B storage at $m = 16$, zero online PRGs) | Deterministic round-half-up $\lfloor (x + 2^{m-1}) / 2^m \rfloor$ (`step_ars`) or exact floor $\lfloor x / 2^m \rfloor$ (`step_ars_floor`) with perfect $\mathcal{F}_{\mathsf{dealer}}$-hybrid simulation security, for inputs within the 1-bit MSB gap ($|x| < 2^{62} - 2^{m-1}$ resp.\ $|x| < 2^{62}$) | any $N \ge 2$ |
| `"step_ars_sum"` / `"step_ars_sum_floor"` (`step`, `curl`, `poly`, `shaft`, `crypten`) | Fused 2-round $\Pi^{\mathsf{sum}}_{\mathsf{Trunc}}$ (weighted chunk sums mod $2^{L_{\max}}$; 8.50 B/elem online, 104.5 B storage at $m = 16$, zero online PRGs) | Same deterministic round-half-up / exact-floor functionality and perfect $\mathcal{F}_{\mathsf{dealer}}$-hybrid simulation security as `"step_ars"` / `"step_ars_floor"` | any $N \ge 2$ |
| `"step_ars_3r"` / `"step_ars_3r_floor"` | Fused 3-round $\Pi^{(3)}_{\mathsf{Trunc}}$ ($\mathbb{F}_2$ monomials + 1 daBit; 8.75 B/elem online, 72.125 B storage at $m = 16$, zero online PRGs) | Same deterministic round-half-up / exact-floor functionality and perfect $\mathcal{F}_{\mathsf{dealer}}$-hybrid simulation security as `"step_ars"` / `"step_ars_floor"` | any $N \ge 2$ |
| `"step_tele"` / `"step_tele_bits"` / `"step_tele_4"` / `"step_tele_2"` | 1-round Telescoping-Step probabilistic ARS: open $c = (x + 2^{62} + r) \bmod 2^{64}$, then evaluate a dealer-masked chunk telescoping table with hidden independent coins (8 B/elem online, zero online PRGs; storage at $m = 16$: 152 B for `step_tele`/`step_tele_bits`, 504 B for `step_tele_4`, 4104 B for `step_tele_2`) | **Standard** probabilistic truncation functionality with hidden independent coins: unbiased ($\mathbb{E}[y] = x / 2^m$) for all $m \ge 2$ ($C \ge 2$; deterministic exact floor $\lfloor x / 2 \rfloor$ at $m = 1$), error statistically independent of the opening $c$, bounded $|E - x_{\mathrm{lo}}/2^m| \le C/2$ (and strict $\{0, 1\}$ error for `step_tele_2`), with perfect $\mathcal{F}_{\mathsf{dealer}}$-hybrid simulation security for $|x| < 2^{62}$ | any $N \ge 2$ |

LUT indexing has its own setting. `encoder.lut_indexing: "exact"` uses fused 2-round $\Pi^{\mathsf{sum}}_{\mathsf{Trunc}}$ (or $\Pi_{\mathsf{Trunc}}$ under `step_ars*`, 3-round under `step_ars_3r*`, and TruncPr + remainder comparison under `gmw`), and `"wave"` and `"sigma"` are deterministic FSS protocols, so all three output the exact floor and meet the standard definition whichever `encoder.truncation` is set. `lut_indexing: "prob"` (`curl_prob`, `crypten_prob`, `shaft_prob`, `poly_prob`) inherits TruncPr's functionality.

Every product, LUT and power-gate output truncation meets the standard definition under `truncation: "sigma_ars"` or `"sigma_ars_floor"` (2 parties), `"step_ars"` / `"step_ars_floor"` / `"step_ars_sum"` / `"step_ars_sum_floor"` / `"step_ars_3r"` / `"step_ars_3r_floor"` (deterministic, any $N \ge 2$ parties), or `"step_tele"` / `"step_tele_bits"` / `"step_tele_4"` / `"step_tele_2"` (unbiased probabilistic with hidden independent coins, any $N \ge 2$ parties) with `lut_indexing` set to `"exact"`, `"wave"` or `"sigma"`, as in every preset (`mode="spline"`, `"sigma"`, `"fusefss"`, `"wave"`, `"grotto"`, `"step"`, `"curl"`, `"poly"`, `"shaft"` and `"crypten"`), whose gates read the full-precision opened input (likewise `step_spline` 3-round $\mathbb{F}_2$ and `step_spline_2r` exact 2-round Ring gates, which apply zero local shifts). Coarse-indexed or reduced-precision `spline`, `fusefss`, `step_spline` (under `truncation: "prob"`), and `step_prob` (`step_y0_gate` for activations/`exp` and `step_y0_multi_gate` for range-extended `inv_sqrt`/`reciprocal`) gates (`spline_frac_bits < f`, `spline_poly_bits < f`, `dmpf_poly_bits < f`, or `matmul_defer_shift: True`, as in the variants `spline_prob`, `fusefss_prob`, and `step_prob`) shift their opened masked input $\hat{x} = x + r$ locally before polynomial/LUT evaluation, which reveals the sub-ULP carry cutoff from $\hat{x}$ in the same way as `TruncPr`: their outputs depend on the masks, and they realize only Curl's cutoff-revealing functionality.

## `prix.security_profile()`

Returns the security-relevant settings of the running session as a plain dict (benchmarks store it with every result):

| Key | Meaning |
|---|---|
| `dealer` | `"online"`, `"offline"`, `"files"`, or `"simulated"` |
| `simulated_dealer` | `True` if the insecure simulated dealer (`mpc.dealer: "simulated"`) provides the randomness |
| `plaintext_transport` | `True` if TCP runs between hosts without TLS (`tls=False`) |
| `tls_verify_rank` | `False` if mutual-TLS rank binding was disabled (`verify_rank=False`) |
| `he_linear`, `he_insecure_toy` | whether RNS-BFV HE linear layers are active and whether insecure toy HE parameters are enabled |
| `inproc_transport` | `True` when running inside the single-process threaded simulator `prix.simulate()` (shared address space, debug/development only) |
| `deterministic_seed` | `True` when `prix.simulate(..., seed=...)` replaced OS-entropy seeds with a deterministic debug seed |
| `plaintext_diff` | `True` while `prix.diagnostics.compare_plaintext()` / `diff_plaintext()` is revealing intermediate layer shares |
| `trace_comm` | `True` when `debug.trace_comm` / `PRIX_TRACE_COMM=1` attaches callsite metadata to collectives for desync diagnostics |
| `ring_probe`, `range_probe`, `debug_mode` | `True` if any debug/calibration probe that reconstructs secrets is enabled |
| `secure` | `False` if the simulated dealer, plaintext multi-host TCP, disabled TLS rank verification, insecure toy HE parameters, `inproc_transport`, `deterministic_seed`, `plaintext_diff`, or any secret-reconstructing debug/range probe is active |
| `prng`, `prng_effective` | requested `cfg.mpc.prng` and its resolved tag |
| `fss_prg`, `fss_prg_effective`, `fss_prg_rounds` | requested `cfg.mpc.fss_prg`, its resolved tag, and the ChaCha rounds (or `None`) |
| `seed_bits` | PRG key size (128) |
| `world_size` | number of computing parties |
| `aes` | AES-NI / ARMv8 Crypto library info (OpenMP/pthreads, threads) |
| `metal` | Apple Silicon Metal/Accelerate library and GPU device info (`{}` when not loaded) |
| `runtime` | `prix.runtime.runtime_env()`: core pinning, thread pools, transport, network emulation, active accelerator |

## Reproduced protocols that are weaker than PriX's defaults

- **Local share truncation.** SecureML and CrypTen shift each party's share independently without communication, so the error depends jointly on the input and the shares and the protocol is not simulatable. PriX's `crypten` preset uses interactive truncation instead ([Truncation security](#truncation-security)).
- **SHAFT's Fourier masks.** Upstream SHAFT opens `delta = x - t` with `t ~ U[0, P)` drawn as a real number and not reduced modulo the period, so every opening reveals the input to within one period (`P = 8` for GeLU, `16` for erf; pinned in `tests/test_baselines.py`). PriX's `shaft` preset draws `t` uniformly from the whole ring and builds the trigonometric triples from `t mod P*2^f` (`P*2^f` must be a power of two), so the opened value is uniform, at the same cost.

## Other components

- **Transport.** Peer-to-peer TCP with a pickle-free wire format. Single-host exemptions apply strictly to loopback interfaces (`127.0.0.0/8`, `::1`, `localhost`), so non-loopback local NIC/LAN addresses and wildcard `PRIX_BIND_HOST` cannot bypass multi-host checks. Multi-host runs require a session secret of at least 16 characters, which authenticates every connection with a mutual HMAC-SHA256 handshake. Mutual TLS binds each certificate to its rank (CN/SAN `prix-rank-{rank}` or pinned fingerprints); the dealer is a rank too and needs its own certificate. Multi-host runs require TLS; `tls=False` opts in to plaintext for cost measurements on a trusted isolated network and is reported by `prix.security_profile()` ([Transports](transports.md#certificates--mutual-tls-reference)).
- **Hybrid HE linear layers** (`mpc.he_linear: True` on a 2-party preset, `prix.he`). Secure RNS-BFV backend: $N = 8192$, six 31-bit NTT primes ($\log_2 q \approx 186$), plaintext modulus $t = 2^l$ ($l = 45$ under FSS, 52 otherwise), every returned coefficient masked and flooded with 80 bits of statistical noise, keys/noise/masks from the OS CSPRNG. The server is rank 1, so the model must be secret-shared with `.make_private(src=1)`. Each layer costs one HE round trip for all rows plus one secure comparison (the $\mathbb{Z}_t \to \mathbb{Z}_{2^{64}}$ lift), so the dealer is still needed for those comparison keys. Settings: the `mpc.he_*` keys in [`prix/config/default.yaml`](../prix/config/default.yaml).
- **`prix.diagnostics.security.malicious_audit()` / `TranscriptAuditor`** is a transcript *consistency/debug check*. It offers **no protection against a malicious party**.
- **Input ranges.** LUT modes are exact only on their configured domains. The `spline` preset sizes the softmax reciprocal from the sequence length and its `inv_sqrt` gate is accurate on $[2^{-16}, 2^{16})$ and saturates above, and `sigma`'s 13-bit floating-point `inv_sqrt` table covers every positive input, but every other function's range is documented in [Modes & Configuration](modes_and_configuration.md#5-accuracy-and-valid-input-ranges) and is **not** checked at run time.
