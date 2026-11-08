# Security-audit plan for PriX (MPC/FSS/HE Transformer inference in JAX)

> [!NOTE]
> Code facts below come from reading the PriX tree on branch `security` at HEAD `74eaa4b` (2026-11-07). Since then on `main` (`4791537` + local TCP hardening): multi-host TCP requires mutual TLS (`8f95eaa`) and strictly validates loopback bind hosts (`tcp_communicator.py`); [`test_security.py`](../../tests/test_security.py) adds dealer/party view & cost-equality tests (`7b05084`); and runtime `assert`s in `ttp.py`/`evaluator.py` were replaced with exceptions (`d5f441b`). Items marked `LEAD` remain leads from the `74eaa4b` snapshot unless noted (e.g., `wire.decode` `ndim` bounds remain open). See [`../prix_codebase_audit_approach.md`](../prix_codebase_audit_approach.md).

Items marked LEAD are suspicious spots to verify. They are not confirmed bugs. Web sources were gathered with a limited search budget, and several primary documents (the USENIX'23 slides as text, the official GHSA pages) could not be read in full. Those limits are listed under Gaps.

## Q1. Which vulnerability classes recur in MPC/FHE/FSS implementations, and what do real findings show?

### Takeaway
Published MPC/FHE incidents fall into four groups. (a) Memory-safety and DoS bugs in message parsing (MP-SPDZ 2024 CVEs). (b) Protocol-level leakage that "secure" designs inherit from shortcuts, such as probabilistic or local truncation, unreduced masks (SHAFT, which PriX already found), and missing checks. (c) Decryption-oracle and noise-flooding key-recovery attacks on FHE (SEAL, OpenFHE, Lattigo, 2024-2026). (d) Implementation mistakes in sub-proofs or randomness that well-known audits had flagged years earlier and that nobody fixed (TSSHOCK, BitForge in threshold ECDSA). For PriX, the classes most likely to matter are reuse of correlated randomness, leakage via the transport/dealer/evaluator, truncation leakage, wire-parser robustness, and HE circuit privacy.

### Cited Findings
- **Message-parsing memory bugs in MPC frameworks.** MP-SPDZ 0.3.8 received several advisories on 2024-05-07. CVE-2024-33781 / GHSA-9g7g-rfw9-5xff is a stack overflow in `octetStream::get_bytes` that a crafted message can trigger, a DoS scored 7.5 by one aggregator. CVE-2024-33782 / GHSA-4g9w-6f9w-cjc7 is a stack buffer overflow. CVE-2024-33780 and CVE-2024-33783 are SEGVs in the `SilentPprf` / `SilentMultiPprfReceiver::expand` code, reported via a "FudanMPL vulnerabilities" repository. — [CIRCL GHSA-9g7g](https://db.gcve.eu/vuln/ghsa-9g7g-rfw9-5xff), [CIRCL GHSA-4g9w](https://cve.circl.lu/vuln/ghsa-4g9w-6f9w-cjc7), [GHSA-mwc7](https://vulnerability.circl.lu/vuln/ghsa-mwc7-2pw4-jqc9), [CVE-2024-33783](https://feedly.com/cve/CVE-2024-33783). The details come from aggregators. I did not read the official GHSA pages.
- **Implementation flaws in MPC sub-protocols, where old audit findings went unfixed.** TSSHOCK (Verichains, Black Hat USA 2023) broke threshold-ECDSA wallets, including BNB Chain's tss-lib, through implementation mistakes in the `dlnproof` range-proof subprotocol. Verichains notes that related CVEs (CVE-2023-26556/26557) had been reported four years earlier in tss-lib's own security audit. — [Verichains TSSHOCK](https://www.verichains.io/tsshock/), [BH whitepaper](https://i.blackhat.com/BH-US-23/Presentations/US-23-Nguyen-TSSHOCK-Breaking-MPC-Wallets-wp.pdf)
- BitForge (Fireblocks, 2023) affected GG18/GG20 and Lindell17 2PC. In Lindell17 the attacker extracts the whole key after about 200 signing attempts. — [Threshold Network blog](https://blog.threshold.network/bitforge-and-tsshock), [BleepingComputer](https://www.bleepingcomputer.com/news/cryptocurrency/new-bitforge-cryptocurrency-wallet-flaws-lets-hackers-steal-crypto/amp/). Accounts of which vendors are affected conflict, and they are vendor claims ([Blockdaemon](https://www.blockdaemon.com/blog/bitforge-and-tsshock-vulnerabilities-do-not-apply-to-blockdaemon-institutional-wallet-or-mpc-offerings), [Web3Auth](https://blog.web3auth.io/web3auths-response-to-recent-attacks-on-mpc-protocols-tsshock-bitforge/)). The lesson for PriX: track every past audit item, such as PriX's own "audit #18" and "audit 2027 numerics #2" comments, until a regression test closes it.
- **Weak randomness in an MPC/PPML framework.** Safety DB lists a weak-randomness issue in the `secretflow` package, v0.6.7 (PVE-2022-49725), plus dependency CVE bumps (onnx/protobuf/wheel). — [Safety DB secretflow](https://data.safetycli.com/packages/pypi/secretflow/vulnerabilities), [PVE-2022-49725](https://data.safetycli.com/vulnerabilities/PVE-2022-49725/49725). SPU's repo has a SECURITY.md but I found no published SPU advisories. — [secretflow/spu security](https://github.com/secretflow/spu/security)
- **Leakage and errors in truncation.** The CrypTen paper states that its truncation errs with probability (encoded value)/Q. — [CrypTen paper](https://arxiv.org/pdf/2109.00984)
- USENIX Security 2023 slides (Li Yun et al.) describe a "hidden security issue in probabilistic truncation protocols". They list SecureML [MZ17] and later protocols as affected, and tie the issue to the 1-bit rounding error being sampled probabilistically. — [USENIX'23 slides](https://www.usenix.org/system/files/sec23_slides_li-yun.pdf). This claim comes from the search snippet. I could not extract the PDF text.
- Zhou, Zhang et al. (AAAI) analyze the carry-bit error e0 and the failure error e1 in probabilistic truncation, and propose a deterministic alternative. — [AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/download/34458/36613). Zbudila, Abidin and Preneel attack the MaSTer truncation protocol. — [ePrint 2025/773](https://eprint.iacr.org/2025/773)
- **Malicious-party / covert attacks on "passively secure" PPML.** One paper models MPC as an arithmetic black box in which the adversary can add error after each fixed-point multiplication, and builds covert training attacks on it. This matters for how PriX words its semi-honest claim. — [arXiv 2505.17092](https://arxiv.org/pdf/2505.17092)
- **Key recovery against FHE libraries in the decryption-oracle model (IND-CPA-D).** Li and Micciancio (Eurocrypt 2021) defined IND-CPA-D. A CRYPTO 2024 paper (ePrint 2024/116) gives passive key-recovery attacks on BFV, BGV and TFHE in SEAL, OpenFHE, Lattigo (including threshold) and TFHElib, each taking minutes to about an hour. — [ePrint 2024/116](https://eprint.iacr.org/2024/116.pdf), [artifact](https://artifacts.iacr.org/crypto/2024/a11/readme.html)
- Guo et al. (USENIX Security 2024) recover keys in OpenFHE CKKS by defeating noise flooding that relies on non-worst-case noise estimates. — [USENIX'24](https://usenix.org/system/files/sec24summer-prepub-822-guo.pdf). Choe, Kang and Stehlé (CCS 2026) fully recover OpenFHE keys in minutes to hours. — [ePrint 2026/2546](https://eprint.iacr.org/2026/2546). Santato and Zanotto (2026) show that PEGASUS is not IND-CPA-D secure and attack OpenFHE's CKKS-to-FHEW switching. — [ePrint 2026/285](https://eprint.iacr.org/2026/285). Zellic has a practitioner overview. — [Zellic FHE attacks](https://www.zellic.io/blog/fhe-security-attacks)
- **Deserialization in ML stacks.** Pickle-based model loading is a common RCE vector. `torch.package` `load_pickle()` RCE, the lmdeploy `torch.load` RCE, and a memory-corruption CVE in PyTorch's `weights_only` unpickler (CVE-2026-24747) are examples. Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`. — [CVE-2025-67729](https://corgea.com/advisories/vulnerabilities/CVE-2025-67729), [CVE-2026-24747](https://corgea.com/advisories/vulnerabilities/CVE-2026-24747), [PYSEC-2026-1578](https://osv.dev/vulnerability/PYSEC-2026-1578)
- **Leakage that PriX already found in a reproduced protocol.** Upstream SHAFT opens `delta = x - t` with `t ~ U[0,P)` not reduced modulo the period, so it reveals x to within one period (PriX audit #18). PriX documents that it removed CrypTen/SecureML local truncation as non-simulatable. — [`docs/security.md`](../../docs/security.md)

### Inferences
- PriX's vulnerability classes, ranked by likely impact and novelty:
  1. Reuse or mis-pairing of correlated randomness: bundles, PRZS, masked-weight `b`, DPF/DCF keys.
  2. Plaintext or shares leaking to the wrong party: the dealer sees inputs, the evaluator sees too much, or shares cross the network unencrypted.
  3. Truncation and opened-value leakage, where an opened value is not uniform. This is the SHAFT and probabilistic-truncation pattern.
  4. PRG seeding, key size and stream separation, including identical AES-NI and ChaCha streams across host and device.
  5. Wire-format and ctypes memory safety, by analogy with MP-SPDZ's `octetStream`.
  6. HE circuit privacy and noise flooding, by analogy with the IND-CPA-D literature.
  7. Transport authentication (HMAC handshake, TLS rank binding).
  8. Timing side channels in C kernels. This ranks low under PriX's semi-honest network threat model.
  9. Supply-chain issues: cloudpickle, torch, jax, gcc-compiled C.
- The TSSHOCK story suggests PriX should keep a machine-checkable register of findings, one test per closed audit item. PriX already does this informally ("audit #18" pinned in `tests/test_baselines.py`).

### Gaps
- I found no public third-party audit report (Trail of Bits, NCC or Least Authority) for CrypTen, SPU, EMP, TF-Encrypted or MP-SPDZ in this search budget. The searches returned only threshold-ECDSA material. A targeted search of each firm's public-reports GitHub repo is still needed.
- I could not read the text of the Li Yun et al. USENIX'23 paper, so the exact leakage condition is unverified.
- I found no source on FSS/DCF implementation bugs (for example in SIGMA, Orca or LLAMA). The search returned nothing relevant.
- I did not confirm whether CrypTen's `crypten.load` uses unsafe `torch.load`.

## Q2. Which PriX files and functions belong to each class, and which spots look suspicious?

### Takeaway
PriX already has several defenses in code: a pickle-free wire format, a rank-bound mTLS plus HMAC handshake, a bundle-id exchange plus an O_EXCL ledger, masked static weights, CSPRNG evaluator masks, and per-row Fission permutations. The leads worth verifying are these. Non-TLS multi-host TCP authenticates only the handshake. The ledger is local to one host. The EGK TruncPr implementation should be checked against the probabilistic-truncation critique. The AES C library has unchecked `malloc` and `int` counters. HE noise-flooding and test-seed paths need review. `pickle.loads` in the launcher needs its trust boundary confirmed.

### Cited Findings (code map; sources are local files relative to repo root)

- **Correlated-randomness reuse and single use.**
  - `prix/preprocessing.py`: rank 0 draws `bundle_id = secrets.token_hex(16)` (line ~409). `_check_bundle_id` makes all parties exchange the id and raise on a mismatch. `_ledger_consume` creates `~/.cache/prix/consumed_bundles/<bid>.r<rank>` with `O_CREAT|O_EXCL`, mode 0600 (lines 520-545). `pre._persisted = True` marks bundles loaded from bytes/files (line ~749).
  - `prix/dealer.py`: `setup_id` and per-inference `bundle_ids` come from `secrets.token_hex(16)` (lines 405-407, 534-535).
  - `prix/provider/ttp.py`: `weight_mask` / `_weight_masks` (lines ~904-1161) and `_weight_delta` (line 389) open `Delta = W - b` once per static weight.
  - LEAD (ledger scope): the ledger is per-user and per-host. Deleting `~/.cache/prix`, setting `$PRIX_BUNDLE_LEDGER`, or replaying in a fresh container defeats it. Bundles that stay in memory (`record()` without persistence) skip the ledger. This is consistent with a semi-honest model but should be documented. Also confirm the ledger entry is written before any online message that depends on the bundle, so a crash cannot leave a bundle replayable after partial use.
  - LEAD (Delta reuse): confirm that `b` is never re-dealt for the same `wid` across sessions or re-sharding while `Delta` stays the same. Two different `b` values against the same W would leak nothing, but the same `b` against two different W (for example after a weight update in `prix/optim`) leaks `W1 - W2`.
- **Dealer seeing inputs.**
  - `prix/provider/ttp.py` (`TTPServer` request handlers, `ttp_request` ~795) and `prix/dealer.py`. `tests/test_dealer.py` covers masked static weights, with the docstring "the dealer never sees the model".
  - LEAD: I found no generic test that tracks taint through the dealer, checking that no TTP request payload depends on secret inputs. Q4 proposes one.
- **Fission evaluator leakage.**
  - `prix/approximations/dispatch.py::permute_reveal_evaluate_share` (line 73), `_fresh_perm_np` (line 37, drawn from the jointly seeded "global" generator), and `_fresh_row_perms_np` (line 52). That last function fixed a shared column permutation that leaked `X X^T` (the comment cites "audit 2027 numerics #2").
  - `prix/evaluator.py`: `_csprng_ring_elements` draws output masks from `os.urandom` (line 212). `evaluator_request` (line 100) sends both parties' shares to the same evaluator by design.
  - The residual leakage is documented: the per-row multiset and the float64 values. Prior project notes flag an open "Fission attack" paper item.
  - LEAD: check what metadata goes into the request (`scale`, `array_size`, `**kwargs` such as a softmax mask or causal structure). Check also whether tensor shape across calls lets the evaluator link rows between layers.
- **PRGs and seeding.**
  - `prix/random.py`: `secrets.token_bytes(SEED_BITS//8)` (line 194). The AES C library is built with `gcc -O3` via `subprocess` (lines ~260-295).
  - `prix/csrc/aes_prng.c` (1778 lines): AES-CTR (`aes128_ctr_range`, the VAES variant), MMO tree PRG, DCF/VDCF/spline evaluation.
  - `prix/he/bfv.py`: uses `os.urandom`, but a "deterministic SHAKE-256 stream is used" with an explicit insecure test seed (lines ~51, 117-138).
  - `prix/he/seal.py`: `secrets.randbelow` (the toy backend, which PriX rejects).
  - `prix/nn/module.py:26`: `jax.random.PRNGKey(0)` for parameter init. This is plaintext init, not secret randomness, but confirm it never feeds shares or masks.
  - LEAD: confirm the AES-CTR counter domain is separated across streams (TTP, PRZS, global, per-device shards) and that `start_offset` arithmetic cannot wrap or overlap between `jit` and host draws. Confirm `bfv.py`'s test seed is unreachable from config or env.
- **AES C library memory safety.**
  - `aes_prng.c` lines 933-935 `malloc` `tree_s`, `tree_t` and `beta` without NULL checks. Lines ~1244-1323 use `int n_nodes`, `int n_edges` and `int nd` counters, which overflow for large J or n. `clamp_idx` (line 413) suggests that out-of-range indices are clamped silently instead of rejected.
  - `prix/fss/primitives.py` calls `lib.prix_aes128_vdcf_eval` and `prix_aes128_spline_eval` through ctypes (lines 743, 826).
  - `tests/test_security.py::TestAESLibrary::test_invalid_arguments_are_rejected` exists. Check its coverage against every exported entry point.
- **Transport authentication and confidentiality.**
  - `prix/communicator/tcp_communicator.py`:
    - The session key is `SHA256("PRIX-session-v2|"+session+"|"+addresses+"|"+net)` (line 511).
    - The mutual HMAC handshake covers both nonces and both ranks, and uses `hmac.compare_digest` (lines 585-665).
    - `_verify_peer_cert` binds the CN/SAN `prix-rank-{rank}` or pinned fingerprints. The escape hatch `tls["verify_rank"]=False` is documented as not recommended (lines 216-252).
    - `check_hostname` defaults to False, and the minimum TLS version is 1.2 (lines 195-197).
    - With no TLS on multi-host it only logs a warning that traffic is "neither encrypted nor authenticated" (lines 520-527).
  - LEAD (high): without TLS, the HMAC authenticates only connection setup. Later frames have no MAC, so an on-path attacker can inject or modify messages after the handshake. A passive eavesdropper on both party links (or on the TTP link) can add the two shares together and reconstruct the input. The handshake transcript (nonces plus MAC) also allows an offline dictionary attack on a low-entropy 16-character session secret, because the key is a plain SHA-256 of it with no KDF. Recommendation: make TLS mandatory for multi-host runs, or MAC or AEAD every frame.
  - `prix/communicator/process_communicator.py`: shared-memory channels. Check the permissions of shared-memory segments in `/dev/shm`, since other local users could read shares.
- **Deserialization.**
  - `prix/communicator/wire.py`:
    - `decode` checks for truncated messages and trailing bytes, bounds nesting depth, refuses dtypes outside `_ALLOWED_KINDS`, and checks `nbytes == itemsize*prod(shape)`.
    - LEAD: `np.dtype(str(...))` parses an attacker-supplied dtype string before the kind check. `ndim` and the u64 dims are unbounded, so `math.prod` can produce huge or zero products and `reshape` can be fed an extreme shape. Fuzz it.
  - `prix/launcher.py:769-771`: `pickle.loads(run_process_fn)` / `pickle.loads(fn_args)` (cloudpickle), used for spawned children. LEAD: confirm these bytes only ever cross a local multiprocessing pipe, never TCP from `prix.serve` or a multi-host config snapshot.
  - `prix/preprocessing.py:734`, `prix/io.py:74` and `prix/luts.py:208` use `np.load(..., allow_pickle=False)`, which is good. The LUT cache files in `luts.py` are trusted from disk, so a poisoned cache dir changes the tables and makes results wrong. That is an integrity issue, not a confidentiality one.
  - `prix/communicator/communicator.py:336` uses `pickle.dumps` only to measure size.
- **Truncation and opened values.**
  - `prix/protocols.py` (EGK TruncPr / `exact`), `prix/fss/truncation.py` (SIGMA), and the SHAFT Fourier masks in `prix/approximations`.
  - LEAD: audit `egk` against the Li Yun et al. USENIX'23 issue and the Zhou et al. AAAI analysis. Is the opened `x + r` uniform over the whole ring (with statistical slack ≥ 40 bits for the range of x)? Does any rounding or carry bit appear in an opened value or output share in a way that depends on x? List every "open" (reveal) site in `prix/` and prove that each opened value is uniform or a public output.
- **Logging and debug paths.**
  - `prix/security.py` (`TranscriptAuditor`, debug only). `tcp_communicator` logs claimed ranks only. A quick grep found no `print`/`logging.debug` of shares in protocols, circuit, fss or provider, but this was a partial sweep. Also check `prix/profiling.py` and `ringprobe.py`, which may log tensor values.
- **HE linear layers.**
  - `prix/he/bfv.py`: N=8192, six 31-bit primes, t=2^l, 80-bit flooding. LEAD: check the flooding bound against the actual worst-case noise, not a heuristic, because Guo et al. broke heuristic flooding. Check whether the HE key pair is reused across layers or sessions. Check that a decryption failure or the Z_t→Z_2^64 lift comparison never leaks to the server.

### Inferences
- The highest-value first targets are:
  - the non-TLS transport (cheap to fix: make TLS mandatory),
  - EGK truncation uniformity (a protocol-level, paper-relevant risk),
  - the AES C library (memory safety, and also correctness, which is key security for DPF),
  - wire-decode fuzzing.

### Gaps
- I did not read `protocols.py`, `fss/truncation.py`, `he/bfv.py` or the full TTP request handlers line by line in this pass. Every LEAD needs manual verification.

## Q3. Which tools and techniques apply?

### Takeaway
Combine four layers. (1) Off-the-shelf SAST and dependency audit for Python and C. (2) Sanitizers plus coverage-guided fuzzing of `aes_prng.c` and `wire.decode`. (3) Constant-time tooling only for C kernels that handle keys. (4) MPC-specific dynamic analysis, which finds the bugs that matter most here: view-simulation statistical tests, taint and canary tracking for dealer and evaluator inputs, and differential testing of TFP against TTP.

### Cited Findings
- **Constant-time tools.**
  - ctgrind (Langley, 2010) is a Valgrind approach that marks secret memory as undefined. Valgrind client requests now allow it without the patch.
  - dudect runs Welch's t-test on fixed-vs-random input timing. It is statistical, so it cannot prove the absence of leaks.
  - timecop wraps Valgrind to find secret-dependent operations, and guides suggest running it after dudect to find the root cause.
  - ct-verif, Binsec/Rel and FaCT are formal tools that reason about a model of the code.
  - Source: [Trail of Bits constant-time-testing](https://trailofbits.com/skills/constant-time-testing/), [crocs-muni CT tools table](https://crocs-muni.github.io/ct-tools)
  - More than 50 CT analysis tools have been published. — [ePrint 2026/2682](https://eprint.iacr.org/2026/2682)
  - Developers of crypto libraries rarely use CT tools, and usability is the reason (Jancar et al.). A USENIX'24 user study (Fourné et al.) tested MemSan, timecop, dudect, ctverif, Binsec/Rel and haybale-pitchfork. — [USENIX'24 slides](https://usenix.org/system/files/usenixsecurity24_slides-fourne.pdf), [ePrint 2024/2060](https://eprint.iacr.org/2024/2060.pdf)
  - Dynamic CT tools behave as expected but cannot prove constant time (Lopes and Aranha 2017). — [WTICG'17](https://dfaranha.github.io/files/wticg17.pdf)
- **FHE attack replay.** A PyPI harness, `fhe-attack-replay`, covers SEAL and OpenFHE. It describes itself as alpha, with Lattigo and tfhe-rs as scaffolds. — [PyPI fhe-attack-replay](https://pypi.org/project/fhe-attack-replay/). The CRYPTO'24 artifact contains reproducible attack code. — [artifact](https://artifacts.iacr.org/crypto/2024/a11/readme.html)

### Inferences
These are concrete recipes. They are standard tool usage and were not verified from fetched docs in this session.
- **Python SAST.**
  - Use Bandit (flags `pickle`, `subprocess`, `assert`-as-check, weak random) and Semgrep's `p/python` + `p/secrets` rulesets.
  - Add custom Semgrep rules for PriX:
    - `np.random.*` / `random.*` / `jax.random.PRNGKey(<const>)` inside `prix/` outside tests,
    - `pickle.loads` reachable from `communicator/`,
    - `logging.*(... .share ...)` and `print(.*share)`,
    - `get_plain_text`/reveal inside provider/TTP code,
    - `allow_pickle=True`,
    - `==` comparisons on MACs or digests,
    - `tls.get("verify_rank"` and other insecure toggles.
  - CodeQL Python security-and-quality queries can trace flows from network input (`recv`) to `pickle.loads`, `np.dtype`, or file paths. Note: `bundle_id` is already hex-validated before it becomes a ledger path.
- **C.**
  - Build `aes_prng.c` with `-fsanitize=address,undefined` and `-fno-sanitize-recover`, then run `tests/test_security.py::TestAESLibrary` and the FSS tests against it (via `PRIX_CACHE_DIR` pointing at a sanitized build).
  - Write libFuzzer harnesses for each exported entry point. Fuzz `n`, `nbits`, `J` and `party_id`, and add a differential oracle against the bit-identical ChaCha/NumPy implementations. Running the same DPF/DCF with AES and ChaCha must give the same semantic outputs, which the existing parity tests partly cover.
  - Run CodeQL C/C++ and `cppcheck`/`clang-tidy` (bugprone-*, cert-*).
  - Constant-time: in the semi-honest model the other party sees only messages, not timing, so CT matters only for co-tenant attackers. Run ctgrind/timecop on keygen and AES key expansion, marking seeds as secret. DCF eval branches on public masked x, which is expected and acceptable.
- **Wire format.** Use Atheris or Hypothesis on `prix.communicator.wire.decode`, with the property that any bytes either raise ValueError/TypeError or round-trip. Track memory and time, because DoS through huge shapes is a risk.
- **Dependency audit.** Run `pip-audit` and `osv-scanner` on the resolved environments (`.[torch]` and the base install), and add them to CI. Pin `cloudpickle`, `jax`/`jaxlib` and `numpy`. Make `torch` use `weights_only=True` in `examples/llms/models` HF loading (to verify).
- **MPC-specific dynamic analysis** (the most important layer). See Q4: view-distribution tests, dealer and evaluator taint canaries, TFP-vs-TTP transcript equality (which already exists for cost), and ledger tests.
- **Formal and protocol-level checks.** For small kernels (EGK TruncPr, the DCF comparison, the SHAFT mask), exhaustive or SMT checks over a small ring (for example Z_2^8 or Z_2^12) can enumerate every input and mask and confirm that each opened value is exactly uniform. That is cheap and conclusive for the algebra. The same pattern would have caught the SHAFT unreduced-mask bug.

### Gaps
- I did not fetch the Semgrep, CodeQL, pip-audit or OSV docs in this session, so the recipes above rest on general knowledge. Cite the canonical project pages (semgrep.dev, codeql.github.com, github.com/pypa/pip-audit, osv.dev) when writing the report.
- I did not survey formal tools for MPC protocols (for example EasyCrypt MPC proofs or CryptoVerif) in this pass.

## Q4. How can the invariants be verified mechanically?

### Takeaway
Most invariants in AGENTS.md can become cheap, deterministic tests by recording every message each party (and the dealer and evaluator) receives through a communicator interceptor. Then assert three things: canaries never reach the dealer, the view's distribution does not depend on the other party's input, and randomness is never reused. Several of these tests already exist in `tests/test_security.py`. The main ones missing are a generic dealer-taint canary, statistical view-simulation tests, and a transport test for no TLS on multi-host.

### Cited Findings (local)
- `tests/test_security.py` currently covers:
  - PRG parity and 128-bit keys (`TestPRGs`),
  - SplitMix rejection,
  - `config_hash` using resolved tags,
  - insecure truncation rejection,
  - AES argument validation (`TestAESLibrary`),
  - TFP opt-in (`TestProviderSecurity`),
  - TFP/TTP online-cost equality (`test_online_cost_identical_for_simulated_and_real_dealers`),
  - spline correction words depending on the other party's seed,
  - bundle ids and the ledger (`TestPreprocessingSingleUse`),
  - Fission CSPRNG masks.
- `tests/test_tcp.py` covers wire round-trip, `test_rejects_arbitrary_objects`, `test_rejects_malformed_input`, mutual TLS, and the TTP over TCP. `tests/test_dealer.py` covers masked static weights.

### Inferences (proposed mechanical checks, in priority order)
1. **Dealer canary/taint test.** Run every preset under TTP and under `mpc.dealer: true` with inputs and weights set to a distinctive canary pattern, such as a fixed 64-bit constant repeated, encoded at several scales. Wrap `TTPServer` receive and the dealer `Job` inputs, and assert that the canary bytes (and their fixed-point encodings) never appear in any message. Repeat with two different inputs and assert that the dealer's received transcript is byte-identical up to randomness. Stronger: fix all PRG seeds and require exact equality, so the requests do not depend on the input at all.
2. **View-simulation statistical test.** For each protocol kernel (truncation, DCF compare, LUT/Wave, SHAFT, B2A/A2B, softmax, HE lift), fix party 1's PRG seed and collect party 1's received messages for two inputs x0 and x1 of party 0, over K random seeds of party 0 and the dealer. Apply chi-square tests on the low bits and top bits and a KS test on the uniform residue, with a Bonferroni correction. Opened values should be uniform for both inputs. SHAFT's period leak and local truncation's MSB correlation would both fail this. Do the small-ring exhaustive version (Q3) as well.
3. **One-time-pad freshness.** Log every mask, triple and DPF key id the provider hands out, either as (stream, counter range) or as a hash of the material. Assert no duplicates within a session, across `set_mode`, or across pipeline micro-batches and shards (`prix/pipeline.py`, `prix/sharding.py`). The same applies to Fission permutations. For the masked-weight path, assert one `Delta` open per `wid` and a fresh `b` for each new W.
4. **Bundle single use** (partly exists). Add these cases:
   - two parties replay mismatched bundle ids, which must raise,
   - replaying the same file after a restart, which must raise,
   - a crash mid-replay, after which the bundle must still count as consumed,
   - concurrent replay from two processes (O_EXCL race),
   - a ledger dir that cannot be written, which must fail closed rather than continue.
5. **Transport.** These should fail or warn:
   - an attacker connects with the wrong secret,
   - a replayed handshake (nonce reuse),
   - post-handshake frame injection without TLS (this demonstrates the LEAD),
   - a cert for rank 0 used to claim rank 2 (the dealer),
   - a TLS 1.1 client,
   - `verify_rank=False`.

   Add property and fuzz tests on `wire.decode` (Q3).
6. **PRG invariants** (mostly exist). Add a test that `jax.random`, `np.random` and `random` are never used for secret material. A Semgrep rule plus a runtime monkeypatch that raises when they are called during a `prix.run` would enforce it. Also check AES-CTR counter-range disjointness across streams.
7. **Fission leakage regression.** Assert that two rows' column permutations are independent: the evaluator's cross-row column correlation is about 0. Assert that the request `kwargs` carry only a public allow-list of fields.
8. **HE.** Assert that flooding noise ≥ 2^80 × the worst-case noise bound for each configured layer shape. Assert that a test seed cannot be passed outside tests. Assert a fresh key per session, unless reuse has been analyzed.
9. **CI wiring.** Put tests 1-4 in the `changed` tier for `prix/provider/`, `prix/dealer.py`, `prix/preprocessing.py`, `prix/protocols.py` and `prix/fss/` (rules live in `tests/run_tiers.py`). Run the sanitizer build, fuzzers (time-boxed), Bandit/Semgrep and pip-audit as separate CI jobs.

### Gaps
- I did not check whether the communicator already has an interceptor hook suitable for transcript capture. `prix/security.py::TranscriptAuditor` and the provider interceptors in `prix/provider/` are the likely starting points.
- I did not run any tests in this pass, to stay within the time budget.
