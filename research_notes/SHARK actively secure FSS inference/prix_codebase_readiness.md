# PriX codebase readiness for SHARK (actively secure 2PC+dealer FSS inference)

Scope: a read-only survey of /home/memo/prix on branch `test-tiers` at HEAD 4291678, 2026-11-04. Sources are repo files with line numbers, git history, and the SHARK ePrint page. Where a statement about SHARK's internals comes from background knowledge and was not checked against the paper during this session, it says so.

SHARK reference: Kanav Gupta, Nishanth Chandran, Divya Gupta, Jonathan Katz and Rahul Sharma, "SHARK: Actively Secure Inference using Function Secret Sharing", IEEE S&P 2025. It is actively secure 2PC in the preprocessing model. The authors attribute their speedups to mixing boolean and arithmetic values in FSS protocols and to "interactive FSS", and claim up to 2300x over the prior state of the art. — [ePrint 2025/716](https://eprint.iacr.org/2025/716); [dblp](https://dblp.org/rec/journals/iacr/GuptaCGKS25); public code at [kanav99/shark mirror](https://gh.r-mj.com/kanav99/shark)

## Q1. PriX's current security model, and what `malicious_audit`, `active_security` and RSS3 actually do

### Takeaway
PriX is semi-honest only: dishonest-majority 2PC with a non-colluding semi-honest dealer. None of its "malicious-sounding" features gives active security. `malicious_audit` hashes the transcript to catch bugs. `active_security` only runs a Beaver-triple sacrifice check, and it turns off masked weights. RSS3 is an experimental semi-honest 3PC type. In practice SHARK would be the first actively secure code path in the repo.

### Cited Findings
- The threat model is "Semi-honest, dishonest-majority 2PC ... in the preprocessing model. The dealer (TTP or offline dealer) and Fission evaluators are semi-honest third parties that must not collude with any party. `cfg.mpc.active_security` is a Beaver-consistency check, not malicious security." — [docs/security.md:4-6](file:///home/memo/prix/docs/security.md)
- The project instructions say: "Describe guarantees as semi-honest with a non-colluding dealer. `malicious_audit`, `active_security` and RSS3 are not malicious security." — [AGENTS.md, Security invariants](file:///home/memo/prix/AGENTS.md)
- **`TranscriptAuditor` / `malicious_audit`** (prix/security.py:61-206):
  - Every `all_reduce` opening is hashed into a Blake2b-256 state, and on exit the parties exchange the 32-byte digests. The `all_reduce` hook is installed at security.py:180-202.
  - The docstring states its limits: "in 2PC a cheating party knows exactly what the honest party opened and can always send a matching digest, digests are not committed before they are revealed, and only `all_reduce` openings are covered (not `reduce`, `gather`, `broadcast` or `send_obj` traffic)."
  - — [prix/security.py:13-23](file:///home/memo/prix/prix/security.py)
- **`verify_beaver_sacrifice`** (security.py:209-249):
  - It pulls a second triple (f,g,h) and draws a random challenge t. The challenge is jointly opened, so it is not committed or coin-tossed with commitments.
  - It opens rho = t·a − f and sigma = b − g, then checks t·c − h − op(f,σ) − op(ρ,g) − op(ρ,σ) = 0 mod 2^64.
  - It is invoked from `protocols.py:295-307` when `cfg.mpc.active_security` is set.
  - That flag also disables the fused mul kernel (protocols.py:282) and masked weights (`masked_weights_active` returns False, protocols.py:515-516).
  - — [prix/protocols.py:270-307, 505-530](file:///home/memo/prix/prix/protocols.py); [prix/security.py:209-249](file:///home/memo/prix/prix/security.py)
- **`RSS3Share`** (security.py:280-600) is experimental 3-party replicated sharing over Z_2^64 with dealerless `mul`/`matmul`, Party-2-assisted truncation, `relu`/`ltz`/`softmax`, and conversions to and from additive sharing. It is gated by `PRIX_EXPERIMENTAL_RSS3=1` and used by no preset. — [prix/security.py:24-35](file:///home/memo/prix/prix/security.py); [docs/security.md:70](file:///home/memo/prix/docs/security.md)

### Inferences
- The sacrifice check is not malicious security, for these reasons:
  - It only checks that the dealer's triples are consistent. With a dealer trusted to be honest-but-curious, that is redundant. SHARK-style models instead need to catch a corrupted *party* that deviates during the online phase.
  - Nothing authenticates the parties' shares, so a party can add an error to its share of any opened value and go undetected.
  - FSS openings (x̂ = x + r), B2A reveals and LUT outputs are never checked.
  - The challenge t is opened in the clear before use, so it is not committed.
- `verify_beaver_sacrifice` is the only reusable piece for SHARK: a batched open-and-check-zero pattern over ring ops (`_eval_ring_op` for mul/matmul/conv). The digest-exchange plumbing in `TranscriptAuditor.verify` (send_obj/recv_obj to every peer) could be reused for a commit-then-open MAC check, once commitments are added.
- RSS3 is irrelevant to SHARK, which is 2PC plus a dealer.

### Gaps
- No repo document records any planned design for active security.

## Q2. The FSS stack: primitives, key generation, sizing, transport, and any interactive FSS or key verification

### Takeaway
PriX has a complete semi-honest FSS stack, all as jitted whole-tensor kernels with AES-NI and ChaCha PRGs:
- SIGMA DPF comparisons and arithmetic DCF.
- SIGMA Truncate-Reduce and ARS.
- Wave Grotto-DPF Haar/bior LUTs.
- A FuseFSS-style spline gate built on a vector DCF.

Keys come from the dealer through three provider implementations (TFP, TTP client/server, and the offline dealer via TFP). There is no key verification, no MAC on FSS outputs, and no interactive FSS.

### Cited Findings
- Module map (prix/fss/__init__.py:8-48):
  - `dpf_gen_jit` / `dpf_eval_lt_jit`: a 1-word-per-level prefix comparison.
  - `fss_msb_eval_jit` and a 3-way variant.
  - `reveal_packed_bits`: a 64:1 bit-packed B2A reveal.
  - `fss_ltz`/`fss_relu`/`fss_max_pairwise`/`fss_ltz_and_abs_lt`: 2-round protocols.
  - `dcf_gen_arith_jit`/`dcf_eval_arith_jit`.
  - `sigma_tr_trunc`: 1-round TR. `sigma_ars_trunc`.
  - `grotto_segment_parities_jit`, plus `wave_haar_lut` (2 rounds, 24 B/elem) and `wave_bior_lut` (3 rounds, 48 B/elem).
  - — [prix/fss/__init__.py](file:///home/memo/prix/prix/fss/__init__.py)
- File sizes:

  | File | Lines |
  |---|---|
  | fss/primitives.py | 703 |
  | fss/comparisons.py | 621 |
  | fss/truncation.py | 364 |
  | fss/spline.py | 554 |
  | fss/wave.py | 1264 |
  | provider/tfp.py | 1182 |
  | provider/ttp.py | 1426 |
  | provider/base.py | 979 |
  | dealer.py | 754 |
  | preprocessing.py | 760 |

  — `wc -l` on the repo
- **FuseFSS spline gate** (prix/fss/spline.py):
  - `vdcf_gen_jit`/`vdcf_eval_jit` (lines 104, 182) and `spline_gen_jit`/`spline_eval_jit` (lines 254, 293), with key sizing in `spline_key_bits` (line 508).
  - It was added in commit dc896fe on 2026-11-03.
  - Measured: GeLU in 2 rounds / 16 B against sigma's 6 / 56 B, with keys of 18.5 KB against 1.5 KB per element.
  - — [prix/fss/spline.py](file:///home/memo/prix/prix/fss/spline.py); [memory: paper-findings-todo.md](file:///home/memo/.claude/projects/-home-memo-prix/memory/paper-findings-todo.md)
- **Key generation and transport under TTP** (example: `generate_dcf_key`, ttp.py:454-515; server `dcf_cw`, ttp.py:1107-1163):
  - The TTP server samples r_in from PRSS and the seeds k0, k1 from per-party generators.
  - It computes `dpf_gen_jit(alpha=-r_in mod 2^nbits, ...)` and **sends the correction words to party 1 directly** with `comm.get().send(cw_i64, 1)`.
  - Party 0 receives the same CWs through `ttp_request("dcf_cw", ...)`.
  - Both parties expand their own seeds, mask shares, `rA`/`rB` and B2A shares locally from the PRG stream they share with the dealer.
  - — [prix/provider/ttp.py:454-515, 1107-1163](file:///home/memo/prix/prix/provider/ttp.py)
- Each FSS gate has its own pair of TTP methods: `generate_{dcf,wave,spline,sigma_tr}_key` on the client, and `dcf_cw/dcf_msb/dcf_ra/dcf_w`, `wave_cw/...`, `spline_cw/spline_v/g/c` and `sigma_tr_cw/...` on the server. — [prix/provider/ttp.py:454-717, 1107-1426](file:///home/memo/prix/prix/provider/ttp.py)
- TFP has a matching implementation of each key method (`generate_dcf_key` at tfp.py:982, `generate_sigma_tr_key` at 1040, `generate_spline_key` at 1079, `generate_wave_key` at 1129). — [prix/provider/tfp.py](file:///home/memo/prix/prix/provider/tfp.py)
- Key sizes are *accounted* rather than measured on the wire, through `_acct_fss_key(n, dpf_levels, dcf_levels, ring_elems, bit_elems)`. The accounting uses 128-bit DPF CWs and, for DCFs, 64-bit value CWs. — [prix/provider/base.py:302-308](file:///home/memo/prix/prix/provider/base.py)
- Accounted bytes are reported through `prix.provider.get_preproc_stats()`. Benchmark latencies under the simulated dealer exclude key transfer. — [docs/security.md:20](file:///home/memo/prix/docs/security.md)
- A grep for `verify`, `mac` and `commit` in prix/fss and prix/provider found no key verification. The only "verify" in prix/ is `TranscriptAuditor.verify` and `verify_beaver_sacrifice` in security.py. — grep, [prix/security.py](file:///home/memo/prix/prix/security.py)

### Inferences
- SHARK needs every FSS gate to output authenticated shares (value plus MAC), and the masked input x̂ = x + r must be MAC-checked before or after use.
  - The usual approaches are to give the DCF/DPF payload an extra MAC component, or to use "interactive FSS", where parties evaluate on authenticated masked inputs and later check consistency. Both points are background knowledge, not verified against the paper here.
  - Either way, every existing key generator (DPF/DCF in primitives.py and comparisons.py, vDCF in spline.py, Grotto DPF in wave.py, TR/ARS in truncation.py) needs an authenticated variant. Each variant must be implemented three times: the jitted gen kernel used by the TTP server, the TFP path, and the TTP client.
- The existing DCF value-CW machinery (64-bit value CWs, the vector DCF in spline.py) can probably be extended to carry MAC'd payloads. A vector DCF already outputs several ring words per leaf, so a payload of (y, Δ·y) is a natural fit.
- The AES-NI C callbacks (`_aes128_dcf_gen_arith_jax`, primitives.py:539, and others) hard-code the payload layout. Changing the payload width means editing csrc/aes_prng.c, or else accepting a ChaCha-only first version.

### Gaps
- I did not verify which of PriX's FSS gates SHARK actually uses: its comparison, truncation and LUT constructions, and whether it uses DCF or DPF for LUTs. The SHARK paper and code should be checked; another researcher likely covers this.

## Q3. Ring width: 64-bit DATATYPE and what SPDZ2k-style MACs would need

### Takeaway
PriX is hard-wired to Z_2^64:
- `DATATYPE = jnp.int64` is defined in three places.
- The PRGs produce 64-bit words.
- Matmul and conv use native int64 XLA ops.
- There is no multi-limb arithmetic anywhere.

If SHARK's MACs need Z_2^(k+s) with k+s > 64 (for example 64 + 64 = 128 bits), wider rings are the largest and riskiest piece of the job. The alternative is to shrink the data ring to k ≤ 64 − s.

### Cited Findings
- `DATATYPE = jnp.int64` appears in prix/encoder.py:39, prix/onehot_cmp.py:51 and prix/fss/primitives.py:22. — grep
- A grep for uint128 or multi-limb helpers (`uint128`, `multi.limb`, `mulhi`, `umulh`, `_add128`) in prix/ found nothing. — grep
- `prix/random.py:908-916`: random ring elements default to `ring_size=2**64`. Other sizes are reduced by modulo, so they are not native. — [prix/random.py](file:///home/memo/prix/prix/random.py)
- `prix/ringprobe.py` is a diagnostic that reconstructs values to check whether a *smaller* ring (default 32 bits) would be correct. It tracks inputs to EGK TruncPr (|x| < 2^(l−1), l ≤ k−2), to comparisons (|x| < 2^(k−2)) and to SIGMA TR (|x| < 2^(k−1)). — [prix/ringprobe.py:8-27](file:///home/memo/prix/prix/ringprobe.py)
- FSS comparisons already support a reduced effective bit width: `fss_bits: 48` in default.yaml is "exact for |x| < 2^(fss_bits-2)". The sigma preset uses 64, and SIGMA itself uses n = 50. — [prix/config/default.yaml:151](file:///home/memo/prix/prix/config/default.yaml); [prix/config/sigma.yaml:63](file:///home/memo/prix/prix/config/sigma.yaml)
- The HE path has a Z_t → Z_2^64 lift at t = 2^45 or 2^52 (`_lift_mod_t`). This is a precedent for mixing ring widths through one secure comparison. — [prix/he/bfv.py:1274-1305](file:///home/memo/prix/prix/he/bfv.py)

### Inferences
- **Option A, the cheapest: keep the 64-bit ring and shrink the data ring.**
  - Shares stay in Z_2^64 and MACs are computed modulo 2^64. Values are restricted to k = 64 − s bits, giving statistical security s; with s ≈ 40, values have about 24 bits. That is too narrow for 16-fraction-bit fixed point, whose products need about 32 bits or more before truncation.
  - SPDZ2k with k + s = 64 also gives weak security.
  - So this option is probably only viable with a small s or a short precision, and it would need a security argument.
- **Option B: a 128-bit ring as two uint64 limbs in JAX.** JAX/XLA has no 128-bit integer dtype (background knowledge, not checked against JAX docs in this session). This needs:
  - add/sub with carry, and 64×64→128 multiplication through 32-bit limb products.
  - Matmul as four 64-bit matmuls with carry handling, or 32-bit-limb decomposition. 64-bit matmul on accelerators is already emulated, so this roughly multiplies matmul cost by 3-4.
  - Work on every share-touching path: `Array.share`, communication (wire format, all_reduce), the provider generators, `_eval_ring_op`, fused kernels, EGK truncation, the FSS payload layout, and the AES C callbacks.
  - **This touches almost every file in prix/ that handles shares.** It could be confined to a separate `AuthArray` type that stores (value: Z_2^64 with hi limb, MAC: 128-bit), but the nonlinear protocols would still need 128-bit versions.
- **Option C: MACs over a different structure,** for example a prime field, or a 64-bit ring with several independent MAC keys to amplify soundness, so each check needs no wide ring.
  - Several 64-bit MAC keys do not give SPDZ2k soundness by themselves, because the problem is the low-order zero divisors. Any such scheme needs a careful soundness argument.
  - Which construction SHARK actually uses (ring sizes, MAC structure) must be taken from the paper; I did not confirm it here.
- Effort for Option B is large: about 3-5 person-weeks for the limb arithmetic, kernels and tests alone. On top of that come the performance tuning, and the accuracy tests at every LUT and truncation site.

### Gaps
- SHARK's exact ring and MAC parameters (k, s, whether MACs live in Z_2^(k+s)) were not verified in this session.
- JAX's lack of a 128-bit integer dtype is background knowledge, not confirmed against the JAX docs here.

## Q4. Provider, record/replay and TTP constraints, and how MAC'd triples and authenticated FSS keys would fit

### Takeaway
Every new kind of correlated randomness must satisfy all of the following:
1. It is a method on the `TupleProvider` interface, listed in `RANDOMNESS_METHODS` so record/replay intercepts it.
2. It is implemented in TFP, which the offline dealer reuses per virtual party.
3. It is implemented in the TTP client and as one or more TTP server endpoints.
4. Its key bytes are accounted through `_acct_fss_key`.
5. It gives identical online rounds and bytes under TFP, TTP and offline bundles, which an existing test enforces.

Authenticated triples and keys fit this pattern mechanically. The problems are that the volume of new methods is large, and the global MAC key must be dealt once per session, which the per-request structure does not provide yet.

### Cited Findings
- `RANDOMNESS_METHODS` lists 16 methods plus 4 fused `*_and_pre` methods. The plain methods include `generate_additive_triple`, `generate_linear_triple`, `generate_dcf_key`, `generate_sigma_tr_key`, `generate_wave_key` and `generate_spline_key`. — [prix/provider/base.py:324-353](file:///home/memo/prix/prix/provider/base.py)
- Record/replay rules:
  - Every correlated-randomness request goes through a method in `RANDOMNESS_METHODS`.
  - Replay is strict: same method and signature at each position, no left-over material.
  - Bundles are single-use and checked by `bundle_id` and a persistent ledger.
  - The record run consumes its own fresh randomness.
  - Fused `*_and_pre` methods record only their input-independent part.
  - — [prix/preprocessing.py:8-50](file:///home/memo/prix/prix/preprocessing.py)
- The offline dealer "replays the trace once per virtual party r through the simulated dealer's generators (`TrustedFirstParty`), with seeds drawn from OS entropy that never leave the dealer". A new key type therefore works under `prix.dealer` automatically once TFP implements it. — [prix/dealer.py:31-37](file:///home/memo/prix/prix/dealer.py)
- The faithful-cost regression test, `test_online_cost_identical_for_simulated_and_real_dealers` (tests/test_security.py:712-750), runs a workload over the modes `default`, `sigma` and `fss`. It asserts that `(comm_rounds, comm_bytes)` are equal under the simulated dealer, the TTP and offline bundles, and that outputs agree to within 5e-2. The workload is mul + relu + gelu + matmul + softmax. — [tests/test_security.py:62-90, 712-750](file:///home/memo/prix/tests/test_security.py)
- Static weights under real dealers use masked weights: δ = W − b is opened once per weight, so the dealer never sees the model. `masked_weights_active()` returns False under `active_security`. — [docs/security.md:18](file:///home/memo/prix/docs/security.md); [prix/protocols.py:505-516](file:///home/memo/prix/prix/protocols.py)
- How the TTP client/server pattern works:
  - Party 0 calls `ttp_request(name, ...)`.
  - The server computes both parties' material and sends party 1's non-PRG part directly.
  - Party 1 derives everything else from its PRG stream shared with the dealer.
  - — [prix/provider/ttp.py:454-515, 766-805](file:///home/memo/prix/prix/provider/ttp.py)

### Inferences
- **The MAC key Δ.** It must be dealt as shares once per session (or per bundle) and bound to every authenticated item.
  - Nothing in the current design holds session-level secret state from the dealer, apart from PRG seeds and the weight masks in `bind_setup`.
  - The setup bundle in `prix.dealer` (`bind_setup(setup[r])`) is the natural carrier for offline use. TTP would need an equivalent handshake endpoint.
  - Record/replay must treat Δ as setup state, not as a per-request method. Otherwise strict replay ordering breaks.
- **Authenticated triples.** For example `generate_auth_triple` / `generate_auth_linear_triple`, returning (a, b, c) and their MACs. Under TTP the MAC shares cannot all come from PRG expansion, so party 1 needs a non-PRG correction message, as with the CWs. That roughly doubles offline bytes.
- **Masked weights.** These are currently semi-honest. SHARK needs authenticated weight masks, and the opening of δ = W − b must be MAC-checked.
- **Faithful cost.** Under TFP, MAC checks are real communication, so online rounds and bytes would match TTP if implemented uniformly. The `test_online_cost_identical...` mode loop (test_security.py:720) would need the new mode added. That test is fully generic.
- **Batched MAC check.** Deferred checking (accumulate opened values, check once at the end with a random linear combination and commitments) needs a session-level "pending openings" accumulator in the communicator or protocols layer.
  - The `malicious_audit` monkeypatch on `all_reduce` (security.py:180-202) shows the hook point, but it covers only `all_reduce`.
  - SHARK must also cover `reveal_packed_bits` (fss/primitives.py:65), `send`/`recv` and any `gather`.

### Gaps
- I did not count how many call sites in `prix/approximations/` and `prix/array.py` open values outside `all_reduce`, which is needed to scope the MAC-check coverage. A follow-up grep for `.send(`, `recv(`, `reveal_` and `all_reduce` in prix/ would settle it.

## Q5. Test, config and benchmark infrastructure a new mode needs

### Takeaway
Adding a mode is well trodden and cheap: a YAML preset, one `_PRESET_FILES` entry, `_METHOD_KEYS` entries for new methods, run_tiers rules for new test files, benchmark columns, and generated docs. SHARK would also need changes to the security-profile and invariant tests, because PriX's docs and invariants currently assert "semi-honest only".

### Cited Findings
- Presets are deep-merged onto `default.yaml`. They are listed in `PrixConfig._PRESET_FILES` (prix/config/config.py:244), and each must set `encoder.wavelet_method` explicitly. — [AGENTS.md, Configuration](file:///home/memo/prix/AGENTS.md); [prix/config/config.py:244](file:///home/memo/prix/prix/config/config.py)
- Existing presets are 46-81 lines each (fss.yaml 73, sigma.yaml 63, fusefss.yaml 81). — `wc -l`
- `tests/test_numerics.py:78` holds the `_METHOD_KEYS` method-to-keys table, which every new method must extend. It is enforced at lines 266-294. — [tests/test_numerics.py](file:///home/memo/prix/tests/test_numerics.py)
- `tests/run_tiers.py`:
  - It always runs `{"benchmarks", "numerics", "security", "tiers"}`.
  - `prix/fss/*` maps to CORE, and `prix/provider/*` to `CORE | {dealer, matmul, profiling}`.
  - New test files must be added to a rule, which `tests/test_tiers.py` enforces.
  - — [tests/run_tiers.py:27-113](file:///home/memo/prix/tests/run_tiers.py)
- `prix.security_profile()` returns `provider`, `simulated_dealer`, `secure` and related keys, but has no field for the adversary model. — [docs/security.md:43-58](file:///home/memo/prix/docs/security.md)
- Benchmarks:
  - New drivers must record `provenance.variant_env()` inside each variant.
  - Strict `make_tables` refuses results without provenance.
  - Committed results are mostly pre-audit.
  - — [AGENTS.md, Numbers and benchmarks](file:///home/memo/prix/AGENTS.md)

### Inferences
- New config keys would be needed, for example `mpc.security: semi_honest|active`, `mpc.mac_bits`/`stat_sec`, and `mpc.mac_check: deferred|eager`. They must be documented in docs/modes_and_configuration.md.
- New tests would be needed:
  - Cheating-party tests: inject an additive error into a share or opening and expect `SecurityError` on abort.
  - TFP/TTP/dealer cost equality.
  - Accuracy at reduced ring width, if Option A.
  - MAC-key single use per bundle.
- Wording across docs/security.md, the README and the paper would have to change from "PriX is semi-honest only" to a per-mode statement.
- Estimate for this infrastructure: about 1-2 person-weeks.

### Gaps
- None of significance.

## Q6. Calibration from git history: how long comparable modes took

### Takeaway
Semi-honest protocol modes have been added very fast, typically in 1-2 days and one or two commits of about 400-900 lines, apparently Claude-assisted. These were mostly ports of published semi-honest protocols onto existing DPF/DCF machinery. The larger infrastructure changes (the offline dealer at 1,404 lines, the security audit series) took one to several days each. No past change is comparable to SHARK's cross-cutting authenticated-share layer.

### Cited Findings
- History: 339 commits from 2025-08-03 to 2026-11-04. — `git log`
- **SIGMA mode:** "Harden TTP/LUT cache, tune LUT defaults, and add SIGMA/FSS mode" and "Implement SIGMA 1-round TR + J-level DPF LUT", both on 2026-10-23. A follow-up audit on 2026-10-24 found the "TTP was silently using the simulated dealer" for TR keys. — `git log --format='%ad %s'`
- **Wave mode:** commit 90cd1cb on 2026-10-23, 9 files, +443/−50 (wave.yaml +115, fss.py +162, provider +20). The 2-round bior deferral followed on 2026-11-03 (4c8303d). — `git show --stat 90cd1cb`
- **FuseFSS:**
  - dc896fe on 2026-11-03: 14 files, +866/−6. That includes spline.py +500, ttp.py +102, tfp.py +50, fusefss.yaml +76 and tests +87.
  - Follow-ups: e548426 (optimisation, 2026-11-04) and af4c84d (mask-leak reproduction and spline-key tests, +495 lines, 2026-11-04).
  - fusefss.yaml was touched by 25 commits.
  - — `git show --stat`, `git log --follow`
- **SHAFT:** 27bd78f on 2026-10-22, 10 files, +771/−56. A later security fix to SHAFT's Fourier masks is in docs/security.md:63. — `git show --stat 27bd78f`
- **Offline dealer:** ffe2803 on 2026-10-26, 18 files, +1,404/−28 (dealer.py +402, preprocessing.py +155, provider +150, test_dealer.py +267). Hardening followed on 2026-10-29 and 2026-10-31 (30a5ced: fresh randomness in record, bundle ids, ledger, 128-bit seeds). — `git show --stat ffe2803`; `git log -- prix/dealer.py`
- **security.py:** created 2026-10-28 in a WIP roadmap commit, with 8 commits since. — `git log --follow prix/security.py`

### Inferences
- Each semi-honest port took about 1 day of coding, plus 1-3 days of follow-up fixes and audits. Every major port had a later security or faithfulness bug found in audit: SIGMA TR keys bypassing the TTP, SHAFT's masks, the Wave shift.
- SHARK is different in kind:
  - It changes the share representation (value + MAC), adds a session-level MAC key, adds deferred checks covering all openings, and possibly needs a wider ring.
  - It needs authenticated versions of about 5 FSS gate families and of triples and masked weights.
  - Each item needs the 3-way TFP/TTP-client/TTP-server implementation.
- Scaling from FuseFSS (about 870 lines and 1 day for one new gate family), SHARK probably needs 6,000-12,000 lines across about 25 files. That is a rough inference.

### Gaps
- Commit timestamps do not show the actual hours worked, or how much was Claude-assisted.

## Component effort estimate (person-weeks) and risks

### Takeaway
A first, functionally complete SHARK mode in PriX is roughly:
- 16-30 person-weeks for a strong engineer who knows the codebase.
- 6-12 calendar weeks with heavy Claude assistance. Coding compresses about 3x, but validation, security review and faithfulness to the paper compress much less.

The dominant cost and risk is ring width and MAC arithmetic, together with authenticating every FSS gate.

### Cited Findings
- These estimates are inferences built on the findings in Q1-Q6 above. There is no external source.

### Inferences
Estimates for a strong engineer, with the Claude-assisted figure in brackets:

| # | Component | Existing base in PriX | Estimate | Claude-assisted |
|---|---|---|---|---|
| 1 | Wider ring or MAC arithmetic: 2×uint64 limb ops, matmul/conv, PRG sampling, wire format; or the reduced-k analysis for Option A | none (DATATYPE int64 everywhere) | 3-6 pw (A: ~1 pw plus a security argument) | 1.5-3 pw |
| 2 | Authenticated share type (`AuthArray`): MAC key Δ setup, linear ops, open-with-deferred-check, commit-then-reveal batched MAC check, abort semantics, coverage of all opening channels | `verify_beaver_sacrifice` pattern, `malicious_audit` hook | 2-4 pw | 1-1.5 pw |
| 3 | Authenticated Beaver, matmul and square triples, and authenticated masked weights, across TFP, TTP client/server, `RANDOMNESS_METHODS`, record/replay, setup bundles and `_acct_fss_key` | the semi-honest equivalents (tfp.py:423-980, ttp.py:50-450) | 2-3 pw | 0.7-1.5 pw |
| 4 | Authenticated or interactive FSS: DPF/DCF with MAC'd payloads (including AES C kernel layouts), comparisons/ReLU/B2A, TR/ARS truncation, LUTs (Grotto/Wave or SHARK's own), spline | full semi-honest stack in prix/fss/ (~3.5k lines) | 5-9 pw | 2-4 pw |
| 5 | Nonlinear composites under authentication (softmax, LayerNorm inv_sqrt, GeLU/SiLU, exp, reciprocal, max) and their accuracy at the new ring/precision | prix/approximations dispatch | 2-4 pw | 1-2 pw |
| 6 | Preset, config keys, `_METHOD_KEYS`, run_tiers rules, `security_profile` adversary field, docs/security.md, docs/modes, paper text | well-trodden | 1-2 pw | 0.5 pw |
| 7 | Tests: cheating-party and abort tests per gate, cost-equality across dealers, end-to-end BERT/GPT-2 runs | strong test harness | 1-2 pw | 0.5-1 pw |
| 8 | Benchmarks against SHARK's artifact (baselines/ adapter like the SIGMA/FuseFSS ones), provenance | baselines/ pattern exists | 1-2 pw | 0.5-1 pw |
| 9 | Security review against the paper's proofs: does every opening get checked, is Δ single-use per bundle, is dealer honesty assumed consistently | audit culture exists | 1-2 pw | 1-2 pw (hard to compress) |
| | **Total** | | **~18-34 pw** (Option B), **~16-29 pw** (Option A) | **~8-16 pw** |

**Main risks:**
- **Ring width.** 128-bit emulation in JAX could cost about 3-4x in matmul compute and double the communication bytes. That could erase PriX's performance story, or force a reduced-k design that needs its own security argument.
- **Coverage.** Opened values travel over several channels: `all_reduce`, `reveal_packed_bits`, direct `send`/`recv`, and the fused `*_and_pre` kernels. Missing even one breaks active security silently, and the existing tests would not detect it.
- **Dealer model.** SHARK assumes an honest (trusted) dealer in the preprocessing model; I did not verify this. PriX's TTP is described as a semi-honest, non-colluding dealer, so the docs must state exactly which party may be malicious. Under TTP, party 0's `ttp_request` traffic would also need integrity, which mTLS already provides.
- **Faithful cost.** MAC checks and authenticated keys add online bytes and possibly rounds. Cost equality across TFP, TTP and offline bundles must keep holding (test_security.py:712).
- **Feature interactions.** Masked weights, the fused kernels, pipelining, N-party onehot comparisons, Fission and hybrid_he are all semi-honest-only. The SHARK mode would have to disable or reject them explicitly, as `active_security` already does for masked weights and fused mul.
- **History of audit findings.** Every past protocol port had at least one faithfulness or security bug found after merge (Q6). Plan explicit audit time.
- **Paper claims.** AGENTS.md requires accurate security wording. The paper and README currently say "semi-honest only", so adding an "actively secure" mode means rewriting those claims carefully, and not overstating coverage.

### Gaps
- These estimates depend on SHARK protocol details I did not verify in this session: its ring and MAC parameters, which FSS gates it uses, how interactive FSS is defined, and its LUT construction. Refine them once the paper notes from the other researchers are available.
- I did not measure how many opening call sites exist outside `all_reduce`.
