# Attacks on and critiques of CrypTen's truncation and fixed-point division

Scope: how CrypTen (facebookresearch/CrypTen) truncates and divides by public integers, and every published or reported attack, critique, issue report or audit of that code, through November 2026. The code was read from the `main` branch on 2026-11-08 at `raw.githubusercontent.com/facebookresearch/CrypTen/main/...`. GitHub threads were read through the REST API.

Summary: **no published, demonstrated attack recovers inputs or weights from CrypTen's truncation specifically.** What exists:
- (a) a formal non-simulatability result for the Catrina–de Hoogh-style probabilistic truncation family (Li et al., USENIX Security 2023). That paper never names CrypTen, but Curl, SHAFT and others apply it to CrypTen.
- (b) correctness and failure-probability critiques: the wrap-around failure, the ignored η term, and rounding error that grows linearly with the party count.
- (c) maintainer statements that CrypTen makes no security guarantees and that the default TFP provider is insecure.
- (d) a 2024–2025 GitHub issue that relays Li et al.'s concern about CrypTen's truncation. Its main subject is a missing-mask bug in CrypTen's RSS multiplication.

---

## Q1. How CrypTen's `ArithmeticSharedTensor.div_` / truncation works (2 parties vs. 3+ parties), and the stated security model

### Takeaway
With 2 parties, CrypTen truncates and divides by any public integer locally. Each party runs `share.div_(y, rounding_mode="trunc")` on its own int64 share, with no communication. With 3 or more parties, it uses a "wraps" protocol: a provider (the TTP, or TFP by default) supplies a random `[r]` and `[θ_r]`. Party 0 gathers every party's share of `z = x + r`, and the parties subtract `θ_x · 2^64 / y` from the locally divided shares. The plaintext-wrap term `η_xr` is deliberately dropped. CrypTen's paper claims semi-honest security against up to |P|−1 corruptions with a "trivial" proof. The maintainers later said CrypTen gives no security guarantees.

### Cited Findings

**2-party path (local share division)** — [arithmetic.py `div_`](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/primitives/arithmetic.py):
```python
if isinstance(y, int) or is_int_tensor(y):
    ...
    # Truncate protocol for dividing by public integers:
    if comm.get().get_world_size() > 2:
        protocol = globals()[cfg.mpc.protocol]
        protocol.truncate(self, y)
    else:
        self.share = self.share.div_(y, rounding_mode="trunc")
```
- Integer-valued floats and float tensors are first converted to ints (`if isinstance(y, float) and int(y) == y: y = int(y)`). Any public integer divisor goes through this path, not only powers of two. Non-integer divisors are multiplied by the reciprocal. Under `cfg.debug.validation_mode`, `div_` calls `get_plain_text()` to check the result, which reveals the value. It is a debug option, off by default. — [arithmetic.py](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/primitives/arithmetic.py)
- Truncation after fixed-point multiplication is the same `div_` call. `_arithmetic_function` ends with `return result.div_(result.encoder.scale)`, and `square` does `protocol.square(self).div_(self.encoder.scale)`. — [arithmetic.py](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/primitives/arithmetic.py)
- `rounding_mode="trunc"` on signed int64 shares rounds each share toward zero, not by floor. Inference: each party's share contributes up to ±1 LSB of rounding error, so the total error grows with the number of parties. That matches Curl's statement below.

**3+ party path (wraps protocol)** — [beaver.py](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/primitives/beaver.py):
```python
def wraps(x):
    """...
    Note: Since [eta_xr] = 0 with probability 1 - |x| / Q for modulus Q, we
    can make the assumption that [eta_xr] = 0 with high probability.
    """
    provider = crypten.mpc.get_default_provider()
    r, theta_r = provider.wrap_rng(x.size(), device=x.device)
    beta_xr = theta_r.clone()
    beta_xr._tensor = count_wraps([x._tensor, r._tensor])
    with IgnoreEncodings([x, r]):
        z = x + r
    theta_z = comm.get().gather(z._tensor, 0)
    theta_x = beta_xr - theta_r
    # TODO: Incorporate eta_xr
    if x.rank == 0:
        theta_z = count_wraps(theta_z)
        theta_x._tensor += theta_z
    return theta_x


def truncate(x, y):
    """Protocol to divide an ArithmeticSharedTensor `x` by a constant integer `y`"""
    wrap_count = wraps(x)
    x.share = x.share.div_(y, rounding_mode="trunc")
    # NOTE: The multiplication here must be split into two parts
    # to avoid long out-of-bounds when y <= 2 since (2 ** 63) is
    # larger than the largest long integer.
    correction = wrap_count * 4 * (int(2**62) // y)
    x.share -= correction.share
    return x
```
- Party 0 receives every party's individual share `z_i = x_i + r_i` (a `gather`, not a reveal of the sum) and counts the wraps in them with `count_wraps`. — [beaver.py](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/primitives/beaver.py); [common/util.py `count_wraps`](https://github.com/facebookresearch/CrypTen/blob/main/crypten/common/util.py)
- TTP correlation: `wrap_rng` gives every party a PRG-generated `r_i`. Party 0's `θ_r` share comes from the TTP (`TTPClient.get().ttp_request("wraps", device, size)`), and the other parties' `θ_r` shares are PRG-generated. On the server side, the TTP regenerates every party's `r` from the shared generators and computes `theta_r = count_wraps(r)`. So the TTP knows every `r_i`. — [ttp_provider.py](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/provider/ttp_provider.py)
- `TTP_FUNCTIONS = ["additive", "square", "binary", "wraps", "B2A"]`: "wraps" is a TTP primitive. — [ttp_provider.py](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/provider/ttp_provider.py)
- The correction uses `4 * (2**62 // y)` in place of `2^64 / y`. When `y` does not divide `2^62`, each wrap adds an extra error of up to about 4 ulps. This is inferred from the code; no source discusses it.
- The default config is `encoder.precision_bits: 16` and `mpc: active_security: False, provider: "TFP", protocol: "beaver"`. **The default provider is TFP, not TTP.** — [configs/default.yaml](https://github.com/facebookresearch/CrypTen/blob/main/configs/default.yaml)

**Paper (Knott et al., NeurIPS 2021, arXiv 2109.00984), Appendix C.1.1 "Truncation"** — [arXiv PDF](https://arxiv.org/pdf/2109.00984):
- "the simple division method fails when θx≠0, which happens with probability x/Q in the two-party case. Many MPC implementations specialize to the |P|=2-party case and assume this probability is negligible [52, 62, 71]. However, when |P|>2 the probability of failure grows rapidly and we must account for the number of wraps, θx."
- Algorithm 1 computes `[θx] ← θz + [βxr] − [θr] − [ηxr]` and says it is "inspired by Algorithm 4 of [71] (SecureNN)". The paper then says: "In practice, it can be difficult to compute [ηxr] ... we can therefore skip the computation of [ηxr] and simply set ηxr = 0. This implies that incorrect results can be produced by our algorithm with small probability ... P(ηxr≠0) = ⌊B x̂⌉/Q. This probability can be reduced by increasing Q or reducing the precision parameter, B."
- Its whole security proof for truncation: "One can show the security of Algorithm 1 by noting that the only information gained by an adversary is the revealed shares of [z], which are indistinguishable from white uniform random noise because shares of [r] are chosen to be uniformly random." The 2-party local division is not proven at all. Table 1 notes only: "The number of rounds needed for truncation in the two-party setting is zero."
- Lemma 1: "The CRYPTEN secure-computation protocol is secure against information leakage against any static passive adversary corrupting up to |P|−1 of the |P| parties ... The proof of this lemma follows trivially from [9, 12, 22, 25]." Appendix B says that all functions "are compositions of secure functions ... secure because security is closed under composition [12]".
- Section 6.1: the extra rounds in 3PC "stem from the public division protocol, which requires additional communication rounds when more than two parties are involved to prevent wrap-around errors".

**Maintainer explanations in GitHub issues**
- Issue #103 (2020) asked why the wraps code applies only to 3+ players. Maintainer knottb called it "a workaround for truncation in the 3+ party case". He pointed to §5.1 of ABY3 (ePrint 2018/403) and Appendix C of arXiv 1910.05299 for the reason, and said the protocol "follows Algorithm 3 of [2]". — [Issue #103](https://github.com/facebookresearch/CrypTen/issues/103)
- Issue #400 (2022): lvdmaaten wrote that raising the precision "increases the probability of wrap-around errors in the truncation protocol ... a fundamental trade-off". Another maintainer (mohammad-alrubaie) got accurate results only up to 29 bits; elsewhere 22 bits was cited as the maximum recommended, with 16 preferred. — [Issue #400](https://github.com/facebookresearch/CrypTen/issues/400); [Issue #367](https://github.com/facebookresearch/CrypTen/issues/367)
- PR #313 (2021, "Fix 3PC division protocol"): a scaling refactor had caused "wrap-around errors in 3+ party division". The fix applies the correction to the raw shares, which is the `x.share -= correction.share` line above. — [PR #313](https://github.com/facebookresearch/CrypTen/pull/313)
- Issue #376: a 5-party MLP gave overflowed outputs for every world_size ≥ 2. Among the causes knottb listed: "Truncation overflow - Should happen with very low probability unless our code is broken." The issue is still open. — [Issue #376](https://github.com/facebookresearch/CrypTen/issues/376)
- Issue #439: a maintainer (gcormode) confirmed that multiplying by a precomputed public reciprocal does not avoid the wrap-around concern. — [Issue #439](https://github.com/facebookresearch/CrypTen/issues/439)

### Inferences
- The 2-party protocol is SecureML-style local share truncation, generalized to any integer divisor. It has the catastrophic-failure event (the int64 sum of shares wraps, probability about |x|/2^64 per element per the paper) and deterministic, share-dependent rounding.
- The 3+ party protocol is not ABY3's or Catrina–de Hoogh's `(r, r>>d)` truncation pair. It is "local division plus a secret-shared wrap correction". The output's rounding is still `Σ_i trunc(x_i / y)` plus a correction, so it is a deterministic function of the input shares and the dealer's `r`.
- Under the default config (TFP), each party can regenerate the others' randomness. The maintainers say this is "for development / debugging purposes only" (see Q3). Any security discussion therefore has to assume `provider: "TTP"`.

### Gaps
- No CrypTen documentation or test states the 2-party local truncation's exact failure probability under signed int64 shares and `trunc` rounding (rather than `floor`). The paper says only "x/Q".
- The appendix of arXiv 1910.05299 that knottb cites (a CrypTen predecessor paper) was not fetched or checked.

---

## Q2. Published attacks, critiques and papers that list CrypTen's truncation as insecure

### Takeaway
The only formal security result is Li et al. (USENIX Security 2023), Theorem 5.2.1. It shows that Catrina–de Hoogh-style probabilistic truncation, where `x + r` is opened and the same `r` masks the input and fixes the rounding, is not simulatable for the ideal probabilistic-truncation functionality, even against semi-honest adversaries. Li et al. never mention CrypTen. Curl (CAMLIS 2024) and SHAFT (NDSS 2025) explicitly apply the result to CrypTen, but they disagree on scope: Curl lists CrypTen's truncation without qualification, while SHAFT says only the ≥3-party protocol is insecure and the 2PC one "remains secure". Curl then argues that the issue goes away under a modified ideal functionality that leaks a random cutoff. No paper demonstrates an end-to-end input- or model-reconstruction attack on CrypTen through truncation. The documented practical problems are correctness failures: Curl measured about 16 catastrophic errors per 2^20 truncations of 48-bit values.

### Cited Findings

**Li, Duan, Huang, Hong, Zhang, Song — "Efficient 3PC for Binary Circuits with Application to Maliciously-Secure DNN Inference", USENIX Security 2023, §5.2** — [PDF](https://www.usenix.org/system/files/usenixsecurity23-li-yun.pdf)
- "we have found, as far as we know, for the first time a hidden security issue in many of the current probabilistic truncation protocols [11, 17, 32, 35, 36, 38] ... the root cause of the security issue is that the same randomness is used for both protecting the privacy of the secret value to be truncated, and sampling the 1-bit rounding error for the truncated value probabilistically. This is problematic when considering the joint distribution of the messages exchanged by the parties and the output of the protocol." The bracketed references are Catrina–de Hoogh 2010, Fantastic Four, SWIFT, ABY3, SecureML and BLAZE.
- "for a fixed input [x], whether the output x′ is rounding up or down is solely determined by r ... This means that x′ is fixed given the view of P1."
- Theorem 5.2.1: "the protocol TRUNCPR is not t-private for FtruncPr with statistical error ε according to the semi-honest security in [9]." The proof uses x = 2^{d−1}: the real output is fixed given P1's view, while the ideal output is a uniform bit.
- "We show that this security issue even appears in the semi-honest security." The authors' consequence: they switched to exact truncation, which needs 1.7–3.6× more AND gates in their MP-SPDZ counts (ResNet-50: 1.22e9 vs. 4.34e9).
- Appendix C.2: "As we argued in Section 5.2, the probabilistic truncation protocol is insecure", which is applied to SWIFT and Fantastic Four.
- **CrypTen is not cited or named anywhere in the paper.** A full-text search of the extracted PDF finds no match. Applying the result to CrypTen is the work of later papers.
- The result is formal non-simulatability. The paper does not demonstrate an attack that extracts data.

**Santos, Mouris, Ugurbil, Jarecki, Reis, Sengupta, de Vega — "Curl: Private LLMs through Wavelet-Encoded Look-Up Tables", CAMLIS 2024 / ePrint 2024/1127** — [CEUR-WS Vol-3920 paper02](https://ceur-ws.org/Vol-3920/paper02.pdf); [ePrint 2024/1127](https://eprint.iacr.org/2024/1127)
- §3.1: "Li et al. [45] pointed out that some efficient probabilistic truncation protocols fail to meet the criteria for standard simulation-based security [71], rendering them insecure in this framework. This includes Catrina and Hoogh's [24], **CrypTen's [12]**, and other proposals including [51, 11, 52]." "the rounding error u is a deterministic function of input x and an information which the protocol reveals."
- The proposed resolution: a modified functionality that "picks and reveals a 'cutoff' point s(f) chosen at random in Z_{2^f}, and sets the rounding error as u = 1 if x(f) ≥ s(f)". Theorem 3.1 proves that Escudero et al.'s TruncPr realizes it under stand-alone semi-honest security. The abstract claims to "resolve a long-standing debate regarding the security of widely used probabilistic truncation protocols".
- §3.3, "Comparison to CrypTen's Truncation": "CrypTen's truncation incurs a correctness error with probability 2^−(n−|x|)". For 48-bit products in a 64-bit ring that is 2^−16, so "we expect 16 random errors" over 2^20 truncations. "We verified this experimentally by running 2^20 CrypTen truncations of 48-bit elements 30 times, resulting in an average error of 15.83". The paper's figures here are internally inconsistent: it writes "which aligns with the expected value of 2^4" and also "at least 3,637,248 > 2^20 inner products" for GPT-2. The text extraction may also have garbled the exponents.
- "CrypTen's rounding error is linear in N because each party truncates their share of the input value x locally, i.e., [x′]_i = ⌊[x]_i/2^f⌋ ... can be up to N away from x(f). In contrast, ... [52] is at most 1 away." Curl uses Escudero et al. in place of CrypTen's truncation. Note that Mehmet Ugurbil, a Curl co-author, is the git user of this PriX repo.
- The critique "[Grotto's] use of deterministic truncation, although claiming improved security, falls short in speed" shows that Curl's authors defended probabilistic truncation.

**Kei & Chow — "SHAFT: Secure, Handy, Accurate and Fast Transformer Inference", NDSS 2025** — [NDSS PDF](https://ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf); later corrected version [ePrint 2025/2324](https://eprint.iacr.org/2025/2324)
- Footnote 15: "CrypTen has two truncation protocols: a non-interactive one for 2PC and an interactive one using precomputed randomness for MPC with ≥3 servers. Li et al. [40] show that the latter is insecure due to the misuse of precomputed randomness. **SHAFT uses the first one, which remains secure.**"
- Related work: "the experimental results of SecFormer rely on the 3PC truncation protocol from CrypTen, which has been found to be insecure [40]". In SHAFT's Table I, SecFormer is marked as not secure.
- SHAFT's own multiplication "is followed by a truncation that is non-interactive in 2PC".
- Conflict: Curl lists CrypTen's truncation as insecure under Li et al. without qualification, while SHAFT asserts that CrypTen's 2PC local truncation "remains secure". Neither paper proves its claim about the 2PC variant specifically.

**Harth-Kitzerow, Suresh, Carle — "SoK: Truncation Untangled: Scaling Fixed-Point Arithmetic for Privacy-Preserving Machine Learning to Large Models and Datasets", PoPETs 2025(4)** — [PDF](https://petsymposium.org/popets/2025/popets-2025-0135.pdf)
- "Security of Stochastic Truncation. Li et al. [28] raised concerns that stochastic truncation schemes are inherently insecure under standard security definitions of MPC [5], since the truncation output depends on the same randomness that masks the input share. This finding motivated Orca [22] to propose a stochastic truncation scheme that does not rely on the same randomness as the input share. However, Santos et al. [42] (Curl) showed that by using an alternative ideal functionality for stochastic truncation, all previously proposed truncation schemes can, in fact, be proven secure."
- The SoK describes SecureML's local truncation (`TS{L}`) as reconstructing to within 1 of the true value "with very high probability", generalized by ABY3 to 3PC. CrypTen is not named in the extracted text.

**Zhou et al. — "On Probabilistic Truncation in Privacy-Preserving Machine Learning", AAAI 2025** (arXiv predecessor "Bicoptor 2.0", [arXiv 2309.04909](https://arxiv.org/abs/2309.04909)) — [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/34458); [dblp](https://dblp.org/rec/conf/aaai/ZhouZWLSZC025)
- According to search-result snippets, it analyzes the open-source code of PPML frameworks that use probabilistic truncation, CrypTen among them. It reports that recommended precision settings in prior work are wrong and that errors come "mainly from simplified implementations" and incorrectly sampled randomness. It proposes non-interactive deterministic truncation. The AAAI PDF was blocked by bot protection. The arXiv v2 text that was fetched has no "CrypTen" match, so the CrypTen-specific findings could not be checked (see Gaps).

**MaSTer (Zbudila, Abidin, Preneel), ePrint 2024/1026, and the follow-up "Exploring Adversarial Attacks on the MaSTer Truncation Protocol"** — [ePrint 2024/1026](https://eprint.iacr.org/2024/1026.pdf); [COSIC blog](https://www.esat.kuleuven.be/cosic/blog/exploring-adversarial-attacks-on-the-master-truncation-protocol/)
- This work concerns ABY3/RSS truncation under malicious adversaries. The follow-up demonstrates an integrity (misclassification) attack in which a malicious party adds small truncation errors, which requires a shadow model. It does not target CrypTen and does not recover inputs. It is included only as the closest demonstrated "truncation attack" found.

**CryptGPU (Tan, Knott, Tian, Wu, IEEE S&P 2021)**, built on CrypTen — [arXiv 2104.10949](https://arxiv.org/abs/2104.10949)
- It uses ABY3's Π_trunc1 for 3-party RSS rather than CrypTen's wraps protocol, and treats the 1-bit error only as an accuracy question ("may introduce 1 bit of error in the least significant bit").

### Inferences
- Li et al.'s proof carries over directly to CrypTen's 3+ party wraps protocol. The rounding comes from `trunc(x_i/y)` of shares the parties hold plus the dealer's `r`, so for a fixed `x` the output is fixed given the coalition's view (in the dealer-assisted setting, the joint view of parties and dealer). Claim status: SHAFT asserts this; no paper gives a CrypTen-specific proof.
- The same argument applies to the **2-party local truncation**, against SHAFT's footnote. P0 holds `x_0`, and the output `trunc(x_0/2^f) + trunc((x − x_0)/2^f)` is fully determined by `x` and P0's view. At `x = 2^{f−1}` the real output is fixed given the view while the ideal FtruncPr output is a fresh bit, which is Li et al.'s proof with `x_0` in place of `x + r`. In addition, the catastrophic wrap event (probability about |x|/2^64) happens exactly when `x_0` and `x` fall in a specific relation. If the output is later revealed, a party learns an interval for `x` from its own share. Under Curl's modified functionality the cutoff is plausibly `x_0 mod 2^f`, so the 2PC rounding may realize Curl's functionality apart from the wrap failure. These are my derivations; I found no source that states or proves them for CrypTen's 2PC path.
- No source demonstrates a practical exploit: no reconstruction of inputs or weights in CrypTen inference or training from truncation rounding or wrap failures. The critiques are (i) formal non-simulatability, which is disputed in that Curl says a weaker functionality suffices, and (ii) correctness failure rates, measured by Curl.
- The papers the brief suggested (SIGMA, HELiKs, BOLT, Nimbus, PUMA) were not shown here to call CrypTen's truncation insecure. SIGMA's ePrint PDF was blocked. SHAFT, Curl and the Truncation Untangled SoK are the papers confirmed to discuss it.

### Gaps
- Bicoptor 2.0 / AAAI 2025: its exact CrypTen code findings are unverified because the AAAI PDF was blocked and the arXiv v2 text has no CrypTen match.
- SIGMA (PETS 2024, ePrint 2023/1269), Orca (S&P 2024), BOLT, Nimbus, HELiKs and PUMA: their related-work statements about CrypTen's truncation were not retrieved (ePrint was blocked, and there was not enough time for the rest). Orca motivated its truncation by Li et al., per the SoK, but whether it names CrypTen is unverified.
- SecFormer's dependence on CrypTen's 3PC truncation is stated only by SHAFT and was not checked in SecFormer itself.
- GuopengLin (issue #518) said he was "considering disclosing this vulnerability in an upcoming publication". No such publication was found.
- No theses or blog posts with a CrypTen-specific truncation attack were found.

---

## Q3. Does CrypTen's own documentation, README or issue tracker acknowledge the leakage?

### Takeaway
CrypTen's documentation acknowledges correctness failures (wrap-around probability, the dropped η term, the trade-off with precision bits), but never information leakage from truncation. The maintainers disclaim security in general: the README says "not production ready", and a maintainer wrote "we make no guarantees on the security of CrypTen as a whole". In 2025 an issue relayed Li et al.'s concern about CrypTen's truncation. That issue's main report is a separate leakage bug in CrypTen's RSS multiplication.

### Cited Findings
- README: "It is currently not production ready and its main use is as a research framework." It has no security-model or leakage section. — [README.md](https://github.com/facebookresearch/CrypTen/blob/main/README.md)
- Issue #450, "Is TFP (Trusted First Party) secure?" (2023): knottb answered, "Short answer is no - TFP is intended for development / debugging purposes only. Additionally, we make no guarantees on the security of CrypTen as a whole, but should serve as a research tool". TFP is still the default (`provider: "TFP"` in `configs/default.yaml`). — [Issue #450](https://github.com/facebookresearch/CrypTen/issues/450); [default.yaml](https://github.com/facebookresearch/CrypTen/blob/main/configs/default.yaml)
- Issue #518, "Report Information leakage vulnerability in the protocols of RSS in Crypten" (GuopengLin, opened 2024-10-23, still open):
  - The report says RSS `mul`/`matmul`/`conv*` omit the zero-sharing re-mask, so in `x*y*y` with `y` shares `[1,1,1]`, P0 learns x0, x1 and x2.
  - lvdmaaten: "I don't think the RSS protocol is used anywhere in CrypTen, but it lives in the codebase because @jeffreysijuntan used it to implement CryptGPU."
  - On 2025-02-18 the reporter added that, per Li et al. (USENIX Sec 2023), "the truncpr protocol in Crypten seems to be implemented based on these papers [SecureML, ABY3, Catrina–de Hoogh], and as a result, it may also be insecure." He said he had first reported it through Meta's Whitehat programme in October 2024.
  - He then said he submitted a PR fixing the RSS issue. No maintainer response on truncation appears in the thread.
  — [Issue #518](https://github.com/facebookresearch/CrypTen/issues/518)
- Correctness acknowledgements: the paper's Appendix C.1.1 ("incorrect results can be produced by our algorithm with small probability"); the `beaver.py` comment `# TODO: Incorporate eta_xr`; Issue #400 ("increases the probability of wrap-around errors in the truncation protocol"); PR #313 (a 3PC division bug). — [arXiv 2109.00984](https://arxiv.org/pdf/2109.00984); [beaver.py](https://github.com/facebookresearch/CrypTen/blob/main/crypten/mpc/primitives/beaver.py); [Issue #400](https://github.com/facebookresearch/CrypTen/issues/400); [PR #313](https://github.com/facebookresearch/CrypTen/pull/313)
- PR #345 (2022, still open): when the encoder scale is 1 (for example after `sign()`), integer division "will statistically round" rather than do float division. This is a correctness bug in the same `div_` path. — [PR #345](https://github.com/facebookresearch/CrypTen/pull/345)

### Inferences
- CrypTen's official position is "semi-honest secure (Lemma 1)" in the paper, softened in the issue tracker to "no guarantees". The Li et al. critique has never been answered on the record. A REST search of CrypTen issues for truncation, wraps, truncate, division, secure and leak finds no other thread on truncation leakage.

### Gaps
- Whether Meta's Whitehat programme acted on GuopengLin's October 2024 report is not public.
- The status of the PR he mentions for #518 was not checked.

---

## Q4. Do LUT-based or probabilistic-indexing schemes built on CrypTen-style truncation (Wave, SHAFT, Curl) inherit the problem?

### Takeaway
SHAFT inherits CrypTen's 2PC local truncation by design and argues that it is secure. That claim goes beyond what Li et al. cover, and the argument in Q2 suggests the same non-simulatability applies. Curl, built on CrypTen's API, replaced CrypTen's truncation with Escudero et al.'s TruncPr, so it does not inherit the local truncation; it relies instead on its own modified-functionality proof. Wave, Nillion's FSS successor, is described by its authors as using "deterministic truncation" for LUT indexing. PriX's own docs describe a Wave probabilistic variant in which each party shifts its own share of the LUT index, which is exactly CrypTen-style local truncation, and PriX rejects it.

### Cited Findings
- SHAFT uses CrypTen's non-interactive 2PC truncation ("SHAFT uses the first one, which remains secure"), and "Multiplying two floating-point values ... is followed by a truncation that is non-interactive in 2PC". Its softmax and GeLU analyses assume a truncation of t = 16 bits after each MatMul. — [SHAFT NDSS 2025](https://ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Curl: "We chose to implement truncation using the protocol of Escudero et al. [52] instead of CrypTen's truncation [12] because of correctness and rounding errors in the latter protocol." Its security rests on Theorem 3.1 (the modified functionality that leaks a random cutoff). — [Curl CAMLIS 2024](https://ceur-ws.org/Vol-3920/paper02.pdf)
- Wave: according to Nillion, "Thanks to the use of FSS we are able to perform a deterministic truncation and obtain the correct output of the lookup table". — [Nillion: From Ripple and Curl to Wave](https://nillion.com/news/from-ripple-and-curl-to-wave/)
- Context from the local repo (not an external source):
  - PriX `docs/benchmarks.md` says "Wave's probabilistic variant (`lut_indexing="wave_prob"`), where each party shifts its own share of the index, is local share truncation and is rejected, like `truncation="crypten"`; it cost the same rounds and bytes as `wave` at 7× the block error."
  - It also says "SHAFT and the CrypTen-style modes rely on local share truncation, which in 32 bits fails catastrophically with probability |x|/2^31 per element".
  - PriX `docs/security.md` states that local truncation "fails with probability |x|/2^64 per element ... and leaks information through MSB correlations" and is "unconditionally rejected".
  — [`docs/benchmarks.md`](../../docs/benchmarks.md), [`docs/security.md`](../../docs/security.md)

### Inferences
- Any scheme that computes a LUT index or bin by having each party shift its share locally inherits both issues: (i) catastrophic wrong-bin failures with probability about |x|/2^ℓ, which in a LUT means returning an arbitrary table entry, and (ii) share-determined rounding of the index, i.e. Li et al.-style non-simulatability. LUT indexing is worse than arithmetic truncation on both counts: an off-by-one index selects a different table entry rather than a 1-ulp error, and the failure rate rises sharply in smaller rings (see the PriX benchmarks note).
- PriX's claim that local truncation leaks "through MSB correlations" is the repo's own wording. No external source found uses it; the closest support is Li et al.'s joint-distribution argument and the dependence of the wrap event on the shares (Q2 Inferences).

### Gaps
- The Wave paper (PoPETs 2025) was not retrieved, so whether its published protocol or code includes a probabilistic local-shift indexing mode, and what its security claim for that mode is, is unverified. The only description of `wave_prob` is PriX's.
- No source was found on whether other CrypTen derivatives (SecFormer, MPCFormer, PUMA's predecessors on CrypTen, Iron's baselines) inherit the 3PC wraps truncation, apart from SHAFT's claim about SecFormer.
