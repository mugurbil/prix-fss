# CrypTen-lineage private transformer inference papers (2021-2026) and how their claims relate to SIGMA

Scope: CrypTen (NeurIPS 2021), MPCFormer (ICLR 2023), SecFormer (ACL Findings 2024), Curl (CAMLIS 2024), SHAFT (NDSS 2025), Ditto (ICML 2024, SPU), and Comet (S&P 2025, CrypTen). Sources are the papers' full text, extracted locally from the PDFs (all quotes are verbatim from that text), and the released code: local checkouts of SHAFT @ `e7536c9` and Curl @ `b114749`, and the MPCFormer and SecFormer GitHub repos read through raw.githubusercontent / the GitHub API. "Inference" marks my own reasoning, not a published claim.

## Per-paper matrix (summary)

| Paper | Parties / randomness | Ring, f | Truncation in the reported runs | Accuracy path that produced the table | Baselines | SIGMA claim |
|---|---|---|---|---|---|---|
| CrypTen 2021 | n parties, semi-honest, TTP (code default TFP) | Z_2^64, L=16 | 2PC: local share division; ≥3PC: wraps protocol, η term omitted | Accuracy not tabulated for transformers; ViT-B/16 timing only | — | — (predates) |
| MPCFormer 2023 | 2PC CrypTen (+TTP mentioned) | CrypTen default (64, 16) | CrypTen 2PC local (timing only) | **Plaintext PyTorch/HF** distillation and eval; CrypTen only for timing | own w/o{d}, w/o{p,d} | — (predates) |
| SecFormer 2024 | 2 compute servers + assistant T | CrypTen 16-bit precision | Code: WORLD_SIZE=2 → CrypTen 2PC **local** truncation (contradicts SHAFT's "3PC" claim) | **Plaintext fp32 PyTorch** with exact erf-GeLU and exact LayerNorm, 2Quad softmax; MPCFormer BERT-base numbers **copied** | MPCFormer copied; PUMA re-implemented on CrypTen | none (SIGMA only cited) |
| Curl 2024 | 2PC + trusted dealer (code: TFP inline) | Z_2^64, f=16 | EGK TruncPr (cutoff-revealing functionality) | QNLI BERT-Tiny 80.3% vs 81.4%; script runs single-process unless `--multiprocess` — path used unstated | Iron/MPCFormer/Puma/Bolt numbers appear quoted; CrypTen rerun | qualitative only, no SIGMA numbers |
| SHAFT 2025 | 2 servers, "MPC protocols or a semi-honest SP"; code default **TFP** | Z_2^64, f=16 | CrypTen 2PC **local** truncation ("remains secure") | **`--acc`: one process, world_size=1** → shares are the value, local truncation cannot wrap | SIGMA, BumbleBee, BOLT **quoted** (+ SIGMA time estimated by formula) | "outperforms SIGMA": 25-41% less comm, 1.3× faster BERT (estimated) |
| Ditto 2024 | 3PC RSS (SPU ABY3), honest majority | Z_2^ℓ, mixed bitwidths | SPU truncation (not inspected) | "pure fixed-point arithmetic during quantization and distillation"; MPC-vs-emulated path unstated | MPCFormer rerun on CPU, PUMA rerun | none |
| Comet 2025 | 2 servers + TTP, CrypTen | not stated | not stated (CrypTen default would be local) | unstated whether MPC or plaintext | Iron, Bolt, MPCFormer, SecFormer, Puma (non-linear layers re-implemented) | none (SIGMA only in related work) |

## CrypTen (Knott et al., NeurIPS 2021)

### Takeaway
CrypTen's 2PC truncation is local share division. The paper says it fails with probability x/Q and that 2PC implementations "assume this probability is negligible". Its nonlinearities are iterative (limit exp, Newton reciprocal and inverse sqrt) with fixed initial guesses, so their accurate domains are bounded. The paper reports transformer (ViT) timing but no transformer accuracy table.

### Cited Findings
- Threat model and randomness: Beaver triples and random bits "are supplied by a trusted third party (TTP)", and "CRYPTEN adopts a trusted third party for generating Beaver triples for efficiency reasons, but we are planning to add TTP-free solutions" — [CrypTen arXiv 2109.00984](https://arxiv.org/pdf/2109.00984)
- Ring and precision: Q = 2^64, "precision (L = 16 by default)", and "arithmetic secret shares are prone to wrap-around errors in which the sum of the shares [x]p exceeds the size of the ring, Q = 2^64" — [CrypTen](https://arxiv.org/pdf/2109.00984)
- Truncation: "the simple division method fails when θx ≠ 0, which happens with probability x/Q in the two-party case. Many MPC implementations specialize to the |P| = 2-party case and assume this probability is negligible … when |P| > 2 … we must account for the number of wraps". For the ≥3PC algorithm, "truncation will produce an error with probability P(η_xr ≠ 0) = ⌊B x̂⌉/Q" — [CrypTen App. C](https://arxiv.org/pdf/2109.00984)
- Code: in 2PC, `div_` runs `self.share.div_(y, rounding_mode="trunc")`; with world_size > 2 it calls `protocol.truncate` — local copy of the CrypTen code inside SHAFT, `baselines/third_party/shaft/crypten/mpc/primitives/arithmetic.py` lines 462-466 (same in Curl's fork, `curl/mpc/primitives/arithmetic.py` lines 489-493)
- Approximations: exp uses the limit approximation (1 + x/2^n)^(2^n). The reciprocal uses Newton-Raphson with "y0(x) = 3e^(0.5−x) + 0.003" and needs "0 < y0 < 2/x". Square root uses the inverse-square-root Newton update y_{n+1} = ½ y_n(3 − x y_n²) — [CrypTen App. C.2](https://arxiv.org/pdf/2109.00984)
- Transformer evaluation: a ViT-B/16 "in 8.47 seconds" for two parties. "All experiments were performed with the parties running in separate processes on a single machine", on Intel Skylake CPUs or P100 GPUs — [CrypTen §6](https://arxiv.org/pdf/2109.00984)
- A maintainer said TFP is "for development / debugging purposes only" ([Issue #450](https://github.com/facebookresearch/CrypTen/issues/450)). Other issues: a precision vs wrap "fundamental trade-off" ([#400](https://github.com/facebookresearch/CrypTen/issues/400)), a 5-party overflow report ([#376](https://github.com/facebookresearch/CrypTen/issues/376)), and an open RSS re-mask and truncpr report ([#518](https://github.com/facebookresearch/CrypTen/issues/518)). These are as summarised in `reports/attacks_on_crypten_truncation.md`; I did not re-fetch the issues in this pass.

### Inferences
- SIGMA's 12.2-19× speedup over CrypTen (below) is a comparison against CrypTen's 0-round local truncation, so it understates SIGMA's gain against a faithful-truncation CrypTen.

### Gaps
- I did not re-verify the GitHub issue texts in this pass.

## SIGMA (Gupta et al., PoPETs 2024): reference point

### Takeaway
SIGMA uses 2PC with a dealer, FSS, f = 12, ring 37-51 bits per model, and faithful truncation. Its accuracy is matched to PyTorch by choosing the bitwidth. Its CrypTen comparison counts online time only on GPUs. The key-size and online numbers that later papers quote come from SIGMA's Tables 5 and 9.

### Cited Findings
- "SIGMA provides standard 2PC security whereas Crypten is insecure due to local truncations. Even so, Sigma is 12.2− 19× faster than CrypTen and requires 8.4− 11.6× lower communication for small models (Table 5)" — [SIGMA §7](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- "we show that Sigma on original models beats MPCFormer on modified models by 6.4×" — [SIGMA §7](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Accuracy: "We set the precision f = 12, and the bitwidths to be large enough so that Sigma's accuracy matches that of PyTorch. In particular, for BERT-tiny a bitwidth of 37 suffices, whereas the other models require larger bitwidths (between 48 and 51)" — [SIGMA §7.0.2](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- SyTorch runs "with various backends, e.g., fixed-point cleartext or Sigma's protocols … the outputs from all backends are bitwise equivalent" — [SIGMA §6.0.3](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Hardware: "two machines connected via LAN with 9.4 Gbps bandwidth and 0.05 ms ping time. Each machine has 1 TB RAM, an A6000 GPU" — [SIGMA §7.0.3](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Table 5 (GPU, online): BERT-base CrypTen 21.55 s vs Sigma 1.72 s (12.5×), communication 8.34 vs 0.99 GB. GPT-2: 20.45 vs 1.51 s, 8.34 vs 0.82 GB. "Preprocessing costs are not included for both CrypTen and Sigma" — [SIGMA Table 5, §7.2](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- Table 9 (key size GB / generation s / online s): BERT-base 16.84 / 1.41 / 1.72; BERT-large 45.45 / 3.76 / 4.44; GPT2 14.29 / 1.25 / 1.51 — [SIGMA App. L, Table 9](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
- SIGMA concedes that its truncations are "costlier than (almost free) local truncations in CrypTen" — [SIGMA §1](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)

### Inferences
- The "bitwise equivalent" cleartext backend suggests SIGMA's Table 4 accuracy could have been computed with the fixed-point cleartext backend rather than a 2-party run. Because SIGMA's truncation is faithful, that emulation is exact for SIGMA, unlike for CrypTen-style local truncation. The paper does not state which backend produced Table 4.

### Gaps
- It is not stated whether SIGMA Table 4 came from the cleartext backend or a real 2PC run.

## MPCFormer (Li et al., ICLR 2023)

### Takeaway
MPCFormer replaces GeLU and softmax with quadratics and retrains by distillation. Its accuracy comes from plaintext HuggingFace/PyTorch training and evaluation. CrypTen is used only to measure time. It predates SIGMA, and SIGMA later beat it by 6.4× on unmodified models.

### Cited Findings
- Claim: "similar performance to BERTBASE, while being 5.3× faster. On the GLUE benchmark, it achieves 97% performance of BERTBASE with a 2.2× speedup" — [MPCFormer arXiv 2211.01452](https://arxiv.org/pdf/2211.01452)
- Setup: "two P3.2x AWS instances … Each instance is equipped with one Tesla V100 GPU, and 10GbE Ethernet bandwidth … Time breakdown is measured with CrypTen … We train and evaluate models based on HuggingFace" — [MPCFormer §5](https://arxiv.org/pdf/2211.01452)
- Sequence length "512 for the IMDb dataset and … 128 for GLUE datasets" — [MPCFormer §5.1](https://arxiv.org/pdf/2211.01452)
- Self-stated limitation: "our speedups and performance are tested on a single MPC system" — [MPCFormer §5.4](https://arxiv.org/pdf/2211.01452)
- Code: `src/main` (distillation and eval: `exp2.py`, `task_distill.py`, `transformer/modeling.py`) contains 0 references to CrypTen. `src/benchmark/README.md` says "To profile 2PC transformer, use profile_transformer.py. Set up two machines", and `profile_transformer.py` sets `WORLD_SIZE=2`. Latest commit `38cb42c` (2023-06-12) — [MPCFormer GitHub](https://github.com/MccRee177/MPCFormer)

### Inferences
- Both accuracy and timing used 2PC CrypTen semantics, but the accuracy tables never ran under MPC. Fixed-point error and truncation wraps are therefore absent from them.

### Gaps
- No OpenReview reviews were consulted.

## SecFormer (Luo et al., ACL Findings 2024)

### Takeaway
SecFormer runs 2 compute servers plus an assistant server on CrypTen. Its timing code uses CrypTen with WORLD_SIZE=2, which means local 2PC truncation. Its accuracy table is plaintext fp32 PyTorch with exact GeLU and exact LayerNorm, so the table never tests the paper's own GeLU/LayerNorm protocols. Its BERT-base MPCFormer numbers are copied. It does not compare with SIGMA.

### Cited Findings
- Claim: "SecFormer outperforms MPCFormer in performance, showing improvements of 3.4% and 24.7% for BERTBASE and BERTLARGE … SecFormer is 3.57 and 3.58 times faster than PUMA" — [SecFormer arXiv 2401.00793](https://arxiv.org/pdf/2401.00793)
- Threat model: "The SMPC engine contains three non-colluding servers … two computing servers Sj for j ∈ {0, 1} … and an assistant server T for generating random numbers" — [SecFormer §3](https://arxiv.org/pdf/2401.00793)
- Setup: "implemented SecFormer using CrypTen … utilized three Tesla V100 servers with a 10GB/s bandwidth"; "We also re-implement PUMA on CrypTen for consistency"; footnote: "CrypTen uses 16-bit computational precision" — [SecFormer §4.1, App.](https://arxiv.org/pdf/2401.00793)
- Table 2 note: "For BERTBASE, we directly use the results from (Li et al., 2023a)". The PUMA rows equal the plain-text rows exactly (e.g. BERT-base Avg 79.7 for both) — [SecFormer Table 2](https://arxiv.org/pdf/2401.00793)
- Code: `efficiency/profile_bert.py` sets `os.environ["WORLD_SIZE"] = str(2)` and calls `crypten.init()`; the README says "To profile the 2PC bert … Set up two machines". The accuracy scripts in `performance/knowledge_distill/` (`task_distill.py`, `exp2.py`, `transformer/modeling.py`) have 0 CrypTen references. `modeling.py` defines `gelu(x) = x*0.5*(1+torch.erf(x/sqrt(2)))` and an exact `BertLayerNorm` (`torch.sqrt(s + eps)`), with `2quad` softmax `(scores + 5) ** 2`. Commit `4c1db49` (2024-09-24) — [SecFormer GitHub](https://github.com/jinglong696/SecFormer)
- SHAFT says: "the experimental results of SecFormer rely on the 3PC truncation protocol from CrypTen, which has been found to be insecure [40]" — [SHAFT §II](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)

### Inferences
- SHAFT's claim about SecFormer conflicts with SecFormer's released code. In CrypTen the TTP runs at rank world_size and is not counted in it, so `WORLD_SIZE=2` takes the 2PC local `div_` path, not `beaver.truncate`. SecFormer therefore uses the same 2PC local truncation that SHAFT uses and calls secure. "Three servers" means 2 parties plus a TTP.
- SecFormer's reported accuracy measures the 2Quad softmax replacement plus distillation. It does not measure the error of its Fourier-series GeLU, its LayerNorm protocol, fixed point, or truncation.

### Gaps
- I did not check whether SecFormer's paper-time runs used the TTP or the TFP provider. Its code calls `crypten.init()` with the default config, and the CrypTen default is TFP.

## Curl (Santos et al., CAMLIS 2024; ePrint 2024/1127)

### Takeaway
Curl is 2PC with a dealer on CrypTen. It replaces CrypTen's truncation with EGK TruncPr, proved secure under a cutoff-revealing functionality, and supports this choice with a measured CrypTen wrap rate. Its accuracy evidence is one BERT-Tiny QNLI number, and its LLM comparisons do not include SIGMA numbers.

### Cited Findings
- Threat model: "We assume the parties are semi-honest … in the pre-processing model … or more commonly a trusted dealer … In Curl, we resort to the latter" — [Curl, CEUR Vol-3920](https://ceur-ws.org/Vol-3920/paper02.pdf)
- Wrap measurement: "CrypTen's truncation incurs a correctness error with probability 2^−(n−|x|) … 2^−(64−48) = 2^−16 … we expect 16 random errors … We verified this experimentally by running 2^20 CrypTen truncations of 48-bit elements 30 times, resulting in an average error of 15.83, which aligns with the expected value of 2^4. By contrast, the probabilistic truncation protocol of Escudero et al. [52] is always correct" — [Curl §3](https://ceur-ws.org/Vol-3920/paper02.pdf)
- On rounding: "CrypTen's rounding error is linear in N because each party truncates their share … the truncation protocol of [52] is at most 1 away" — [Curl §3](https://ceur-ws.org/Vol-3920/paper02.pdf)
- On SIGMA: "it demands significant computing and communication resources (e.g., 1 TB RAM and around 9Gbps communication link). Furthermore, its use of deterministic truncation, although claiming improved security, falls short in speed compared to probabilistic truncation methods" — [Curl §1](https://ceur-ws.org/Vol-3920/paper02.pdf)
- Hardware: "All parties run in separate processes on a c5n.9xlarge AWS instance with 36 vCPUs and 96 GB of memory", plus some runs on an RTX 4080 — [Curl §5](https://ceur-ws.org/Vol-3920/paper02.pdf)
- Accuracy: "Curl achieves an accuracy of 80.3% for encrypted BERT Tiny, which almost matches the plaintext accuracy (i.e., 81.4%)". Inverse sqrt needed "a comparison and two LUTs: a dense one between (0, 1] and a sparse one in (1, 256)" — [Curl §5.2](https://ceur-ws.org/Vol-3920/paper02.pdf)
- Table 3 (BERT-base, L=128): Iron 475 s / 13,663 rounds / 281 GB; MPCFormer 55.3 s / – / 12.1 GB; Puma 33.9 s / – / 10.8 GB; Bolt 185 s / 10,509 / 59.6 GB; Curl 22.5 s / 1,629 / 5.7 GB. The text says "Curl outperforms all other frameworks by at least 1.5×" — [Curl Table 3](https://ceur-ws.org/Vol-3920/paper02.pdf)
- Code @ `b114749` (2025-04-07): `configs/default.yaml` sets `trunc_method: prod: "egk"`, `lut: "egk"`. `examples/llms/classification.py` defaults `--multiprocess` to False and otherwise runs `_run_experiment` in-process; its docstring example uses `--world_size 2 --evaluator_size 2 --multiprocess` — local checkout `baselines/third_party/curl`

### Inferences
- The baseline rows in Table 3 (dashes for rounds, Bolt "WE") appear to be quoted from the BOLT paper rather than rerun. This is unverified.
- With EGK truncation, the "single process cannot wrap" artefact matters less for Curl than for SHAFT, because EGK has no wrap error within its range bound.

### Gaps
- Curl does not say whether the 80.3% QNLI number came from the `--multiprocess` path.
- The ePrint full text could not be fetched (403), so I used the CEUR version.

## SHAFT (Kei & Chow, NDSS 2025)

### Takeaway
SHAFT's headline "outperforms SIGMA" compares quoted SIGMA numbers, with SIGMA's offline key transfer added back in, against SHAFT's own estimates. SHAFT's estimates are computed from one-process compute time plus 2-process byte counts under CrypTen's default TFP provider, which generates randomness locally without traffic. Its GLUE accuracy (Table VIII) comes from the `--acc` path, a single process with world_size=1, where local truncation cannot wrap.

### Cited Findings
- Abstract claim: "SHAFT outperforms state-of-the-art SIGMA (PETS 2024) … SHAFT minimizes communication by 25-41% and matches SIGMA's running time while surpassing BumbleBee in running time by 4.6-5.3× on LANs and 2.9-4.4× on WANs" — [SHAFT NDSS](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- §V-C: "Despite using a larger bitwidth (64 vs. 50), SHAFT is 1.3× faster for BERT models and has comparable running time for GPT-2 on LAN, while reducing communication by 25-41%" — [SHAFT §V-C](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Baselines quoted: "As the code of SIGMA and BumbleBee were not available and we could not compile the code of BOLT, we quote their results" — [SHAFT §V-C](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Timing is estimated: "The running time of SHAFT is calculated as: computation time + 2 × communication ÷ bandwidth + rounds × latency". For SIGMA: "the estimated running-time lower bound is: computation time + key generation time + 2 × (communication + key size) ÷ bandwidth" — [SHAFT §V-C](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Table VII (time s LAN / WAN / comm GB): BERT-base SIGMA †38.42 / – / 17.68 vs SHAFT 28.60 / 66.46 / 10.46. BERT-large SIGMA †103.30 / – / 47.69 vs SHAFT 77.13 / 176.21 / 28.46. GPT-2 (ℓ=128) SIGMA †32.68 / – / 14.99 vs SHAFT †32.59 / 73.47 / 11.27. "†: Here, we estimate running time by assuming (1 Gbps, 0.05 ms) for LAN" — [SHAFT Table VII](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Costs: "we do not separate offline and online costs (CrypTen comes with no easy phase separation)" — [SHAFT §V-A](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Truncation: "Multiplying two floating-point values (of precision t) is followed by a truncation that is non-interactive in 2PC". Footnote 15: "Li et al. [40] show that the latter [≥3-server protocol] is insecure … SHAFT uses the first one, which remains secure" — [SHAFT §III, §VI](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Randomness: "some needing precomputed triples obtained from MPC protocols or a semi-honest SP". The code default is `provider: "TFP"` in `configs/default.yaml`, with `precision_bits: 16` — [SHAFT §IV-A](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf); local `baselines/third_party/shaft/configs/default.yaml`
- Approximations: softmax is an ODE with clipping, "we set t = 16, a = −4, b = 12", "log2(ℓ)+2t+3 = 41 rounds". GeLU is "K-term FS … for the input range (−4, 4) … we fix K = 8" — [SHAFT §IV-B/C](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Accuracy (Table VIII, BERT-base, full validation sets): QNLI 90.77% plaintext vs 90.38% SHAFT; SST-2 92.66% vs 92.20%; CoLA MCC 0.5778 vs 0.5685 — [SHAFT Table VIII](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Artifact E4, which reproduces Table VIII: "$ bash test_bert_base_acc.sh … metric: {'accuracy': 0.9220183486238532} running time: 3804.113387823105s". E3 computes time as "6.93 + 2× 10.46 ÷ 1 + 1495× (0.5 ÷ 1000) = 28.60 s". The AE tag is `ndss-25-ae`, also on Zenodo `10.5281/zenodo.14253770` — [SHAFT Artifact Appendix](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Hardware: "Intel Xeon Gold 5318Y CPUs at 2.10 GHz, two NVIDIA A40 GPUs … each party is assigned a GPU, and all experiments run in separate processes on the same machine" — [SHAFT §V-A](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)
- Code, verified at HEAD `e7536c9` and at tag `ndss-25-ae` (= `c60c424`). The two `__main__` blocks are identical:
  - `if args.comp: … main()` / `elif args.acc: with cfg.temp_override({"cost.estimate_cost": False}): main()` / `else: launcher = MultiProcessLauncher(2, main)`.
  - `main()` calls `ct.init()` (line 361) with no RANK/WORLD_SIZE set. CrypTen's `comm._init(... rank=0, world_size=1)` defaults (`crypten/communicator/__init__.py` line 24) and `DistributedCommunicator.initialize` writes `WORLD_SIZE = world_size` when it is unset.
  - `test_bert_base_acc.sh` passes `--acc`, `test_bert_base_128_comp.sh` passes `--comp` (also one process), and `test_bert_base_128_comm.sh` passes neither, so it runs two processes.
  - Source: `baselines/third_party/shaft/examples/text-classification/run_glue_private.py` lines 405-426.

### Inferences
- **Accuracy path (verified from code):** With world_size=1 each "share" is the whole fixed-point value. `div_(…, rounding_mode="trunc")` is then exact truncation toward zero, with no wrap and no per-party rounding error. Table VIII therefore reflects the 64-bit, f=16 fixed point and the ODE/Fourier approximations, but not the 2PC local-truncation failure Curl measured (~16 per 2^20 for 48-bit products).
- **Time and communication path:** "comp time" comes from a single process and bytes/rounds from a 2-process run. Under TFP, triples come from shared seeds with no traffic. SHAFT's 10.46 GB therefore excludes any cost of correlated randomness. Its SIGMA figure 17.68 GB roughly equals SIGMA's key size plus online communication from Tables 9 and 5 (16.84 + 0.99 = 17.83 GB). This is an inference: SHAFT does not give the derivation.
- Check of SHAFT's SIGMA time estimate: 1.72 + 1.41 + 2 × 17.68 / 1 = 38.49 s, against the 38.42 s that SHAFT prints, so the formula reproduces it to within 0.2%. SIGMA's own measured online time for BERT-base is 1.72 s at 9.4 Gbps. The "1.3× faster" claim therefore compares SIGMA with its dealer key transfer included against SHAFT with free randomness and the cheapest truncation.
- **Security of the setting SHAFT measured:** SHAFT says 2PC local truncation "remains secure", which conflicts with SIGMA ("insecure local truncations") and Curl (correctness error). PriX's own audit (paper §7) adds that the Fourier mask is not reduced modulo the period. That point is repo context, not an external source.

### Gaps
- No OpenReview or NDSS reviews are available.
- I did not verify SHAFT's ViT accuracy (none is reported) or its GPT-2 quality metric (none is reported).

## Ditto (Wu et al., ICML 2024): SPU-based, quantization-focused

### Takeaway
Ditto is honest-majority 3PC on SPU, not CrypTen. It compares with MPCFormer and PUMA, which it reran, not with SIGMA. It is in a different threat model, so it cannot be compared directly with SIGMA.

### Cited Findings
- Claim: "Ditto is about 3.14 ∼ 4.40× faster than MPCFormer (ICLR 2023) and 1.44 ∼ 2.35× faster than the state-of-the-art work PUMA" — [Ditto arXiv 2405.05525](https://arxiv.org/pdf/2405.05525)
- Setting: "2-out-of-3 replicated secret sharing (RSS) … ring Z_2^ℓ", "secure outsourced 3PC setting" — [Ditto §3-4](https://arxiv.org/pdf/2405.05525)
- Setup: "We implement Ditto upon the framework SecretFlow-SPU … We use pure fixed-point arithmetic during the quantization and distillation procedure … one AMD Ryzen CPU (32 cores and 3.60GHz) and 256GB of RAM … LAN … 5Gbps and 0.4ms … WAN … 400Mbps and 40ms … Linux tc"; "MPCFormer is configured to run on CPU for fair comparisons" — [Ditto §5](https://arxiv.org/pdf/2405.05525)
- Sequence lengths: 128 for BERT and 50 for GPT-2 (Wikitext-103) for utility; efficiency runs use 32, 64, 128 and 256. Table 2 for BERT-base at L=128 gives (comm GB / time s) PUMA 10.59 / 43.98 and Ditto 4.35 / 30.58 — [Ditto Table 2](https://arxiv.org/pdf/2405.05525)

### Gaps
- The paper does not state whether Table 1 utility came from SPU execution or a fixed-point plaintext emulation.
- I did not inspect the truncation protocol or the code release.

## Comet (S&P 2025): CrypTen-based, compares with SecFormer and others but not SIGMA

### Cited Findings
- "Comet is implemented based on Crypten". It uses "two servers for MPC computation node and one for user node", and "All correlated randomness … is generated and distributed by a trusted third party (TTP)". Hardware: "Intel 8458P@2.7GHz CPU, an NVIDIA A100 GPU, and 256GB of memory. The bandwidth between the servers is 5Gbps". The baselines are Iron, Bolt, MPCFormer, SecFormer and Puma, with "their non-linear layer implementations". It claims "a 1.87x-2.63x speedup and a 1.94x-2.64x communication reduction" — [Comet arXiv HTML 2505.07239](https://arxiv.org/html/2505.07239) (read through a summarising fetch; quotes as returned)

### Gaps
- Ring, truncation and accuracy path are not stated in the part read. The fetch noted a probable typo in Table III (MBPP 22.4 vs 91.2).

## Other CrypTen-based papers (PriViT, SAL-ViT, MPCViT, CENTAUR, MPCache)

### Takeaway
I found no other CrypTen- or Curl-based transformer paper from 2023-2026 that reports numbers against SIGMA, apart from SHAFT.

### Cited Findings
- CENTAUR (permutation plus SMPC) claims to "boost inference speed by 5.0-30.4 times". The abstract names no backend and no SIGMA baseline — [arXiv 2412.10652](https://arxiv.org/abs/2412.10652)
- A search for "CrypTen … compared with SIGMA" surfaced only SHAFT, SIGMA and Fission — [search: SHAFT ePrint](https://eprint.iacr.org/2025/2324.pdf), [Fission ePrint 2025/653](https://eprint.iacr.org/2025/653.pdf)

### Gaps
- I did not examine PriViT, SAL-ViT, MPCViT or MPCache (the tool budget ran out). They mostly predate SIGMA or target ViT retraining.
- The Fission ePrint returned 403. Fission is Curl-based and co-authored by the PriX author.

## Cross-paper relations

### Takeaway
None of the CrypTen-lineage papers measured accuracy in a real 2-party execution in which CrypTen's local truncation can wrap, except possibly Curl, whose path is unstated and which uses EGK anyway. MPCFormer and SecFormer measure plaintext fp32 PyTorch. SHAFT measures a 1-party CrypTen run. Every SIGMA comparison in the lineage is a quoted-number comparison: SHAFT's is estimated by formula and Curl's is qualitative. Truncation security is claimed inconsistently, and SHAFT's characterisation of SecFormer conflicts with SecFormer's own code.

### Cited Findings
- Who says what about CrypTen 2PC local truncation: SIGMA calls it insecure ([SIGMA](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)); Curl calls it incorrect at about 2^−16 per call for 48-bit products ([Curl](https://ceur-ws.org/Vol-3920/paper02.pdf)); SHAFT says it "remains secure" ([SHAFT](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)). CrypTen itself says 2PC implementations "assume this probability is negligible" ([CrypTen](https://arxiv.org/pdf/2109.00984)).
- Copying chain: SecFormer copies MPCFormer's BERT-base accuracies ([SecFormer Table 2](https://arxiv.org/pdf/2401.00793)), and SHAFT quotes SIGMA, BumbleBee and BOLT ([SHAFT §V-C](https://www.ndss-symposium.org/wp-content/uploads/2025-2287-paper.pdf)). Ditto reran MPCFormer and PUMA ([Ditto](https://arxiv.org/pdf/2405.05525)), and SIGMA reran CrypTen on GPUs ([SIGMA Table 5](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)).

### Inferences
- For PriX §6.7: SHAFT's "outperforms SIGMA" rests on SIGMA's offline key transfer at 1 Gbps (about 35 of the 38.4 s), TFP's uncounted randomness, and 0-round local truncation. Equalising any one of these would likely reverse the time claim. This is an inference from SHAFT's own formula and SIGMA Table 9.
- The 1-party `--acc` path is the main reason SHAFT's Table VIII cannot show wrap failures. A 2-party rerun of `test_bert_base_acc.sh`, with `--acc` removed so that MultiProcessLauncher is used, would be the direct check. Nobody has published one.

### Gaps
- Exact OpenReview discussions for MPCFormer (ICLR 2023) and Ditto (ICML 2024) were not consulted.
