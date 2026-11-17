# Citation performance of MPC / PPML frameworks and private-inference papers comparable to CrypTen (as of 2026-11-14)

Method note (applies to every number below). All citation counts and per-year histories were retrieved on 2026-11-14 (19:30-20:10 UTC) from the Semantic Scholar (S2) Graph API (`/graph/v1/paper/batch` and `/paper/search/match`, fields `citationCount, influentialCitationCount, citations.year`), with a generic client name. Per-year numbers are counts of citing papers by the citing paper's S2 publication year; a few citing papers have no year, so rows do not always sum to the total. 2026 is year-to-date (about 10.5 of 12 months, plus indexing lag), so 2026 is NOT comparable to full years without scaling (a flat paper would show about 87% of its 2025 count). "Cites/yr" = total / years since the S2 publication date (mid-year assumed when S2 has no date). GitHub stars/forks/archival status come from the GitHub REST API and PyPI versions from the PyPI JSON API, same date. Google Scholar could not be accessed (automated requests are redirected to a sign-in/sync page) and the OpenAlex keyless daily budget was exhausted, so there is NO Google Scholar or OpenAlex cross-check; Google Scholar counts are normally higher than S2 counts, so treat these as lower bounds and use them for relative comparison. Venue, origin and framework-vs-protocol labels in the main table are the researcher's classification from paper/repo metadata and background knowledge (S2's own venue field often says only "IACR Cryptology ePrint Archive"); they were not individually re-verified in this session.

## Citation counts, venue, origin, code and adoption signals for each system

### Takeaway
On S2, CrypTen has 592 citations (about 115/yr, 157 in 2025), which puts it 9th in this field behind the 2015-2018 "founding" protocol papers (SecureML 2258, CryptoNets 2066, Gazelle 1193, ABY3 967, ABY 966, MiniONN 845) and MP-SPDZ (733) and Delphi (620); in 2025 it tied MP-SPDZ as the most-cited framework paper per year. Among Transformer-era papers, no one exceeds about 230 total: Iron 231, BOLT 209, THE-X 191, BumbleBee 166, MPCFormer 159, SIGMA 158, NEXUS 145, PUMA 135; SPU has 75, SHAFT 53, Nimbus 37, Curl 13.

### Cited Findings
Main table, sorted by S2 total. Columns: total S2 citations; S2 "highly influential" citations; cites/yr; citing papers per year 2023/2024/2025/2026-YTD; peak full year (count). Each name links to its S2 paper page. Source for all citation columns: [Semantic Scholar Graph API](https://api.semanticscholar.org/api-docs/graph), retrieved 2026-11-14. Star counts: GitHub API for the named repo, retrieved 2026-11-14.

| System | Venue | Venue type | Origin | Kind | Code / stars / pip | S2 cites | Infl. | Cites/yr | 2023/24/25/26ytd | Peak yr (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| [SecureML](https://www.semanticscholar.org/paper/2b7f9117eb6608a58be4c078ca3d69c0e5ccb875) | IEEE S&P 2017 | Sec | Acad+industry (UMD/Visa Research) | Protocol | no official release | 2258 | 333 | 238 | 294/295/287/201 | 2020 (303) |
| [CryptoNets](https://www.semanticscholar.org/paper/c80d112ce59c72f943dc7b3e56e4c77dc3af1146) | ICML 2016 | ML | Industry (Microsoft Research) | Protocol (HE) | n/a | 2066 | 227 | 198 | 249/234/240/214 | 2020 (254) |
| [Gazelle](https://www.semanticscholar.org/paper/c519be94d6a99ec80f60d7369cc2587c485c8304) | USENIX Security 2018 | Sec | Academic (MIT) | Protocol | n/a | 1193 | 215 | 135 | 174/151/167/139 | 2023 (174) |
| [ABY3](https://www.semanticscholar.org/paper/61306b52c2d292928f7cbb2f2ef5711d15a2566c) | ACM CCS 2018 | Sec | Academic+industry (OSU/Visa) | Framework/protocol suite | ladnir/aby3 215 stars | 967 | 175 | 120 | 132/154/153/110 | 2024 (154) |
| [ABY](https://www.semanticscholar.org/paper/20b5b5c25e2b56693b38fe7f69caddca78872085) | NDSS 2015 | Sec | Academic (TU Darmstadt) | Framework (C++) | encryptogroup/ABY 499 stars | 966 | 175 | 82 | 131/125/98/66 | 2023 (131) |
| [MiniONN](https://www.semanticscholar.org/paper/29b14b6f0aee8cb3ea6da4a5b08a21aaa868bba1) | ACM CCS 2017 | Sec | Academic (Aalto) | Protocol | n/a | 845 | 130 | 93 | 112/106/84/54 | 2023 (112) |
| [MP-SPDZ](https://www.semanticscholar.org/paper/3c847fb53229a51dd7c0b5919179d1f453731bb7) | ACM CCS 2020 | Sec | Gov research lab (CSIRO Data61) | Framework (general MPC) | data61/MP-SPDZ 1199 stars, active (push 2026-11-13) | 733 | 132 | 121 | 113/120/157/131 | 2025 (157) |
| [Delphi](https://www.semanticscholar.org/paper/064455ab95783c2dfd161bfa3b41475d84e5c608) | USENIX Security 2020 | Sec | Academic (UC Berkeley) | Protocol/system | mc2-project/delphi 131 stars | 620 | 116 | 103 | 128/112/110/71 | 2023 (128) |
| [CrypTen](https://www.semanticscholar.org/paper/7eb733c8ac1b3d1dd8b50e066ddae10769e3b46e) | NeurIPS 2021 | ML | Industry (Meta/Facebook AI) | Framework (PyTorch) | facebookresearch/CrypTen 1648 stars, 303 forks, archived; pip `crypten` 0.4.1 (2022-12) | 592 | 91 | 115 | 102/123/157/105 | 2025 (157) |
| [Chameleon](https://www.semanticscholar.org/paper/3888f7c3069fbe827175e8e69ed9e44c0b1c423d) | AsiaCCS 2018 | Sec | Academic (UCSD/TU Darmstadt) | Protocol/framework | n/a | 567 | 46 | 64 | 79/70/60/31 | 2020 (80) |
| [PySyft paper](https://www.semanticscholar.org/paper/76c6d39edecdb943ce0f68f5a44e6608db96e383) | arXiv 2018 (PPML workshop) | ML wkshp | Community/startup (OpenMined) | Framework | OpenMined/PySyft 10056 stars; pip `syft` 0.10.1 (2026-11) | 514 | 27 | 64 | 69/37/44/22 | 2021 (101) |
| [SecureNN](https://www.semanticscholar.org/paper/ae4bce3e42f47889054ca311e7d82111cd920974) | PoPETs 2019 | Sec/privacy | Academic+industry (Princeton/MSR) | Protocol | snwagh/securenn-public 130 stars | 508 | 72 | 69 | 77/84/77/48 | 2024 (84) |
| [CrypTFlow2](https://www.semanticscholar.org/paper/ad39e3cca72e8df981c11bb916d5a5ef3e6c3a1a) | ACM CCS 2020 | Sec | Industry (Microsoft Research India) | Protocol + library (SCI in EzPC) | mpc-msri/EzPC 451 stars (shared) | 501 | 131 | 82 | 88/100/110/95 | 2025 (110) |
| [DeepSecure](https://www.semanticscholar.org/paper/3625202d710db29ee117f7502d86901f50f92e1c) | DAC 2018 | Design automation | Academic (UCSD/Rice) | Protocol (GC) | n/a | 464 | 33 | 49 | 46/60/33/23 | 2020 (81) |
| [Falcon](https://www.semanticscholar.org/paper/926b2495999895300e5ea8aecbfca11a9c8a8e7a) | PoPETs 2021 | Sec/privacy | Academic+industry | Protocol/framework | snwagh/falcon-public 95 stars | 421 | 85 | 64 | 76/85/81/44 | 2024 (85) |
| [Cheetah](https://www.semanticscholar.org/paper/0a68b0282c5ad62da67dfaa77a1f5c4a2e384c95) | USENIX Security 2022 | Sec | Industry (Alibaba) | Protocol | Alibaba-Gemini-Lab/OpenCheetah 215 stars, archived | 349 | 101 | 80 | 73/65/94/69 | 2025 (94) |
| [XONN](https://www.semanticscholar.org/paper/76540cbfa23772f0c3584cab7a395b1d3ad2f158) | USENIX Security 2019 | Sec | Academic+industry (UCSD/MSR) | Protocol | n/a | 321 | 48 | 41 | 51/40/36/18 | 2021 (59) |
| [CrypTFlow](https://www.semanticscholar.org/paper/5a2a7bcb24488a4ee938e376cc876d7c2fe115a7) | IEEE S&P 2020 | Sec | Industry (MSR India) | Compiler/system | mpc-msri/EzPC 451 (shared) | 307 | 33 | 43 | 49/52/41/22 | 2024 (52) |
| [CryptGPU](https://www.semanticscholar.org/paper/975a71b9fb575c3de88294509f2a3c216bdf3287) | IEEE S&P 2021 | Sec | Academic+Meta (built on CrypTen) | System on CrypTen | jeffreysijuntan/CryptGPU 94 stars | 264 | 40 | 47 | 58/56/62/32 | 2025 (62) |
| [Trident](https://www.semanticscholar.org/paper/0e54e1d7ca6d795bb5e6bd9ad9291af46fbcaa72) | NDSS 2020 | Sec | Academic (IISc) | Protocol | n/a | 245 | 22 | 35 | 43/47/37/11 | 2024 (47) |
| [BLAZE](https://www.semanticscholar.org/paper/8345a0f98f436b85db22a6b5eb0165da0bcab91a) | NDSS 2020 | Sec | Academic (IISc) | Protocol | n/a | 243 | 23 | 37 | 45/44/38/20 | 2023 (45) |
| [Iron](https://www.semanticscholar.org/paper/37a860cbc0a3334d446d72cab166a9c63e489442) | NeurIPS 2022 | ML | Academic+industry (China) | Protocol | xingpz2008/Iron 30 stars (officialness unverified) | 231 | 40 | 53 | 22/45/76/82 | 2025 (76) |
| [nGraph-HE](https://www.semanticscholar.org/paper/282913d1ce562a9432227738313c7a22869ddba4) | ACM CF 2019 | Systems | Industry (Intel) | Framework (HE compiler) | n/a | 214 | 17 | 26 | 37/26/29/26 | 2023 (37) |
| [BOLT](https://www.semanticscholar.org/paper/0f7bbe9837026560a934de8a74d233678bd55f57) | IEEE S&P 2024 | Sec | Academic+industry (CMU/ByteDance etc.) | Protocol | Clive2312/BOLT 38 stars | 209 | 50 | 84 | 5/27/81/93 | 2025 (81) |
| [THE-X](https://www.semanticscholar.org/paper/45cb47f6d7bb749b7c80b6f3f19894b92acc3495) | ACL Findings 2022 | ML/NLP | Academic+industry (MSRA) | Protocol (HE) | n/a | 191 | 15 | 43 | 30/45/53/52 | 2025 (53) |
| [SiRnn](https://www.semanticscholar.org/paper/040c58928a9ff3d4373f23868313c49b0744643d) | IEEE S&P 2021 | Sec | Industry (MSR India) | Library (in EzPC) | EzPC 451 (shared) | 180 | 42 | 33 | 40/33/40/47 | 2025 (40) |
| [BumbleBee](https://www.semanticscholar.org/paper/6a128a8b9078469dfd28dcfee1b9fdce54e6c31d) | NDSS 2025 (ePrint 2023) | Sec | Industry (Ant Group) | Protocol on SPU | AntCPLab/OpenBumbleBee 62 stars | 166 | 39 | 49 | 1/19/58/86 | 2025 (58) |
| [MPCFormer](https://www.semanticscholar.org/paper/2701d5b55ddacbdc82bc33901451f593a92127f1) | ICLR 2023 | ML | Academic (CMU/Berkeley etc.), on CrypTen | Method (distillation + approximations) on CrypTen | DachengLi1/MPCFormer 101 stars | 159 | 42 | 40 | 26/41/41/43 | 2025 (41) |
| [SIGMA](https://www.semanticscholar.org/paper/8d8e8f5cfdd68691043f2ff97e155715f8b70fbe) | PoPETs 2024 | Sec/privacy | Industry (MSR India) | Protocol/system (FSS, GPU) | EzPC 451 (shared, GPU-MPC) | 158 | 24 | 76 | 5/37/49/57 | 2025 (49) |
| [AriaNN](https://www.semanticscholar.org/paper/8d50bfbcd4ce26e605f3b55832112e009ab3b05e) | PoPETs 2022 | Sec/privacy | Academic (INRIA)+OpenMined | Protocol (FSS) | in PySyft ecosystem | 146 | 23 | 23 | 31/22/33/17 | 2025 (33) |
| [NEXUS](https://www.semanticscholar.org/paper/6d456af5f58dd619d75ceeea23f08dee98065fa9) | NDSS 2025 (ePrint 2024) | Sec | Academic (ZJU) | Protocol (HE) | zju-abclab/NEXUS 144 stars | 145 | 37 | 61 | 2/12/48/78 | 2025 (48) |
| [Piranha](https://www.semanticscholar.org/paper/e2e53ec60c9bb312bf46f6511f2d75b4b1ea5c39) | USENIX Security 2022 | Sec | Academic (UC Berkeley) | Framework/platform (GPU) | ucbrise/piranha 108 stars, last push 2023-04 | 139 | 30 | 32 | 26/32/45/22 | 2025 (45) |
| [EzPC](https://www.semanticscholar.org/paper/4b9eb79dfaedb129372c0bf9fbaee2995f39f64d) | EuroS&P 2019 | Sec | Industry (MSR India) | Framework/compiler | mpc-msri/EzPC 451 stars | 139 | 13 | 19 | 22/21/26/22 | 2025 (26) |
| [PUMA](https://www.semanticscholar.org/paper/5d74e5fe624aa81c94a6ecf74436fce214ebd0b2) | arXiv 2023 (S2 venue: Security and Safety) | preprint/journal | Industry (Ant Group) | Protocol on SPU | in secretflow/spu examples | 135 | 28 | 41 | 9/32/50/41 | 2025 (50) |
| [MUSE](https://www.semanticscholar.org/paper/47253c02905d0220789a86548133bce92afda41c) | USENIX Security 2021 | Sec | Academic (Berkeley) | Protocol (malicious client) | n/a | 126 | 19 | 23 | 26/21/33/20 | 2025 (33) |
| [MOTION](https://www.semanticscholar.org/paper/f2947226f6aaf55965093085cec32cd79327bea8) | ACM TOPS 2022 | Sec journal | Academic (TU Darmstadt) | Framework (C++) | encryptogroup/MOTION 94 stars | 95 | 15 | 20 | 14/13/21/16 | 2025 (21) |
| [Keller-Sun quantized training](https://www.semanticscholar.org/paper/f6163f4b95b3190c82f9c3d20679fc7ead33bee7) | ICML 2022 | ML | Gov lab (Data61), on MP-SPDZ | Method on MP-SPDZ | in MP-SPDZ | 94 | 14 | 18 | 22/27/20/16 | 2024 (27) |
| [TF Encrypted](https://www.semanticscholar.org/paper/5fcec4fa54d4c1bfacbb00f4efdedcaea30aef4b) | arXiv 2018 (PPML workshop) | ML wkshp | Startup/community (Dropout Labs) | Framework (TensorFlow) | tf-encrypted 1241 stars; pip `tf-encrypted` 0.9.1 (2023-02) | 87 | 7 | 11 | 6/8/8/4 | 2020 (24) |
| [LLAMA](https://www.semanticscholar.org/paper/3b30c63fa60a840cd3661985e65213ec6344bdb5) | PoPETs 2022 | Sec/privacy | Industry (MSR India) | Library (FSS) | EzPC (shared) | 81 | 12 | 20 | 14/19/23/16 | 2025 (23) |
| [SecretFlow-SPU](https://www.semanticscholar.org/paper/dfdec891ad57ef80bbc98f6017a927c8d1998db7) | USENIX ATC 2023 | Systems | Industry (Ant Group) | Framework (JAX/XLA front end) | secretflow/spu 330 stars, 146 forks, active; pip `spu` 0.9.5 (2025-11); secretflow/secretflow 2719 stars | 75 | 11 | 22 | 5/18/29/21 | 2025 (29) |
| [GForce](https://www.semanticscholar.org/paper/b91e076a75f58b398487b1ce1d2f4fc7e9fa6660) | USENIX Security 2021 | Sec | Academic (CUHK) | Protocol (GPU) | n/a | 70 | 6 | 13 | 20/8/18/10 | 2023 (20) |
| [Orca](https://www.semanticscholar.org/paper/473bc17b6ea1736821b502d71486eb4d62966826) | IEEE S&P 2024 | Sec | Industry (MSR India) | Protocol/system (FSS GPU) | EzPC (shared) | 69 | 6 | 28 | 3/10/34/21 | 2025 (34) |
| [Privformer](https://www.semanticscholar.org/paper/9c09e1d376df80dbea629fd4bd9d46eef4040c46) | EuroS&P 2023 | Sec | Industry/academic (NTT, Japan) | Protocol (3PC) | n/a | 61 | 4 | 18 | 5/14/29/12 | 2025 (29) |
| [SoK: Cryptographic NN Computation](https://www.semanticscholar.org/paper/f1a98c0c4d0050c7b7940945c148b14c03f8ee08) | IEEE S&P 2023 | Sec | Academic | Survey/SoK | n/a | 59 | 6 | 17 | 9/15/16/15 | 2025 (16) |
| [SHAFT](https://www.semanticscholar.org/paper/cd4e4ed6dc6f6d7658943a2c0267e788eca9f145) | NDSS 2025 | Sec | Academic (CUHK), on CrypTen | Protocol/system on CrypTen | andeskyl/SHAFT 30 stars; `pip install .` from source | 53 | 9 | 39 | 1/2/7/42 | 2025 (7) |
| [SecFormer](https://www.semanticscholar.org/paper/3dc535e120e4f41ece11f0c40e7d0b1c97ad53ba) | ACL 2024 | ML/NLP | Academic (China), on CrypTen | Method on CrypTen | n/a | 51 | 4 | 18 | 3/1/20/27 | 2025 (20) |
| [Wang et al. (MPC BERT characterization)](https://www.semanticscholar.org/paper/6cfd71d6f3cbe63a0af95b0622a6dd7387ab6acf) | ISPASS 2022 | Systems | Meta + academic, on CrypTen | Characterization on CrypTen | n/a | 43 | 5 | 10 | 7/10/10/8 | 2025 (10) |
| [LLMs Can Understand Encrypted Prompt](https://www.semanticscholar.org/paper/f8fd2b44f4597848a6ffadefd7116e62924fd12f) | arXiv 2023 | preprint | Industry (ByteDance) | Method | n/a | 43 | 1 | 12 | 7/11/15/10 | 2025 (15) |
| [MPCViT](https://www.semanticscholar.org/paper/e4add4391dfa2a806a50cc1fbe9a9696dac9501f) | ICCV 2023 | ML | Academic (PKU) | Method | n/a | 42 | 5 | 11 | 3/7/22/9 | 2025 (22) |
| [Zimerman et al. (polynomial transformers)](https://www.semanticscholar.org/paper/3b83f37ed8d53599864ce2f4160773d74e62a0c0) | ICML 2024 (arXiv 2023) | ML | Industry+academic (IBM) | Method (HE) | n/a | 41 | 1 | 14 | 1/8/14/16 | 2025 (14) |
| [BLB](https://www.semanticscholar.org/paper/b0f3f2b1a59c9f78d2150ad2ea81ab32838a38e1) | USENIX Security 2025 | Sec | Academic+industry | Protocol (CKKS+MPC) | n/a | 40 | 7 | 32 | 1/1/3/35 | 2025 (3) |
| [Nimbus](https://www.semanticscholar.org/paper/79ff1a65fb9276617eca6ad442b6e83a5d5fbacf) | NeurIPS 2024 | ML | Academic+Ant Group, on SPU | Protocol on SPU | n/a | 37 | 3 | 19 | 0/2/15/20 | 2025 (15) |
| [Rhombus](https://www.semanticscholar.org/paper/a2e8ee3d4ebff6f6e28fabaeab0101411d9e4a44) | ACM CCS 2024 | Sec | Academic+industry (China) | Protocol (HE matmul) | n/a | 34 | 6 | 18 | 0/0/12/22 | 2025 (12) |
| [Encryption-Friendly LLM Architecture](https://www.semanticscholar.org/paper/49b24b9e6ac6b05b0c6df204e584c14ea834ba6a) | ICLR 2025 | ML | Academic+industry (SNU/CryptoLab) | Method (HE) | n/a | 34 | 3 | 16 | 0/0/15/17 | 2025 (15) |
| [CipherGPT](https://www.semanticscholar.org/paper/26588ee8bd446bebc2038df9ce133ce6705320d5) | ePrint 2023 | Crypto preprint | Academic+industry (China) | Protocol | no code found | 29 | 1 | 9 | 1/1/4/23 | 2025 (4) |
| [CipherPrune](https://www.semanticscholar.org/paper/0fbe70eafa252178bef9d4ee7ac747972c3a044b) | ICLR 2025 | ML | Academic | Method/protocol | n/a | 27 | 5 | 15 | 0/0/12/15 | 2025 (12) |
| [East](https://www.semanticscholar.org/paper/e63542dc8d83ded6444357e543852eeee7b9dd5d) | arXiv 2023 | preprint | Academic (China) | Protocol | n/a | 25 | 3 | 8 | 3/9/11/2 | 2025 (11) |
| [Ditto](https://www.semanticscholar.org/paper/f0598a5bfcc4290ea4de49dde6272e298901b703) | ICML 2024 | ML | Industry (Ant Group), on SPU | Method on SPU | n/a | 25 | 0 | 10 | 0/1/10/13 | 2025 (10) |
| [Marill (MPC-Minimized Secure LLM Inference)](https://www.semanticscholar.org/paper/5288c000c51cd091d0e23353c7d3f9139b5cea0d) | arXiv 2024 | preprint | Academic (Berkeley) | Method | n/a | 17 | 2 | 8 | 0/1/7/9 | 2025 (7) |
| [Curl](https://www.semanticscholar.org/paper/3e173e954f3249fd4c0be1d154900415b390de5e) | CAMLIS 2024 / ePrint 2024/1127 | Applied-ML-security workshop conf + crypto preprint | Startup (Nillion) + academic, on CrypTen | Framework fork of CrypTen (LUT protocols) | jimouris/curl 16 stars, 4 forks, last push 2025-04; not on PyPI | 13 | 0 | 5 | 0/2/5/6 | 2025 (5) |
| [PriViT](https://www.semanticscholar.org/paper/4c3723eb9eb824bebb9b507b95bc059c3eaeedb8) | arXiv 2023 / TMLR | ML | Academic (NYU) | Method | n/a | 10 | 1 | 3 | 0/3/5/2 | 2025 (5) |
| [Fission](https://www.semanticscholar.org/paper/eefa9d8a35f079acdca5313852e8d8c0b6b5fcd3) | IEEE CNS 2025 (per S2) | Networking/security | Startup (Nillion) | System | n/a | 6 | 0 | 5 | 0/0/2/4 | 2025 (2) |
| [Spin](https://www.semanticscholar.org/paper/67e0c1c0d17e6890d2147348849dd7874beea452) | arXiv 2024 | preprint | Industry (ByteDance) | Framework (GPU) | n/a | 3 | 0 | 1 | 0/1/2/0 | 2025 (2) |

Adoption signals (all retrieved 2026-11-14):
- CrypTen repo: 1,648 stars, 303 forks, last push 2024-11-23, archived (read-only) — [GitHub](https://github.com/facebookresearch/CrypTen); a search result reports the archive date as May 13, 2025 — [GitHub repo page](https://github.com/facebookresearch/crypten). Latest PyPI release `crypten` 0.4.1, uploaded 2022-12-08 — [PyPI](https://pypi.org/project/crypten/).
- MP-SPDZ repo: 1,199 stars, 373 forks, last push 2026-11-13, not archived; not on PyPI — [GitHub](https://github.com/data61/MP-SPDZ).
- PySyft repo: 10,056 stars, 2,013 forks, active; PyPI `syft` 0.10.1 uploaded 2026-11-10, described as "privacy-preserving data science over file-based transports" — [GitHub](https://github.com/OpenMined/PySyft), [PyPI](https://pypi.org/project/syft/).
- TF Encrypted repo: 1,241 stars, 211 forks, last push 2024-09-25; PyPI `tf-encrypted` 0.9.1 uploaded 2023-02-08 — [GitHub](https://github.com/tf-encrypted/tf-encrypted), [PyPI](https://pypi.org/project/tf-encrypted/).
- SPU repo: 330 stars, 146 forks, last push 2026-11-13; PyPI `spu` 0.9.5 uploaded 2025-11-26; parent SecretFlow repo 2,719 stars. README: "SPU could be treated as a programmable device, it's not designed to be used directly. Normally we use SecretFlow framework" — [GitHub SPU](https://github.com/secretflow/spu), [PyPI](https://pypi.org/project/spu/), [GitHub SecretFlow](https://github.com/secretflow/secretflow).
- EzPC monorepo (hosts CrypTFlow, CrypTFlow2/SCI, SiRnn, LLAMA, Orca, SIGMA "GPU-MPC"): 451 stars, 137 forks, last push 2026-04-28 — [GitHub](https://github.com/mpc-msri/EzPC).
- Point-protocol repos are an order of magnitude smaller: ABY 499, ABY3 215, OpenCheetah 215 (archived), NEXUS 144, Delphi 131, SecureNN 130, Piranha 108 (last push 2023-04), MPCFormer 101, Falcon 95, CryptGPU 94, MOTION 94, OpenBumbleBee 62, BOLT 38, SHAFT 30, Curl 16 (4 forks, last push 2025-04) — [ABY](https://github.com/encryptogroup/ABY), [aby3](https://github.com/ladnir/aby3), [OpenCheetah](https://github.com/Alibaba-Gemini-Lab/OpenCheetah), [NEXUS](https://github.com/zju-abclab/NEXUS), [Delphi](https://github.com/mc2-project/delphi), [SecureNN](https://github.com/snwagh/securenn-public), [Piranha](https://github.com/ucbrise/piranha), [MPCFormer](https://github.com/DachengLi1/MPCFormer), [Falcon](https://github.com/snwagh/falcon-public), [CryptGPU](https://github.com/jeffreysijuntan/CryptGPU), [MOTION](https://github.com/encryptogroup/MOTION), [OpenBumbleBee](https://github.com/AntCPLab/OpenBumbleBee), [BOLT](https://github.com/Clive2312/BOLT), [SHAFT](https://github.com/andeskyl/SHAFT), [Curl](https://github.com/jimouris/curl).
- Of the systems checked, only CrypTen, TF Encrypted, PySyft and SPU/SecretFlow have PyPI packages; `mp-spdz` and `curl-mpc` do not exist on PyPI; SHAFT installs with `pip install .` from a source checkout — [PyPI JSON API](https://pypi.org/pypi/crypten/json), [SHAFT README](https://github.com/andeskyl/SHAFT).
- Who builds on what: the Curl README says it "builds on top of CrypTen and PyTorch"; the SHAFT README says it is "based on CrypTen"; OpenBumbleBee says "Our implementations are built on top of the SPU library" — [Curl](https://github.com/jimouris/curl), [SHAFT](https://github.com/andeskyl/SHAFT), [OpenBumbleBee](https://github.com/AntCPLab/OpenBumbleBee).
- The private-Transformer-inference survey's backbone table (Table 4) lists CrypTen as the library for MPCFormer, Wang et al. 2022, SecFormer, SAL-ViT and RNA-ViT; SecretFlow-SPU for PUMA and MPCViT; EzPC/SCI (+SEAL) for Iron, East, BOLT and SecureTLM; Orca for SIGMA; Falcon for PrivFormer; MP-SPDZ for PPTIF. Its Table 5 "Links to available backbones" lists exactly five: EzPC, MP-SPDZ, Falcon, CrypTen, SecretFlow-SPU — [A Survey on Private Transformer Inference, arXiv 2412.08145](https://arxiv.org/html/2412.08145v1).

### Inferences
- GitHub stars and paper citations are only loosely coupled. PySyft has 6x CrypTen's stars but fewer citations (514 vs 592) and only 27 influential ones; TF Encrypted has 1,241 stars and 87 citations; SPU has 330 stars / 75 citations yet is the backbone of PUMA, BumbleBee, MPCViT (and, per researcher background knowledge, Ditto and Nimbus), which together have several times its citations.
- CrypTen is the only framework in the list that combines an ML main-conference paper (NeurIPS), a big-company brand, a pip package and a PyTorch-native API; it is also now archived, which leaves the "maintained PyTorch/JAX-style MPC framework that Transformer papers build on" slot contested between SPU (C++/Bazel, "not designed to be used directly") and CrypTen forks (Curl, SHAFT, CrypTorch's "crypten-plus-plus").

### Gaps
- No Google Scholar numbers (blocked) and no OpenAlex cross-check (keyless budget exhausted until midnight UTC). S2 counts are lower bounds; ratios between papers are more reliable than absolute values.
- GitHub "Used by"/dependents counts were not retrieved (not exposed by the REST API used).
- No official code repository was verified for Iron (a 30-star `xingpz2008/Iron` repo exists; officialness unverified), Nimbus, Ditto, SecFormer, CipherGPT, Privformer.
- Venue/origin labels are from background knowledge; a writer quoting a specific venue should double-check it (in particular PUMA, which S2 lists under "Security and Safety", and Curl, which appeared at CAMLIS 2024 and as ePrint 2024/1127).

## Which factors correlate with high citations

### Takeaway
The strongest correlates are (1) being the first paper that defines a problem setting, and (2) being something later papers must either run or put in their comparison table (backbone library or standard baseline). An ML venue and a company brand help, but neither is sufficient: several NeurIPS/ICML/ICLR/ACL MPC-Transformer papers sit at 25-50 citations.

### Cited Findings
- First-to-framing papers dominate and do not decay: SecureML (2017) still receives 287 citations in 2025 vs a 2020 peak of 303; CryptoNets (2016) 240 in 2025 vs peak 254; Gazelle (2018) 167 in 2025 vs peak 174 (2023) — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- In the Transformer era, the earliest entries lead on totals despite being slower than successors: THE-X (first HE Transformer inference, ACL Findings 2022) 191; Iron (NeurIPS 2022) 231; MPCFormer (ICLR 2023) 159; later, faster systems published in ML venues are far lower: Nimbus (NeurIPS 2024) 37, Ditto (ICML 2024) 25, SecFormer (ACL 2024) 51, CipherPrune (ICLR 2025) 27 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Security-venue Transformer papers that became the standard 2PC baselines are cited as fast as any ML-venue one: BOLT (S&P 2024) 209 total, 81 in 2025, 93 in 2026 YTD; BumbleBee (NDSS 2025) 166 total, 86 in 2026 YTD; NEXUS (NDSS 2025) 145 total, 78 in 2026 YTD; SIGMA (PoPETs 2024) 158 total, 57 in 2026 YTD — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- "Highly influential" share (S2's signal that the citing paper builds on or compares against the work in depth) separates baselines/backbones from name-check citations: Cheetah 101/349 (29%), CrypTFlow2 131/501 (26%), MPCFormer 42/159 (26%), NEXUS 37/145 (26%), BOLT 50/209 (24%), BumbleBee 39/166 (23%), SiRnn 42/180 (23%), Falcon 85/421 (20%), MP-SPDZ 132/733 (18%), CrypTen 91/592 (15%), SIGMA 24/158 (15%), SecureML 333/2258 (15%), THE-X 15/191 (8%), Chameleon 46/567 (8%), PySyft 27/514 (5%), Curl 0/13, Ditto 0/25 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Surveys reinforce a small canonical set. The PTI survey singles out THE-X and MPCFormer as the early examples of replacing non-linear layers with cheaper approximations and uses Iron, BOLT and NEXUS as recurring reference points in its cost tables (Tables 8-10); it tabulates reported BERT numbers (e.g. Iron about 281 GB / 475 s and BOLT about 25.7 GB / 185 s for BERT-base) even though network settings differ per row — [arXiv 2412.08145](https://arxiv.org/html/2412.08145v1) (figures as extracted by a search summary of the same survey; the extraction was described as garbled, verify before quoting).
- New 2025-2026 papers state their headline result relative to those same baselines: CRAfT (ePrint 2026/1292) reports "up to 8.5x" throughput and 38.4% less WAN communication "compared to the highly optimized baseline (BumbleBee)" on BERT-base — [ePrint 2026/1292](https://eprint.iacr.org/2026/1292); Tricycle reports 100.5 s for BERT-base at 128 tokens, 6x and 3.4x over THOR and Powerformer — [ePrint 2025/1200](https://eprint.iacr.org/2025/1200). A search-result snippet for BLB (USENIX Security 2025) likewise reports "21x" less communication than BOLT (S&P'24) and "2x" less than BumbleBee (NDSS'25); the primary URL was not opened.
- Same group, same year, same repo, different framing: SIGMA ("Secure GPT Inference", PoPETs 2024) has 158 citations vs 69 for Orca (FSS training/inference with GPUs, S&P 2024), although Orca is at the higher-prestige venue and SIGMA is built on it — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [EzPC README](https://github.com/mpc-msri/EzPC), [arXiv 2412.08145 Table 4](https://arxiv.org/html/2412.08145v1).
- PUMA ("Secure Inference of LLaMA-7B in Five Minutes"), which S2 lists without a top-tier venue, has 135 citations (50 in 2025) — more than its own backbone SPU (USENIX ATC 2023; 75 total, 29 in 2025) — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).

### Inferences
- Ranking of factors by observed effect: first-to-framing > standard baseline / backbone that others must run > LLM-era headline framing in the title (GPT, LLaMA-7B, "Transformers") > big-lab brand and usable code > venue type. Venue type alone (ML vs security) does not predict citations inside the Transformer cohort.
- A concrete, copyable headline number on a standard model appears to matter: Iron, BOLT, BumbleBee, NEXUS and SIGMA are the rows successors copy into BERT-base/GPT-2 tables, and they are the Transformer papers with both the highest totals and the highest influential shares. This is an inference from who is used as baseline, not a measured causal effect.
- Memorable one-word names are universal in this field (every paper in the table has one), so a name is a hygiene factor rather than a differentiator; titles that state the LLM-scale claim (PUMA, SIGMA) outperform titles that state the mechanism (Orca, Curl's "Wavelet-Encoded Look-Up Tables").
- A paper cited mainly as "a framework exists" (PySyft 5% influential) is more exposed to decay than one that others run or benchmark against (20-29% influential).

### Gaps
- No controlled analysis (regression across factors) was run; the cohort is about 60 papers and factors are confounded (big labs also publish first, release code and choose catchy framings).
- Tutorial/survey effects could not be quantified: no data on which surveys drive citations to which systems beyond the one survey read.
- The exact BERT-base latency figures that propagate through comparison tables were not traced paper by paper.

## Framework papers vs protocol papers: longevity and citation half-life

### Takeaway
Maintained general frameworks keep growing for at least 5-8 years (MP-SPDZ and CrypTen both hit their highest full-year count in 2025; ABY peaked 8 years after publication), whereas typical point protocols peak 2-4 years after publication and then decline; but frameworks that stop being maintained or pivot (PySyft's MPC paper, TF Encrypted) decay as fast as protocols, and a handful of founding protocol papers behave like perennials.

### Cited Findings
Per-year citing-paper counts (S2 Graph API, retrieved 2026-11-14; 2026 is year-to-date) — [S2 Graph API](https://api.semanticscholar.org/api-docs/graph):

| Paper (S2 pub. year) | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (YTD) | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SecureML (2017) | 0 | 19 | 120 | 182 | 303 | 228 | 268 | 294 | 295 | 287 | 201 | 2258 |
| CryptoNets (2016) | 15 | 52 | 147 | 202 | 254 | 229 | 185 | 249 | 234 | 240 | 214 | 2066 |
| Gazelle (2018) |  | 1 | 40 | 84 | 133 | 131 | 130 | 174 | 151 | 167 | 139 | 1193 |
| ABY3 (2018) |  | 0 | 7 | 54 | 112 | 89 | 129 | 132 | 154 | 153 | 110 | 967 |
| ABY (2015) | 30 | 46 | 49 | 85 | 101 | 86 | 113 | 131 | 125 | 98 | 66 | 966 |
| MiniONN (2017) | 0 | 4 | 65 | 80 | 102 | 106 | 95 | 112 | 106 | 84 | 54 | 845 |
| MP-SPDZ (2020) |  |  |  | 6 | 20 | 48 | 91 | 113 | 120 | 157 | 131 | 733 |
| Delphi (2020) |  |  |  | 2 | 36 | 58 | 78 | 128 | 112 | 110 | 71 | 620 |
| CrypTen (2021) |  |  |  |  | 3 | 30 | 54 | 102 | 123 | 157 | 105 | 592 |
| Chameleon (2018) |  | 0 | 30 | 68 | 80 | 72 | 62 | 79 | 70 | 60 | 31 | 567 |
| PySyft paper (2018) |  | 0 | 4 | 19 | 97 | 101 | 71 | 69 | 37 | 44 | 22 | 514 |
| SecureNN (2019) |  |  | 1 | 15 | 55 | 61 | 73 | 77 | 84 | 77 | 48 | 508 |
| CrypTFlow2 (2020) |  |  |  | 0 | 4 | 31 | 49 | 88 | 100 | 110 | 95 | 501 |
| Falcon (2020) |  |  |  | 0 | 16 | 32 | 54 | 76 | 85 | 81 | 44 | 421 |
| Cheetah (2022) |  |  |  |  |  | 1 | 23 | 73 | 65 | 94 | 69 | 349 |
| CrypTFlow (2019) |  |  | 0 | 1 | 29 | 48 | 45 | 49 | 52 | 41 | 22 | 307 |
| CryptGPU (2021) |  |  |  |  | 1 | 8 | 36 | 58 | 56 | 62 | 32 | 264 |
| TF Encrypted (2018) |  | 0 | 1 | 5 | 24 | 18 | 12 | 6 | 8 | 8 | 4 | 87 |
| Piranha (2022) |  |  |  |  |  | 0 | 5 | 26 | 32 | 45 | 22 | 139 |
| SecretFlow-SPU (2023) |  |  |  |  |  |  | 1 | 5 | 18 | 29 | 21 | 75 |
| THE-X (2022) |  |  |  |  |  | 0 | 4 | 30 | 45 | 53 | 52 | 191 |
| Iron (2022) |  |  |  |  |  | 0 | 2 | 22 | 45 | 76 | 82 | 231 |
| MPCFormer (2022) |  |  |  |  |  | 1 | 3 | 26 | 41 | 41 | 43 | 159 |
| PUMA (2023) |  |  |  |  |  |  | 0 | 9 | 32 | 50 | 41 | 135 |
| BumbleBee (2023) |  |  |  |  |  |  | 0 | 1 | 19 | 58 | 86 | 166 |
| BOLT (2024) |  |  |  |  |  |  |  | 5 | 27 | 81 | 93 | 209 |
| SIGMA (2024) |  |  |  |  |  |  |  | 5 | 37 | 49 | 57 | 158 |
| Orca (2024) |  |  |  |  |  |  |  | 3 | 10 | 34 | 21 | 69 |
| NEXUS (2024) |  |  |  |  |  |  |  | 2 | 12 | 48 | 78 | 145 |
| Nimbus (2024) |  |  |  |  |  |  |  | 0 | 2 | 15 | 20 | 37 |
| Curl (2024) |  |  |  |  |  |  |  | 0 | 2 | 5 | 6 | 13 |
| SHAFT (2025) |  |  |  |  |  |  |  |  | 2 | 7 | 42 | 53 |
| BLB (2025) |  |  |  |  |  |  |  |  | 1 | 3 | 35 | 40 |

- Frameworks still rising: MP-SPDZ 91 / 113 / 120 / 157 for 2022-2025 and 131 in 2026 YTD (on pace to roughly match 2025); CrypTen 54 / 102 / 123 / 157 for 2022-2025 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- CrypTen's 2026 YTD count is 105, i.e. 67% of its 2025 count with about 87% of the year elapsed; MP-SPDZ's is 83%, CrypTFlow2's 86%, Gazelle's 83%. CrypTen's repository was archived in 2025 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [GitHub](https://github.com/facebookresearch/CrypTen).
- Frameworks that decayed: the PySyft paper peaked in 2021 (101) and fell to 37 in 2024 and 44 in 2025; TF Encrypted peaked in 2020 (24) and has been at 4-8 per year since 2023. TF Encrypted's last PyPI release is 2023-02; PySyft's current package describes itself as "privacy-preserving data science over file-based transports" rather than MPC deep learning — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [PyPI tf-encrypted](https://pypi.org/project/tf-encrypted/), [PyPI syft](https://pypi.org/project/syft/).
- ABY (NDSS 2015, C++ framework) rose for eight years: 18 (2015) to a peak of 131 in 2023, 98 in 2025 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Point protocols that peaked early and decayed: XONN peak 2021 (59), 36 in 2025; DeepSecure peak 2020 (81), 33 in 2025; Chameleon peak 2020 (80), 60 in 2025; MiniONN peak 2023 (112), 84 in 2025; Delphi peak 2023 (128), 110 in 2025; Trident peak 2024 (47), 37 in 2025 and 11 in 2026 YTD; BLAZE peak 2023 (45), 38 in 2025 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Protocols that became libraries others link against behave like frameworks: CrypTFlow2 (SCI library in EzPC) 49 / 88 / 100 / 110 for 2022-2025 and 95 in 2026 YTD; Cheetah 73 / 65 / 94 for 2023-2025; SiRnn 40 / 33 / 40 and 47 in 2026 YTD — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Share of all citations received in 2025 + 2026 YTD (a recency measure): CrypTen 44%, CrypTFlow2 41%, MP-SPDZ 39%, CryptGPU 36%, Falcon 30%, Delphi 29%, ABY3 27%, Gazelle 26%, SecureNN 25%, SecureML 22%, ABY 17%, XONN 17%, MiniONN 16%, Chameleon 16%, TF Encrypted 14%, PySyft 13%, DeepSecure 12% — computed from [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- General bibliometric background: a software-engineering citation study reports that low-cited papers (25th percentile) get most of their citations in their first 7 years while more-cited papers keep accumulating for roughly 15 years — [arXiv 1908.04122](https://arxiv.org/pdf/1908.04122).

### Inferences
- "Framework" is not what confers longevity; being a live dependency is. MP-SPDZ (pushed the day before retrieval) is flat-to-rising in 2026, while CrypTen (archived) shows the first sub-pace year in its history. The 2026 CrypTen dip is partial-year data with indexing lag and should be re-checked in early 2027 before being stated as a decline.
- Rough cited half-life pattern: mid-tier point protocols lose 30-60% of their peak annual rate within 3-5 years of the peak (XONN, DeepSecure, Trident); maintained frameworks and protocol-libraries have not yet peaked 5-6 years out; founding papers plateau near their peak for 5+ years.
- The decay of PySyft's and TF Encrypted's papers after their projects pivoted or went quiet suggests the opening for a successor framework is real: citations for "the PyTorch/TensorFlow MPC framework" moved to CrypTen after 2021, and CrypTen is now itself frozen.

### Gaps
- No formal cited-half-life statistic (as in Journal Citation Reports) was computed; the evidence is per-year curves for about 60 papers.
- No direct study comparing tool-paper vs method-paper citation half-life in security/crypto was found.
- Why PySyft's paper declined (pivot away from MPC vs citation shifting to later OpenMined papers) is inferred, not sourced.

## Strong systems with low citations: what went wrong

### Takeaway
The under-cited systems share a small set of traits: no top-tier archival venue (arXiv/ePrint/workshop only), being infrastructure whose users cite the protocol built on top instead, a title that names a mechanism rather than an LLM-scale result, arriving after the baseline slot was taken, and code that is absent, unmaintained or not packaged.

### Cited Findings
- Curl (LUT/wavelet protocols, CrypTen-based framework, 2024): 13 citations, 0 influential, 2 / 5 / 6 per year for 2024 / 2025 / 2026 YTD; repo 16 stars, 4 forks, last push 2025-04, not on PyPI. SHAFT, also CrypTen-based and one year younger, has 53 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [GitHub](https://github.com/jimouris/curl).
- Spin (GPU MPC framework, arXiv 2024): 3 citations — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- SecretFlow-SPU (USENIX ATC 2023): 75 citations and 11 influential, vs 135 for PUMA and 166 for BumbleBee, which run on it — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [OpenBumbleBee README](https://github.com/AntCPLab/OpenBumbleBee), [arXiv 2412.08145 Table 4](https://arxiv.org/html/2412.08145v1).
- EzPC (EuroS&P 2019): 139 citations (26 in 2025) although its repo hosts CrypTFlow2 (501), SiRnn (180), SIGMA (158), LLAMA (81) and Orca (69) — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [GitHub](https://github.com/mpc-msri/EzPC).
- TF Encrypted: 87 citations for a 1,241-star, pip-installable framework whose only paper is a 2018 arXiv/workshop paper — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [GitHub](https://github.com/tf-encrypted/tf-encrypted).
- Piranha (USENIX Security 2022, GPU platform): 139 citations, 45 in 2025 but only 22 in 2026 YTD; repo's last push was 2023-04 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [GitHub](https://github.com/ucbrise/piranha).
- Orca (S&P 2024): 69 citations vs 158 for its sibling SIGMA — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- CipherGPT (ePrint 2023, first 2PC GPT inference claim): 29 citations, 1 influential, 23 of them in 2026 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- ML-venue latecomers: Ditto (ICML 2024) 25 with 0 influential; Nimbus (NeurIPS 2024) 37 with 3 influential; CipherPrune (ICLR 2025) 27; East (arXiv 2023) 25, with 2 in 2026 YTD; PriViT 10; Marill 17 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Other general C++ frameworks: MOTION (ACM TOPS 2022) 95 citations, 94 stars; GForce (USENIX Security 2021) 70 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph), [GitHub](https://github.com/encryptogroup/MOTION).
- Niche threat models: malicious-security and 4PC lines plateau low relative to semi-honest 2PC/3PC inference: MUSE (malicious client) 126; Trident (4PC) 245 and falling to 11 in 2026 YTD; BLAZE 243 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).

### Inferences
- Curl's case (the closest comparable to a CrypTen-derived framework with new non-linear protocols): workshop-level/ePrint publication, a startup rather than big-lab brand, a mechanism-first title, a small repo that stopped moving in 2025, no PyPI package, and a trusted-dealer LUT setting that later papers can skip in tables. SHAFT, with an NDSS paper and "Transformer Inference" in its title, got about 4x the citations in less time on the same CrypTen base. Venue + framing + being an easy baseline to run look more decisive than the underlying engineering.
- Infrastructure papers get "citation leakage": users cite the headline protocol paper (PUMA, BumbleBee, SIGMA, CrypTFlow2) and not the substrate (SPU, EzPC). A framework that wants citations needs the framework paper itself to carry the headline numbers people copy, or needs to be the thing one must cite to describe the experimental setup (as CrypTen and MP-SPDZ are).
- Late arrival is costly: once Iron/BOLT/BumbleBee/NEXUS became the comparison set, newer and faster ML-venue systems (Nimbus, Ditto, CipherPrune) collect 15-20 citations a year.

### Gaps
- "Technically strong" was not independently assessed; it is taken from venue and claimed speedups. The causes listed are consistent with the data but not proven.
- Installation difficulty (build systems, Docker requirements) was only checked via README lines for SPU/OpenBumbleBee (Bazel) and SHAFT (pip from source), not systematically.

## How quickly newer frameworks picked up citations relative to CrypTen at the same age

### Takeaway
None of the newer frameworks matches CrypTen's early trajectory: by the end of the second calendar year after publication CrypTen had 189 S2 citations, SPU had 53 (28%); Curl has 13 with six weeks left in its year +2 (7%); SHAFT has 52 with six weeks left in its year +1 against CrypTen's 87 (60%). Point protocols that became the standard baselines (BOLT, SIGMA, NEXUS) out-paced CrypTen at the same age.

### Cited Findings
Cumulative S2 citations through the end of calendar year y+k, where y is the S2 publication year (values in brackets include the incomplete year 2026) — computed from [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph):

| Paper (y) | y | y+1 | y+2 | y+3 | y+4 |
|---|---|---|---|---|---|
| CrypTen (2021) | 33 | 87 | 189 | 312 | 469 |
| MP-SPDZ (2020) | 26 | 74 | 165 | 278 | 398 |
| Delphi (2020) | 38 | 96 | 174 | 302 | 414 |
| CrypTFlow2 (2020) | 4 | 35 | 84 | 172 | 272 |
| Cheetah (2022) | 25 | 98 | 163 | 257 | [326] |
| PySyft paper (2018) | 4 | 23 | 120 | 221 | 292 |
| TF Encrypted (2018) | 1 | 6 | 30 | 48 | 60 |
| Piranha (2022) | 5 | 31 | 63 | 108 | [130] |
| SecretFlow-SPU (2023) | 6 | 24 | 53 | [74] | |
| Iron (2022) | 2 | 24 | 69 | 145 | [227] |
| MPCFormer (2022) | 4 | 30 | 71 | 112 | [155] |
| PUMA (2023) | 9 | 41 | 91 | [132] | |
| BumbleBee (2023) | 1 | 20 | 78 | [164] | |
| BOLT (2024) | 32 | 113 | [206] | | |
| SIGMA (2024) | 42 | 91 | [148] | | |
| NEXUS (2024) | 14 | 62 | [140] | | |
| Orca (2024) | 13 | 47 | [68] | | |
| Nimbus (2024) | 2 | 17 | [37] | | |
| Curl (2024) | 2 | 7 | [13] | | |
| SHAFT (2025) | 10 | [52] | | | |
| BLB (2025) | 5 | [40] | | | |

- CrypTen was publicly announced as a research tool on October 10, 2019, two years before the NeurIPS 2021 paper that S2 dates 2021-09-02; S2 records only 3 citing papers dated 2020 or earlier under this paper ID — [Meta AI blog](https://ai.meta.com/blog/crypten-a-new-research-tool-for-secure-machine-learning-with-pytorch), [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Annual rates at the same age: CrypTen's first three full years after publication (2022-2024) brought 54, 102, 123 citing papers; SPU's (2024, 2025, 2026 YTD) 18, 29, 21; Curl's first two (2025, 2026 YTD) 5, 6; SHAFT's first (2026 YTD) 42 — [S2 Graph API, 2026-11-14](https://api.semanticscholar.org/api-docs/graph).
- Successor forks of CrypTen exist: CrypTorch (Penn State PAWS lab) is an MPC ML framework on PyTorch whose setup installs a modified CrypTen fork labelled "crypten-plus-plus" — [GitHub](https://github.com/psu-paws/cryptorch).

### Inferences
- CrypTen's fast start is partly a head start: the code and brand were public for two years before the archival paper, so the "year 0" paper landed on an existing user base. A new framework without that runway should expect an SPU-like curve (tens per year) unless its paper also serves as a headline-result baseline (BOLT/SIGMA-like curve, 80-110 by y+1).
- SHAFT is the best-performing recent CrypTen derivative (42 citing papers in 2026 YTD, equal to MPCFormer's annual rate), suggesting demand for a maintained, accurate CrypTen-style Transformer stack exists now that upstream is archived.
- With CrypTen's annual citations (about 105-157/yr) currently flowing to a frozen codebase, a maintained framework that later Transformer papers can run as their substrate or baseline is competing for a pool roughly that size, plus SPU's (about 30/yr).

### Gaps
- Year alignment uses S2's publication year, which for several papers is the ePrint year rather than the conference year (BumbleBee: 2023 vs NDSS 2025; SIGMA: S2 says 2024, ePrint is 2023/1269), so "same age" comparisons can be off by a year.
- 2026 values are incomplete; SHAFT's y+1 and Curl's y+2 will rise slightly by year end.
- No data on CrypTorch's or other 2026 frameworks' citations was collected.
