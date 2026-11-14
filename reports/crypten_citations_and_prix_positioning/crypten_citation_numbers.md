# CrypTen citation profile: the numbers (retrieved 2026-11-14)

Paper: Knott, Venkataraman, Hannun, Sengupta, Ibrahim, van der Maaten, "CrypTen: Secure Multi-Party Computation Meets Machine Learning", NeurIPS 2021, arXiv 2109.00984.

Method note. All numbers were pulled on 2026-11-14 from unauthenticated public APIs and aggregated with local scripts:
- Semantic Scholar (S2) Graph API: paper record plus the full `/citations` list (592 edges, with `intents`, `isInfluential`, `contexts`, venue, year, citationCount of each citing paper).
- OpenAlex: work `W3197217216`, `filter=cites:W3197217216` with `group_by`, plus a dump of the 278 citing works.
- GitHub REST API, GitHub repo page, PyPI JSON, pypistats.

Source URLs used throughout:
- S2 paper: https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984?fields=citationCount,influentialCitationCount,referenceCount,venue,year
- S2 citations: https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=intents,isInfluential,contexts,title,year,venue,publicationVenue,citationCount,publicationTypes&limit=500
- OpenAlex work: https://api.openalex.org/works/W3197217216
- OpenAlex citing works: https://api.openalex.org/works?filter=cites:W3197217216 (append `&group_by=...`)
- GitHub: https://api.github.com/repos/facebookresearch/CrypTen and https://github.com/facebookresearch/CrypTen

Classifications by title keyword, venue regex and context regex are my own heuristics over the S2 data; they are marked "(heuristic)" and belong to Inferences-grade evidence even where listed with a source.

## 1. Total citation counts (Google Scholar, Semantic Scholar, OpenAlex) and "highly influential" count

### Takeaway
Semantic Scholar shows 592 citations (91 highly influential, about 15%); OpenAlex shows 284 (278 retrievable citing works), under half of S2. Google Scholar could not be read (bot wall), so its count is a gap; it is normally the largest of the three.

### Cited Findings
- Semantic Scholar: `citationCount` = 592, `influentialCitationCount` = 91, `referenceCount` = 83, venue "Neural Information Processing Systems", year 2021, publicationDate 2021-09-02, paperId `7eb733c8ac1b3d1dd8b50e066ddae10769e3b46e` — [S2 Graph API](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984?fields=citationCount,influentialCitationCount,referenceCount,venue,year), retrieved 2026-11-14.
- The S2 `/citations` endpoint returned exactly 592 edges, of which 95 carry `isInfluential=true` (vs 91 in the paper-level field; a 4-edge internal S2 discrepancy) — [S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=intents,isInfluential&limit=500), retrieved 2026-11-14.
- Influential share: 91/592 = 15.4% (paper-level) or 95/592 = 16.0% (edge-level) — computed from the two S2 endpoints above.
- OpenAlex: work `W3197217216`, `cited_by_count` = 284, typed as "preprint" with primary location arXiv (no separate NeurIPS-proceedings record surfaced in a `search=CrypTen` query) — [OpenAlex work](https://api.openalex.org/works/W3197217216), retrieved 2026-11-14.
- OpenAlex `filter=cites:W3197217216` returns 278 works (6 fewer than `cited_by_count` = 284) — [OpenAlex citing works](https://api.openalex.org/works?filter=cites:W3197217216), retrieved 2026-11-14.
- A third-party aggregator (Liner) lists 390 citations for the paper, undated; not a primary source and not Google Scholar — [Liner](https://liner.com/review/crypten-secure-multiparty-computation-meets-machine-learning).

### Inferences
- S2 (592) is 2.1x OpenAlex (284). The gap is mostly coverage: S2 indexes arXiv-only (93) and IACR ePrint (43) citing papers that OpenAlex largely lacks (OpenAlex shows only 14 arXiv and 17 repository-hosted citing works), and OpenAlex's 2025-2026 indexing is visibly thin (see section 2).
- Google Scholar typically exceeds S2 for ML/security papers (it also counts theses, workshop PDFs, non-English work), so a Scholar count above 592 is likely, but I have no number.
- The Liner "390" is probably a stale snapshot of some index; do not cite it as current.

### Gaps
- Google Scholar count: not obtained. `scholar.google.com` redirected to a session-verification page ("Please wait while we verify your session") and web search returned no snippet with a "Cited by" figure. Needs a manual browser check.
- No Crossref/OpenCitations count: the paper has no publisher DOI (NeurIPS proceedings), only the arXiv DataCite DOI 10.48550/arXiv.2109.00984, and the lookups I tried returned nothing usable.

## 2. Citations per year 2020-2026 and the effect of private Transformer/LLM inference

### Takeaway
On S2 the curve grew every full year through 2025 (30, 54, 102, 123, 157) and 2026 stands at 105 by mid-November, i.e. likely flat-to-slightly-down once the year closes and indexing lag clears. OpenAlex instead peaks in 2024 (93) and falls, but that is largely an indexing artefact. Transformer/LLM-titled citing papers went from 1 (2021) to 25 (2026 YTD), and are now about 24% of the 2026 inflow.

### Cited Findings
- S2 citing papers by publication year: 2020: 3; 2021: 30; 2022: 54; 2023: 102; 2024: 123; 2025: 157; 2026 (to 14 Nov): 105; year missing: 18 (total 592) — [S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=year&limit=500), retrieved 2026-11-14.
- Year-on-year growth on S2: 2021->2022 +80%, 2022->2023 +89%, 2023->2024 +21%, 2024->2025 +28% — computed from the row above.
- OpenAlex `counts_by_year` on the work: 2020: 1; 2021: 14; 2022: 31; 2023: 64; 2024: 93; 2025: 61; 2026: 20 (sum 284) — [OpenAlex work](https://api.openalex.org/works/W3197217216), retrieved 2026-11-14.
- OpenAlex `group_by=publication_year` over citing works: 2020: 1; 2021: 14; 2022: 31; 2023: 63; 2024: 93; 2025: 59; 2026: 17 (sum 278) — [OpenAlex group_by year](https://api.openalex.org/works?filter=cites:W3197217216&group_by=publication_year), retrieved 2026-11-14.
- Source disagreement: for 2025 S2 has 157 citing papers and OpenAlex 59-61; for 2026 S2 has 105 and OpenAlex 17-20. Through 2024 the ratio is about 1.3-2.1x; from 2025 it is 2.6-5x.
- Citing papers whose title contains a Transformer/LLM keyword (transformer, LLM, language model, BERT, GPT, attention, generative, diffusion, foundation model, ViT) (heuristic), by year: 2020: 0/3; 2021: 1/30 (3%); 2022: 7/54 (13%); 2023: 11/102 (11%); 2024: 19/123 (15%); 2025: 19/157 (12%); 2026: 25/105 (24%); total 84/592 (14%) — computed from [S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=title,year&limit=500).
- "Inference" in title (heuristic): 129/592 (22%); per year 2021: 3, 2022: 10, 2023: 23, 2024: 30, 2025: 29, 2026: 32. "Training/fine-tuning" in title: 42/592 (7%) — same source.
- S2 influential citations by citing-paper year: 2020: 1; 2021: 8; 2022: 16; 2023: 23; 2024: 17; 2025: 20; 2026: 9. As a share of that year's citations: 27%, 30%, 23%, 14%, 13%, 9% for 2021-2026 — same source.

### Inferences
- The S2 curve is the more trustworthy trend line. 105 in the first ~10.5 months of 2026 annualises to roughly 120, before indexing lag is recovered; the honest reading is "plateau around 120-160 per year", not continued growth and not a collapse.
- The steepest growth (2022, 2023: +80-90% per year) coincides with the first private-Transformer papers (MPCFormer, Iron, PUMA, BumbleBee), several of which used CrypTen as their implementation base or baseline. LLM-titled papers are a rising share but still a minority (14% overall); the bulk of the growth is generic PPML, federated learning and survey literature.
- Depth is declining while volume holds: the influential share fell from about 30% (2022) to about 9-13% (2025-2026). CrypTen is drifting from "tool/baseline people build on" to "standard background reference".
- OpenAlex's post-2024 decline should not be quoted as a real decline.

### Gaps
- No month-level resolution for 2026 (OpenAlex `group_by=publication_date` returned nothing).
- 18 S2 citing records have no year; they are excluded from the per-year rows.
- 2026 is incomplete (retrieved 14 November) and S2 typically back-fills several weeks to months.

## 3. Breakdown by venue, field, country/institution and paper type

### Takeaway
Citations are spread very thin: 234 distinct venues for 592 S2 citing papers. Preprints dominate (arXiv 16%, IACR ePrint 7%), security venues account for about 21% (top-4 plus PoPETs about 8%), mainstream ML/AI conferences only about 7%, and the largest bucket (36%) is a long tail of IEEE/Elsevier/MDPI journals and smaller conferences. By country, China (108) and the US (92) dominate the OpenAlex subset.

### Cited Findings
Venues (S2, n = 592; [S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=venue,publicationVenue,year&limit=500), retrieved 2026-11-14):
- 234 distinct venue names. Top venues: arXiv.org 93; IACR Cryptology ePrint Archive 43; no venue recorded 36; IEEE S&P 17; IEEE TDSC 15; IEEE TIFS 14; IEEE Internet of Things Journal 10; USENIX Security 9; NeurIPS 8; PoPETs 7; ACM CCS 7; NDSS 7; IEEE Access 7; TrustCom 6; IEEE Trans. Services Computing 5; ASPLOS 5; Applied Sciences 5; ICML 4; ICCV 4; DAC 4; AsiaCCS 4; ACL 3; ICLR 3; AAAI 3.
- The five named security venues (S&P 17, USENIX Security 9, CCS 7, NDSS 7, PoPETs 7) total 47 = 7.9% of S2 citations.
- The named ML venues NeurIPS 8, ICML 4, ICLR 3, ACL 3 total 18 = 3.0%.
- Venue classes (heuristic regex on venue name): other journals/conferences 211 (35.6%); arXiv 93 (15.7%); other security venues (TDSC, TIFS, AsiaCCS, EuroS&P, TrustCom, Computers & Security, etc.) 69 (11.7%); security top-4 + PoPETs + EuroS&P 53 (9.0%); crypto/IACR (almost all ePrint) 47 (7.9%); ML/AI/NLP/CV conferences 43 (7.3%); systems/architecture/DB/HPC (ASPLOS, DAC, HPCA, ISCA, VLDB, USENIX ATC, EuroSys...) 40 (6.8%); no venue 36 (6.1%).
- Within "other journals/conferences": 150 distinct venues; 64 papers are in IEEE-named venues.
- Class by year (heuristic): security top-tier 2021: 5, 2022: 7, 2023: 9, 2024: 11, 2025: 18, 2026: 2 (2026 conference metadata probably still incomplete); crypto/ePrint 2022: 1, 2023: 18, 2024: 11, 2025: 14, 2026: 2; ML conferences 2022: 5, 2023: 12, 2024: 10, 2025: 8, 2026: 4; systems 2022: 6, 2023: 6, 2024: 6, 2025: 12, 2026: 9; other journals 2022: 16, 2023: 30, 2024: 53, 2025: 59, 2026: 47; arXiv 2022: 11, 2023: 11, 2024: 19, 2025: 21, 2026: 22.
- 210 of 592 citing papers have an arXiv id; 91 are arXiv-only (arXiv id and venue arXiv/none); 528 have a DOI.

Venues (OpenAlex, n = 278; [OpenAlex group_by source](https://api.openalex.org/works?filter=cites:W3197217216&group_by=primary_location.source.id), retrieved 2026-11-14):
- arXiv 14; IEEE S&P 13; IEEE TIFS 11; Edward Elgar eBooks 9; PoPETs 8; IEEE Access 6; NDSS 6; IEEE TDSC 5; IEEE IoT Journal 5; Applied Sciences 5; AAAI 3; ICCV 3; AsiaCCS 3; ASPLOS 3; HPCA 2; DAC 2; PVLDB 2; TCHES 2; IEEE Comm. Surveys & Tutorials 2.
- Source type: journal 143 (51%); conference 91 (33%); repository 17; ebook platform 13; book series 6 — [OpenAlex group_by source type](https://api.openalex.org/works?filter=cites:W3197217216&group_by=primary_location.source.type).
- Work type: article 137; conference-paper 97; preprint 20; book-chapter 13; dissertation 5; book 2; review 2; data-paper 1; paratext 1 — [OpenAlex group_by type](https://api.openalex.org/works?filter=cites:W3197217216&group_by=type).

Fields:
- OpenAlex primary topic: "Privacy-Preserving Technologies in Data" 108 (39%); "Cryptography and Data Security" 104 (37%); "Adversarial Robustness in Machine Learning" 8; "Security and Verification in Computing" 4; Quantum Information and Cryptography 3; Blockchain 3; Ethics and Social Impacts of AI 3; Digitalization, Law and Regulation 3; then a tail of single papers (medical image segmentation, EEG, retinal imaging, drug discovery x2, portfolio optimisation, renewable energy, VANETs...) — [OpenAlex group_by topic](https://api.openalex.org/works?filter=cites:W3197217216&group_by=primary_topic.id).
- OpenAlex subfield: Artificial Intelligence 128 (46%); Computer Networks and Communications 106 (38%); Information Systems 10; Computer Vision 5; Hardware and Architecture 4; Software 4; Law 3 — [OpenAlex group_by subfield](https://api.openalex.org/works?filter=cites:W3197217216&group_by=primary_topic.subfield.id).
- OpenAlex field: Computer Science 258 (93%); Social Sciences 4; Physics 3; Decision Sciences 2; Economics/Finance 2; Engineering 2; Pharmacology 2; Medicine 1; Neuroscience 1; Energy 1 — [OpenAlex group_by field](https://api.openalex.org/works?filter=cites:W3197217216&group_by=primary_topic.field.id).
- S2 fields of study (multi-label, n = 592): Computer Science 589; Engineering 141; Medicine 44; Mathematics 42; Environmental Science 13; Law 12; Business 8 — [S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=s2FieldsOfStudy&limit=500).
- Title-keyword topic counts over S2 citing papers (heuristic, overlapping): "inference" 129 (22%); MPC/secret sharing/secure computation 104 (18%); federated 92 (16%); Transformer/LLM 84 (14%); training/fine-tuning 42 (7%); GPU/hardware/accelerator/architecture 36 (6%); attack/adversarial/backdoor/leakage 34 (6%); medical/health/genomic/drug 27 (5%); homomorphic/FHE 22 (4%); differential privacy 19 (3%); vertical FL/split learning 19 (3%); TEE/enclave/confidential computing 9 (1.5%); finance/bank/fraud 6 (1%) — same S2 source.
- Federated-learning-titled citing papers by year: 2021: 3; 2022: 10; 2023: 12; 2024: 20; 2025: 25; 2026: 21 — same S2 source.

Countries and institutions (OpenAlex, n = 278, a paper counts once per country/institution):
- Countries: China 108 (39%); United States 92 (33%); Australia 20; Germany 17; Hong Kong 15; Singapore 14; Canada 10; Japan 10; UK 7; India 7; South Korea 7; UAE 6; Belgium 6; Austria 4; Taiwan 4 — [OpenAlex group_by country](https://api.openalex.org/works?filter=cites:W3197217216&group_by=authorships.countries).
- Institutions: Harbin Institute of Technology 11; Tsinghua 10; Zhejiang 9; Peking 8; BUPT 7; Fuzhou 7; RMIT 7; USC 6; Chinese Academy of Sciences 6; Ant Group 6; Intel 5; UConn 5; Xidian 5; UESTC 5; CityU Hong Kong 5; TU Darmstadt 5; Monash 5; Meta 4; Duke 4; NYU 4; UC Berkeley 4; Virginia Tech 4; NTU 4; Arizona State 4 — [OpenAlex group_by institution](https://api.openalex.org/works?filter=cites:W3197217216&group_by=authorships.institutions.id).
- Language: 277 English, 1 Finnish; open-access status: closed 98, green 65, gold 41, hybrid 36, diamond 23, bronze 15 — [OpenAlex group_by oa_status](https://api.openalex.org/works?filter=cites:W3197217216&group_by=open_access.oa_status).

Paper type:
- S2 `publicationTypes` (multi-label): JournalArticle 532; Conference 121; Review 54; Book 51; none 37 — [S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=publicationTypes&limit=500). (S2 tags arXiv/ePrint items as JournalArticle, so this label overstates journals.)
- Surveys: 54 tagged Review by S2; 47 with survey/review/SoK/overview/taxonomy-type title words; union 61 = 10.3% of 592 (heuristic). By year (union): 2021: 2; 2022: 6; 2023: 8; 2024: 13; 2025: 21; 2026: 9.
- "Framework/library/platform/compiler/system/toolkit" in title: 87 (15%) (heuristic) — same S2 source.

### Inferences
- Rough field split (combining OpenAlex topics and S2 title keywords): about three-quarters of citing work is PPML/cryptography proper; federated learning is about 16%; hardware/systems about 6-7%; applied medical about 5% and finance about 1%; a small tail (law, ethics, policy, energy) cites CrypTen as a token example of privacy tooling.
- CrypTen is cited far more from security/crypto venues and generic journals than from the ML community it was published in: NeurIPS+ICML+ICLR+ACL contribute 3%, all ML/AI/CV conferences about 7%, versus about 21% security venues and about 8% ePrint.
- The fastest-growing bucket is the long tail of journals (16 in 2022 to 59 in 2025), which is typical of a paper becoming a default background citation.
- China-affiliated authorship is the largest single block (39% of OpenAlex citing works), consistent with the Chinese PPML ecosystem (Ant Group/SecretFlow, Tsinghua, Zhejiang, HIT) using CrypTen as a comparison point.
- A systems/architecture cluster (ASPLOS 5, DAC 4, HPCA 2, ISCA 2, ISPASS 2, IEEE CAL) uses CrypTen as the workload to characterise or accelerate.

### Gaps
- No exact new-protocol / application / framework split: this needs manual or abstract-level labelling of 592 papers; only title-keyword proxies are given.
- Country/institution data exist only for the OpenAlex subset (278 of 592) and that subset under-represents arXiv/ePrint-only work.
- The 2026 security-conference count (2) is almost certainly incomplete venue metadata, not a real drop.
- CRYPTO/EUROCRYPT/ASIACRYPT proper: no citing paper in those venues appeared in the S2 venue list; the crypto bucket is essentially ePrint plus TCHES (2).

## 4. Share of surveys / passing mentions vs papers that use or benchmark against CrypTen (S2 intents)

### Takeaway
S2 classifies intent for only 179 of 592 citations (30%), and for none published in 2025-2026. Within that labelled subset 69% have a "methodology" intent and 31% are background-only; across all 592, about 16% are "highly influential" and about 10% are surveys. A defensible summary: roughly one in six citing papers materially uses or benchmarks CrypTen; the majority are background mentions.

### Cited Findings
- Intent coverage: 179 of 592 citation edges have any `intents` label; 413 have none — [S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=intents,isInfluential,contexts,year&limit=500), retrieved 2026-11-14.
- Intent combinations: methodology only 64; background + methodology 57; background only 56; background + methodology + result 2. Any-methodology 123 (68.7% of labelled, 20.8% of all); any-background 115; any-result 2; background-only 56 (31.3% of labelled, 9.5% of all) — same source.
- Labelled edges by year: 2020: 3/3; 2021: 19/30; 2022: 36/54; 2023: 63/102; 2024: 51/123; 2025: 0/157; 2026: 0/105. Methodology-intent by year: 2021: 14; 2022: 24; 2023: 46; 2024: 33 — same source.
- Highly influential edges: 95 (16.0%); 51 of them have intent labels, 44 do not. Among S2-tagged Review papers, 7 of 54 are flagged influential — same source.
- Citation contexts: 440 of 592 edges have at least one context snippet (152 none; 246 one; 71 two; 38 three; 26 four; 59 five or more). So 59 papers (10%) cite CrypTen 5+ times and 246 (42%) exactly once — same source.
- Context regex (heuristic, non-exclusive, on the 202 edges whose snippets name "CrypTen" explicitly): 94 match a "use/implement/build on/evaluate with CrypTen" pattern; 28 match a "compare/baseline/outperform CrypTen" pattern; 72 match a "frameworks such as ... CrypTen" list-mention pattern — same source.
- Transformer/LLM-titled citing papers: 84, of which 24 (29%) are flagged influential, versus 16% overall — same source.
- Surveys: union of S2 Review tag and survey-type titles = 61 (10.3%) (heuristic) — same source.

### Inferences
- Bounds on "actually uses or benchmarks against CrypTen": lower bound about 95 papers (16%, S2 influential); middle estimate about 120-125 (21%, any-methodology intent, but only measured through 2024); the context regex (94 use + 28 compare, overlapping) lands in the same 100-120 range. Upper bound is unknown because 70% of edges are unlabelled.
- Passing-mention share: 42% of citing papers cite it exactly once in text and 26% have no extractable context; with surveys at about 10%, a reasonable statement is that roughly 75-85% of citations are background/related-work mentions.
- Private-Transformer papers engage with CrypTen much more deeply than average (29% influential vs 16%), which is where CrypTen acts as a real baseline or code base (MPCFormer, SecFormer, SHAFT, Curl, PermLLM, MERGE, Comet and others are flagged influential).
- The S2 intent classifier's 69% "methodology" rate in the labelled subset overstates real use: a sentence such as "frameworks such as CrypTen [x] implement secret sharing" tends to be labelled methodology. Treat influential-flag (16%) as the conservative measure.

### Gaps
- No intent labels for 2025-2026 citations (262 edges), so any trend in use-vs-mention after 2024 rests only on the influential flag (2025: 20/157 = 13%; 2026: 9/105 = 9%).
- No manual validation of the regex context classification; error rate unknown.
- OpenAlex has no intent data.

## 5. Most-cited papers that cite CrypTen (top ~20)

### Takeaway
The most-cited citers are broad surveys and adjacent privacy tools that mention CrypTen in passing; the most-cited papers that engage with it deeply are GPU/PPML frameworks (CryptGPU, SecretFlow-SPU, Orca) and private-Transformer inference systems (Iron, MPCFormer, BOLT, BumbleBee, SIGMA, PUMA).

### Cited Findings
Top citing papers by their own S2 citation count ([S2 citations endpoint](https://api.semanticscholar.org/graph/v1/paper/arXiv:2109.00984/citations?fields=title,year,venue,citationCount,intents,isInfluential&limit=500), retrieved 2026-11-14). "infl" = S2 highly-influential flag for the CrypTen citation; intents as given by S2 (blank = unlabelled):

| # | Cites | Year | Paper | Venue | About | S2 intent / infl |
|---|---|---|---|---|---|---|
| 1 | 1407 | 2022 | Transformers in Medical Imaging: A Survey | Medical Image Analysis | survey, medical vision | methodology / no |
| 2 | 772 | 2021 | Trustworthy AI: From Principles to Practices | ACM Computing Surveys | survey, trustworthy AI | methodology / no |
| 3 | 627 | 2021 | Opacus: User-Friendly Differential Privacy Library in PyTorch | arXiv | DP library (Meta) | - / no |
| 4 | 264 | 2021 | CryptGPU: Fast Privacy-Preserving Machine Learning on the GPU | IEEE S&P | GPU MPC framework built on CrypTen | methodology+background / yes |
| 5 | 231 | 2022 | Iron: Private Inference on Transformers | NeurIPS | HE+MPC Transformer inference | background+methodology / yes |
| 6 | 209 | 2024 | BOLT: Privacy-Preserving, Accurate and Efficient Inference for Transformers | IEEE S&P | 2PC Transformer inference | background / no |
| 7 | 184 | 2021 | Privacy-Preserving Machine Learning: Methods, Challenges and Directions | arXiv | PPML survey | methodology+background / yes |
| 8 | 180 | 2021 | SiRnn: A Math Library for Secure RNN Inference | IEEE S&P | 2PC math-function protocols | background / no |
| 9 | 169 | 2023 | Preserving data privacy in machine learning systems | Computers & Security | survey | background / no |
| 10 | 166 | 2023 | BumbleBee: Secure Two-party Inference Framework for Large Transformers | ePrint (NDSS 2025) | 2PC Transformer inference | methodology / no |
| 11 | 159 | 2022 | MPCFormer: fast, performant and private Transformer inference with MPC | ICLR | MPC-friendly Transformer distillation, implemented in CrypTen | methodology+background / yes |
| 12 | 158 | 2024 | SIGMA: Secure GPT Inference with Function Secret Sharing | ePrint (PoPETs) | FSS GPU Transformer inference | - / no |
| 13 | 147 | 2023 | When Foundation Model Meets Federated Learning | arXiv | survey/position, FL + foundation models | methodology / no |
| 14 | 145 | 2024 | A Survey on Semantic Communication Networks: Architecture, Security, and Privacy | IEEE Comm. Surveys & Tutorials | survey | - / yes |
| 15 | 140 | 2024 | Secure Multi-Party Computation for Machine Learning: A Survey | IEEE Access | MPC-for-ML survey | background+methodology / no |
| 16 | 135 | 2023 | PUMA: Secure Inference of LLaMA-7B in Five Minutes | Security and Safety | 3PC LLM inference (SPU) | - / no |
| 17 | 130 | 2024 | ZKML: An Optimizing System for ML Inference in Zero-Knowledge Proofs | EuroSys | ZK proofs of inference | - / no |
| 18 | 107 | 2022 | Federated Learning and Meta Learning: Approaches, Applications, and Directions | IEEE Comm. Surveys & Tutorials | survey | background / no |
| 19 | 105 | 2020 | Leakage of Dataset Properties in Multi-Party Machine Learning | USENIX Security | attack on multi-party ML | background / no |
| 20 | 100 | 2023 | Experimenting with Zero-Knowledge Proofs of Training | ePrint (CCS) | ZK proof of training | - / no |
| 21 | 94 | 2023 | A Survey of Trustworthy Federated Learning ... | The Web Conference | survey | - / no |
| 22 | 94 | 2021 | Secure Quantized Training for Deep Learning | ICML | MPC training (MP-SPDZ) | methodology+background / yes |
| 23 | 92 | 2022 | Scaling up Trustless DNN Inference with Zero-Knowledge Proofs | arXiv | ZK inference | methodology+background / yes |
| 24 | 89 | 2021 | Efficient-FedRec | EMNLP | federated news recommendation | - / no |
| 25 | 83 | 2023 | Securely Outsourcing Neural Network Inference to the Cloud With Lightweight Techniques | IEEE TDSC | secure inference | background / no |

- Next in rank: Pika (FSS over rings, 76); SecretFlow-SPU (USENIX ATC 2023, 75, infl); SecFloat (S&P 2022, 70); Orca (S&P 2024, 69, infl); AutoFHE (65); Leia (TIFS, 62); LinGCN (NeurIPS 2023, 61) — same source.
- Other influential-flagged citers of note (S2 citation counts): SoK: Cryptographic Neural-Network Computation (S&P 2023, 59); SHAFT (NDSS 2025, 53); SecFormer (ACL 2024, 51); SecGNN (51); AutoReP (ICCV 2023, 46); Characterization of MPC-based Private Inference for Transformer-based Models (ISPASS 2022, 43); PPMLAC (ISCA 2022, 34); SAL-ViT (ICCV 2023, 31); NFGen (CCS 2022, 24); PermLLM (23); MPCDiff (NDSS 2024, 18); MERGE (AAAI, 18); MPC-Minimized Secure LLM Inference (17); Curl (13); Comet (S&P 2025, 10); MPC-Pipe (ASPLOS, 10) — same source.
- Distribution of the citing papers' own citation counts (S2): median 3, mean 18.6; 153 of 592 (26%) have zero citations; 181 have >= 10; 46 have >= 50; 20 have >= 100 — same source.
- OpenAlex gives a similar ordering with different counts, e.g. Transformers in medical imaging 1539; Trustworthy AI 777; A Survey on Intelligent Internet of Things 345; CryptGPU 201; Secure MPC for ML: A Survey 162; SiRnn 120; PUMA 114; BOLT 107; ZKML 105; BumbleBee 69; Orca 63. OpenAlex median 5, mean 24.1, 55 of 278 with zero — [OpenAlex citing works](https://api.openalex.org/works?filter=cites:W3197217216&sort=cited_by_count:desc), retrieved 2026-11-14.

### Inferences
- Of the top 20 citers, 8 are surveys/position papers, 6 are private Transformer/LLM inference systems, 3 are ZK-ML papers, and only one (CryptGPU) is a general MPC framework that directly extends CrypTen.
- No citing paper is itself a blockbuster inside PPML: the highest-cited PPML-proper citers sit at 160-260 citations, i.e. CrypTen (592) out-cites almost every paper that cites it except three out-of-field surveys/tools.
- The citing population is low-impact on average (median 3 citations, 26% uncited), consistent with the long-tail journal profile in section 3.

### Gaps
- Per-paper descriptions in the "About" column are from titles and my prior knowledge of these papers, not re-verified from each paper's text; whether e.g. "Transformers in Medical Imaging" really cites CrypTen (vs an S2 reference-matching error) was not checked.
- One junk S2 record (title "Future Generation Computer Systems", no year, 78 citations) was excluded from the table.
- S2 and OpenAlex disagree on individual counts (e.g. CryptGPU 264 vs 201, BOLT 209 vs 107, BumbleBee 166 vs 69) because S2 merges preprint and published versions more aggressively.

## 6. GitHub stars/forks/dependents and maintenance status

### Takeaway
facebookresearch/CrypTen has 1,648 stars and 303 forks but is archived (read-only since 13 May 2025); the last human-meaningful release is PyPI 0.4.1 (December 2022) and the final commits are automated formatting codemods. Citations kept arriving at 100+ per year after the code stopped moving.

### Cited Findings
- Stars 1,648; forks 303; open issues+PRs 94; subscribers (watchers) 2 as reported by the API; created 2019-08-15; last push 2024-11-23; `archived: true`; MIT licence; language Python — [GitHub API](https://api.github.com/repos/facebookresearch/CrypTen), retrieved 2026-11-14.
- The repo page states it was "archived by the owner on May 13, 2025" — [GitHub repo](https://github.com/facebookresearch/CrypTen), retrieved 2026-11-14.
- Last three commits: 2024-11-23 "Convert directory fbcode/deeplearning to use the Ruff Formatter"; 2024-10-19 "Clean up errors and remove unused ignores"; 2024-07-18 "Add missing Pyre mode headers" (all automated codemods) — [GitHub commits API](https://api.github.com/repos/facebookresearch/CrypTen/commits?per_page=3), retrieved 2026-11-14.
- Only one GitHub release: v0.1, 2020-04-21 — [GitHub releases API](https://api.github.com/repos/facebookresearch/CrypTen/releases), retrieved 2026-11-14.
- PyPI package `crypten`: releases 0.1 (2020-02-05), 0.4.0 (2021-09-09), 0.4.1 (2022-12-08, latest) — [PyPI JSON](https://pypi.org/pypi/crypten/json), retrieved 2026-11-14.
- PyPI downloads: 262 in the last month, 47 last week, 7 last day — [pypistats](https://pypistats.org/api/packages/crypten/recent), retrieved 2026-11-14.
- GitHub dependents page shows "0 Repositories" and "0 Packages" — [GitHub dependents](https://github.com/facebookresearch/CrypTen/network/dependents), retrieved 2026-11-14.

### Inferences
- Citations per star: 592 S2 citations / 1,648 stars is about 0.36; citations per fork about 2.0. The 303 forks are the more relevant adoption signal: many citing papers (CryptGPU, MPCFormer, SecFormer, Curl and similar) ship as CrypTen forks rather than as dependents, which is why the dependents graph reads 0.
- "0 dependents" is more likely an artefact (archived repo, package installed from source/forks, dependency graph not populated) than proof that nobody depends on it; 262 PyPI downloads per month confirms low but non-zero use.
- Citation flow is decoupled from maintenance: the last feature release was December 2022, yet 2023-2025 were the three highest citation years (102, 123, 157 on S2). That is consistent with CrypTen being cited as a reference point/baseline and as a frozen code base to fork, not as a living dependency.
- The declining influential share (section 2) lines up with the maintenance timeline: deep-use citations peaked in 2023 (23), the year after the last release.

### Gaps
- No star-history time series (would need the stargazers API with timestamps or a third-party tracker), so stars-vs-citations over time is not shown.
- Number of forks with independent commits, and number of public repos importing `crypten`, were not measured (GitHub code search requires authentication).
- GitHub API reports `subscribers_count` 2, which looks implausibly low for a 1.6k-star repo and may reflect the archived state; not verified against the web UI.
