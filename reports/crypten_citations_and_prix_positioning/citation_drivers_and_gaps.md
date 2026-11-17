# Citation drivers for framework papers and open positioning gaps in MPC-for-Transformers (as of 2026-11-14)

Reading notes for the report writer:

- "Cited Findings" are things I retrieved this session, with the URL they came from. Many were read only at abstract or search-snippet level; where so, it is marked "(abstract only)" or "(snippet)".
- Three full-text fetches failed with HTTP 403 (both ePrint SoK PDFs, the PeerJ article page), and Semantic Scholar and OpenAlex citation APIs were rate-limited. Citation counts are therefore sparse and are a major gap.
- Anything marked "recalled, not verified this session" comes from my background knowledge and should be checked before it goes into a paper or report.
- "Local observation" means a fact read from the repo (`README.md`, `paper/prix.tex`, `paper/references.bib`), not from the web.

## 1. What is known about citation drivers for software and systems papers?

### Takeaway
The best-controlled systems-specific estimate is that releasing an artifact goes with about 34% more citations after controls (75% unadjusted), and preprinting with about 20%. Code sharing by itself shows no significant effect in the largest cross-field study. All of this evidence is correlational, and the studies agree the benefit tracks whether the repository is actually used (stars), not whether a link exists.

### Cited Findings
- Systems papers (56 systems conferences, 2,439 papers): papers with shared artifacts averaged about 75% more citations; after a multilevel mixed-effects model controlling for author, paper and conference factors, still about 34% more (snippet; article page returned 403) — [Frachtenberg 2022, PeerJ CS](https://peerj.com/articles/cs-887)
- Same study: about 20% of shared artifacts were no longer accessible four years after publication, mostly those hosted on personal and academic websites (snippet) — [Frachtenberg 2022, PeerJ CS](https://peerj.com/articles/cs-887)
- Across about 122,000 publications (PLOS 2018-2023 plus a PMC comparison group): preprint release correlates with about 20.2% more citations; data in a repository with about 4.3%; **code sharing shows no significant citation advantage** (abstract only; arXiv preprint, no journal listed) — [Colavizza et al. 2024, arXiv:2404.16171](https://arxiv.org/abs/2404.16171)
- Earlier study of 531,889 PLOS and BMC articles: statements linking to data in a repository go with up to 25.36% (±1.07%) higher citation impact, from a citation-prediction model, so an upper-bound correlational estimate (snippet) — [Colavizza et al. 2020, arXiv:1907.02565](https://arxiv.org/abs/1907.02565)
- ML, robotics and control conferences 2016-2021: share of papers with code at least doubled; the most-cited NeurIPS papers consistently included open-source code; popular repositories generally have high paper citation counts (abstract only; no effect size on the abstract page) — [Zhou et al. 2023, arXiv:2308.10008](https://arxiv.org/abs/2308.10008)
- 1,149 academic AI GitHub repositories: Spearman correlation above 0.7 between repository stars and citations of the linked paper; many academic repos stay obscure (178 had fewer than 10 stars) (snippet) — [Fan/Xia et al. 2020, arXiv:2010.02472](https://arxiv.org/abs/2010.02472)
- About 3,500 GitHub links from about 10,000 software-engineering papers: a popular repository increasingly correlates with citation count in recent years (snippet) — [Alrashedy 2023, arXiv:2310.01566](https://arxiv.org/abs/2310.01566)
- Artifact-evaluation badges: AE papers correlate with more citations at some venues (ECOOP 2013: 22.25 vs 15.67 average citations), and the authors say explicitly that they cannot conclude causation (snippet) — [Childers and Chrysanthis, ICDE 2018](https://db.cs.pitt.edu/assets/pdf/2018.icde.ChildersC18.pdf)
- Software citation practice: in Howison and Bullard's biology sample, about 37% of software mentions cite a publication and about 31% are name-only in-text mentions; software itself and its version are seldom cited, the describing paper is (snippet; the figures vary by secondary source) — [Druskat et al. 2024, arXiv:2402.14602](https://arxiv.org/abs/2402.14602)
- JOSS exists partly to give software a citable paper placeholder, i.e. the community's working assumption is that people cite a paper, not a repo (snippet) — [Software Citation Workshop 2022, arXiv:2302.07500](https://arxiv.org/abs/2302.07500)
- Industry affiliation: of 399,881 AI articles 2010-2021, estimated chance of reaching the top citation decile was 9.4% for academic, 15.4% for hybrid and 19.3% for industry papers; the authors urge caution (snippet) — [HKU Libraries guest post](https://blog-sc.hku.hk/?p=3336)
- AI papers 2018-2022: 12% of industry-funded papers reached high citation rates against 4% of non-industry-funded and 2% of unfunded papers; industry-funded work is also more insular (snippet) — [arXiv:2512.05714](https://arxiv.org/abs/2512.05714v1)
- Titles: a cross-field analysis found longer titles correlate with fewer citations; not ML-specific (snippet of a university news summary of Elgendi's IEEE Access study) — [UBC Engineering news](https://engineering.ubc.ca/news/2019/tips-boosting-your-citation-count-inspired-machine-learning)
- A 2026 preprint reports that more readable NeurIPS papers tend to receive more citations and that acronym density in NeurIPS titles rose from 0.33 to 3.21 per 100 words (1987 to 2024); it does not test acronyms against citations (snippet; not peer reviewed) — [arXiv:2605.08889](https://arxiv.org/pdf/2605.08889)

### Inferences
- The defensible headline for a systems-style paper is "artifact release is associated with roughly a third more citations after controls" (Frachtenberg), not a causal claim. Colavizza 2024's null result for code sharing is the necessary counterweight: a code link alone does little. The two results are reconcilable if the benefit comes from use (the stars-citations correlation of 0.7) and not from the link.
- Because people cite the describing paper and not the software, the paper must be the single obvious thing to cite, and it must exist as a preprint early (the 20% preprint association is the largest general effect found).
- A lone academic author lacks the industry-affiliation advantage (19.3% vs 9.4% top-decile chance). This cannot be changed by framing; it argues for compensating through co-authors or endorsements from authors of the implemented protocols, which is speculation, not evidence.
- Artifact hosting matters for longevity: 20% artifact link rot in four years, concentrated on personal sites, argues for GitHub plus an archived DOI.

### Gaps
- No study found that measures the effect of pip-installability, documentation, tutorials or Colab notebooks on citations. These are plausible mechanisms behind "repository popularity" but are unmeasured in what I retrieved.
- No study found on venue choice (ML vs security vs crypto vs JMLR MLOSS) as a citation driver for software papers, and none on CITATION.cff or README BibTeX.
- No causal estimate for artifact-evaluation badges; no security-conference-specific result.
- No ML-specific evidence on name memorability or "Name: subtitle" titles.
- Heumüller et al. (Empirical Software Engineering 2020, ICSE artifacts 2007-2017) surfaced in search but its citation result was not retrieved.

## 2. How did canonical library papers frame their story, and is there precedent for "implementations of others' protocols" becoming the standard citation?

### Takeaway
The clearest precedent is MP-SPDZ, a single-author CCS 2020 paper whose stated contribution is 34 protocol variants behind one Python interface, and which is now a standard MPC citation. The retrievable framing evidence for ML libraries is in their titles, which lead with usability ("user-friendly", "friendly", "imperative style") paired with performance; I did not re-read their full texts this session.

### Cited Findings
- MP-SPDZ's ePrint entry describes it as a fork of SPDZ-2 extended to 34 protocol variants behind one Python interface, published at ACM CCS 2020 (snippet) — [Keller, ePrint 2020/521](https://eprint.iacr.org/2020/521)
- MP-SPDZ's documentation carries a BibTeX entry asking for academic citation of the CCS 2020 paper (snippet) — [MP-SPDZ docs](https://mp-spdz.readthedocs.io/en/latest/reading.html)
- MP-SPDZ had 458 Crossref-registered citations when queried on 2026-11-14 (Crossref undercounts relative to Google Scholar) — [Crossref API](https://api.crossref.org/works?query.bibliographic=MP-SPDZ+A+Versatile+Framework+for+Multi-Party+Computation&rows=1)
- ABY ("A Framework for Efficient Mixed-Protocol Secure Two-Party Computation", NDSS 2015) had 678 Crossref-registered citations on 2026-11-14 — [Crossref API](https://api.crossref.org/works?query.bibliographic=ABY+A+Framework+for+Efficient+Mixed-Protocol+Secure+Two-Party+Computation&rows=1)
- SecretFlow-SPU's title is "A Performant and User-Friendly Framework for Privacy-Preserving Machine Learning" (USENIX ATC 2023); it reports beating prior PPML frameworks in 23 of 24 settings and up to 4.1x over MP-SPDZ in WAN (snippet) — [Ma et al., USENIX ATC 2023](https://www.usenix.org/system/files/atc23-ma.pdf)
- CrypTen's title is "Secure Multi-Party Computation Meets Machine Learning" (NeurIPS 2021); a third-party review page lists it at 390 citations, with no snapshot date, so treat as a floor of unknown age — [Liner review page](https://liner.com/review/crypten-secure-multiparty-computation-meets-machine-learning); paper at [arXiv:2109.00984](https://arxiv.org/abs/2109.00984)
- A 2026 comparison paper describes MP-SPDZ as "a viable framework" that "is not nearly as user friendly as SPU", and SPU as "the only machine learning framework, that is currently not deprecated" among those it considered, while noting SPU "isn't that well maintained and receives few commits per month" and has minimal API documentation — [arXiv:2605.04858](https://arxiv.org/html/2605.04858)
- For scale within the sub-field: BOLT (IEEE S&P 2024) had 86 and Orca (IEEE S&P 2024) 54 Crossref-registered citations on 2026-11-14 — [Crossref API](https://api.crossref.org/works?query.bibliographic=BOLT+Privacy-Preserving+Accurate+and+Efficient+Inference+for+Transformers&rows=1)

### Inferences
- MP-SPDZ shows that "many published protocols, one interface, by a small team" can become the default citation in MPC, and that such a paper is cited for two reasons: as a tool used, and as the source of a baseline number. Its documented weakness (usability) and SPU's (maintenance, documentation) are both on record in a 2026 paper, which is the opening for a usability-first successor in the Transformer niche.
- The framing that fits a "many protocols under one API" framework is therefore unification plus usability, with performance as the proof that unification costs nothing. This matches the titles of PyTorch ("An Imperative Style, High-Performance Deep Learning Library"), Opacus ("User-Friendly Differential Privacy Library in PyTorch"), Flower ("A Friendly Federated Learning Research Framework") and SPU. The title wording of PyTorch, Opacus and Flower is recalled, not verified this session.
- Local observation: the current abstract in `paper/prix.tex` is protocol-first. It leads with the `fss` gates and accuracy findings; the framework appears in the third paragraph as the means of comparison. That is a different paper type from MP-SPDZ or CrypTen. A protocol paper is cited by people who compare against that protocol; a framework paper is cited by everyone who uses or benchmarks with it. Whether to split into two papers (protocol paper plus framework/benchmark paper) is a judgment the evidence here cannot settle, but the precedents above are all framework-first papers.

### Gaps
- I did not retrieve the text of the PyTorch, JAX, scikit-learn, Hugging Face Transformers, Opacus, Flower, FedML, LEAF, OpenFHE, HEBench or MLPerf papers, so I have no sourced statement of how each framed its contribution, and no citation counts for them (Semantic Scholar returned 429, OpenAlex's keyless budget was exhausted, Crossref lookups for these failed intermittently).
- No evidence retrieved on whether benchmark-harness papers (HEBench, MLPerf, LEAF) are cited more or less than library papers.
- No current Google Scholar counts for CrypTen, SPU, MPCFormer, PUMA, BumbleBee, SIGMA, Curl, SHAFT or Nimbus. A sibling note on CrypTen citations may cover this.

## 3. What gaps exist in the 2024-2026 MPC-Transformer landscape?

### Takeaway
The strongest documented gap is comparability: an October 2026 analysis of 62 private-Transformer-inference systems found one directly comparable pair out of 1,891, and two 2026 SoKs make reproducibility and cross-framework comparability central themes. The incumbent ML-facing MPC library, CrypTen, was archived in May 2025, and the one remaining ML-focused MPC framework is described as thinly maintained.

### Cited Findings
- Of 1,891 candidate pairs among 62 private Transformer inference systems, only one is "directly comparable under shared assumptions"; cryptographic gains always appear alongside other factors such as model fidelity, hardware and cost accounting; the scaling frontier "has plateaued at 13B parameters" (abstract only; v1 dated 2026-10-14) — [Das, Azad and Saxena, arXiv:2610.19607](https://arxiv.org/abs/2610.19607)
- A SoK under major revision at USENIX Security says it "evaluate[s] the reproducibility of prior systems" and re-benchmarks representative solutions "under standardized configurations" (abstract only; PDF returned 403, so how many systems reproduced is unknown) — [Chen et al., ePrint 2026/491](https://eprint.iacr.org/2026/491)
- A September 2026 SoK systematizes 58 cryptographic private-Transformer frameworks (2022-2026); it identifies four classes of security concern affecting 5 frameworks; 16 frameworks rely on empirically calibrated or distribution-specific mechanisms and 21 need additional training, "limiting generalization and cross-framework comparability"; it lists 12 open problems and 16 outlooks, with evaluation and scalability among the named areas (abstract only) — [Kei and Chow, ePrint 2026/2005](https://eprint.iacr.org/2026/2005)
- The same SoK says 46 of its 58 frameworks also appear in Chen et al., i.e. two overlapping SoKs now exist (snippet) — [Kei and Chow, ePrint 2026/2005](https://eprint.iacr.org/2026/2005)
- A CKKS-focused SoK on private LLM inference likewise says differing packing layouts, model fidelity and reported metrics make comparison and reproducibility hard (snippet) — [Al Badawi et al., ePrint 2026/935](https://eprint.iacr.org/2026/935)
- The `facebookresearch/CrypTen` repository was archived by its owner on 2025-05-13 and is read-only; PyPI's latest listed version is 0.4.1 (snippet) — [CrypTen on GitHub](https://github.com/facebookresearch/crypten); [PyPI](https://pypi.org/project/crypten)
- A research fork exists: CrypTorch depends on a modified "crypten-plus-plus" installed from a local checkout, with no published releases (snippet) — [psu-paws/cryptorch](https://github.com/psu-paws/cryptorch)
- A 2026 comparison paper states SPU is the only non-deprecated ML-focused MPC framework it considered, ran its benchmarks on CPUs only, and argues GPU gains are probably much smaller in MPC than FHE — [arXiv:2605.04858](https://arxiv.org/html/2605.04858)
- Truncation: a USENIX Security 2023 paper reports a hidden security issue in many probabilistic truncation protocols; its slides list affected lines of work including [EGK+20], [MR18] and [MZ17] (snippet; mapping of these keys to named systems not verified) — [Li et al., ePrint 2023/909](https://eprint.iacr.org/2023/909); [slides](https://www.usenix.org/system/files/sec23_slides_li-yun.pdf)
- Truncation implementations: an AAAI 2025 paper analysed open-source code and found probabilistic-truncation errors caused by simplified implementations with incorrectly sampled randomness; CrypTen is in its list of affected platforms (snippet; the specific CrypTen defect was not confirmed) — [Zhou et al., AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34458)
- CrypTen's own paper acknowledges its truncation yields wrong results with small probability (snippet) — [Knott et al., arXiv:2109.00984](https://arxiv.org/pdf/2109.00984)
- MPCFormer's authors acknowledge their results were tested on a single MPC system (snippet) — [MPCFormer, arXiv:2211.01452](https://arxiv.org/pdf/2211.01452)
- Private fine-tuning: a search for 2025-2026 work on LoRA or LLM fine-tuning under MPC returned HE and federated approaches (Zama's HE LoRA, FedShield-LLM, SHE-LoRA, SecLoRA via functional encryption) and no end-to-end MPC LoRA training framework — [Zama, arXiv:2505.07329](https://arxiv.org/pdf/2505.07329); [FedShield-LLM, arXiv:2506.05640](https://arxiv.org/pdf/2506.05640); [SecLoRA, ePrint 2026/1212](https://eprint.iacr.org/2026/1212)

### Inferences
- Answers to the specific sub-questions, with confidence:
  - *Maintained, pip-installable, GPU-capable framework with secure truncation?* I found none documented. CrypTen is pip-installable but archived, and its truncation is flagged in the literature. SPU is maintained (thinly) and was only benchmarked on CPU in the source I read. This is a negative from limited searching, not a verified absence; Piranha and Orca/SIGMA's GPU code exist (recalled) but I did not check their packaging or maintenance.
  - *Accepted apples-to-apples benchmark?* No. Das et al.'s "one comparable pair in 1,891" is the citable statement of the problem, and the Chen et al. SoK's re-benchmarking is the closest thing to a fix. Neither is a reusable harness as far as the abstracts show.
  - *Do papers complain about baselines and CrypTen?* Yes at the level of comparability and reproducibility (three 2026 sources). Complaints about inconsistent network settings specifically were not retrieved in quotable form.
  - *JAX ecosystem unserved?* Unverified. SPU's front end accepts JAX programs (recalled, not verified this session), so "first MPC framework for JAX" would be wrong; "MPC protocols executed as XLA kernels on accelerators" may be defensible but needs checking against SPU.
  - *Private fine-tuning under MPC unserved?* Appears so from one search; treat as a lead, not a claim.
  - *FSS on GPU accessible to non-experts?* No source retrieved either way. Recalled: SIGMA and Orca ship as C++/CUDA research artifacts, not Python packages.
- Three default-citation niches follow, ordered by strength of evidence:
  1. **The comparability harness.** Evidence is strong and recent that the field lacks one. The citing sentence would be "we evaluate under the common settings of [X]" or "baseline numbers from [X]". Local observation: the paper's implementation-factor vs protocol-factor decomposition answers Das et al.'s "attribution" finding directly, and the paper already cites that work.
  2. **The maintained successor to CrypTen.** Evidence: archive date, the truncation literature, and a 2026 paper calling the alternatives deprecated. The citing sentence would be "implemented in [X]". Local observation: the README already has a CrypTen migration guide, which is the right artifact for this niche. Many recent systems were built on CrypTen (MPCFormer, Curl, SHAFT: recalled, not verified), so their follow-up work needs a new base.
  3. **MPC fine-tuning and training of Transformers.** Evidence is thin (one search), but the niche looks empty and the first usable tool tends to collect the citations.
- Timing risk: two SoKs and one comparability analysis appeared between March and October 2026. The Chen et al. SoK, if accepted with a public re-benchmark, could occupy niche 1. An arXiv or ePrint posting before that SoK's camera-ready, and contact with the SoK authors so the framework is in their tables, would matter more than venue polish. This is speculation about priority, not an evidence-backed claim.
- The security findings in the local paper (input-recovery flaws in released FuseFSS and SHAFT artifacts) are citation-relevant: Kei and Chow's SoK counts "security concerns affecting 5 frameworks", so later SoKs will cite whoever documents such flaws. Note that Kei and Chow are SHAFT's authors, so disclosure handling affects how the framework is described in the most relevant SoK.

### Gaps
- Full text of both SoKs and of Das et al. was not read. Unknown: how many artifacts Chen et al. could build and run, whether they release a harness, the 12 open problems in Kei and Chow, and which base frameworks the 58 to 62 systems build on (a count of "built on CrypTen" vs "built on SPU" would be the single most useful number for niche 2).
- Not verified: GPU and packaging status of SPU, Piranha, Orca, SIGMA, and whether BumbleBee, PUMA and Nimbus artifacts all live in SPU.
- No quotable complaints about inconsistent LAN/WAN settings were retrieved, though the theme is implied by the comparability findings.
- Whether any MPC-based (not HE or FL) LLM fine-tuning system exists in 2025-2026 needs a dedicated search.

## 4. Which communities are the largest potential citers, and what does each need?

### Takeaway
I found no bibliometric breakdown of who cites MPC-ML frameworks, so this section is mostly inference. The retrieved evidence supports two citer needs directly: comparison papers need a non-deprecated, usable framework to run, and SoKs need systems that fit their taxonomies and comparability criteria.

### Cited Findings
- A 2026 applied comparison of cryptographic ML technologies selected its MPC framework on the criterion of being ML-focused and not deprecated, and assessed ease of use and documentation — [arXiv:2605.04858](https://arxiv.org/html/2605.04858)
- SoK authors organise systems by systems, models and cryptography levels and by security boundary, and flag frameworks needing retraining or calibrated mechanisms as less comparable — [Kei and Chow, ePrint 2026/2005](https://eprint.iacr.org/2026/2005)
- Comparability analyses use evaluation-setup compatibility (shared assumptions) as the criterion for linking systems — [Das et al., arXiv:2610.19607](https://arxiv.org/abs/2610.19607)
- Federated-learning LoRA work treats MPC as one of several secure-aggregation options and calls it complex for heterogeneous cross-device settings (snippet) — [SHE-LoRA summary](https://www.themoonlight.io/review/she-lora-selective-homomorphic-encryption-for-federated-tuning-with-heterogeneous-lora)

### Inferences
- Likely citer groups and what each needs (inference, ordered by my estimate of volume):
  - **Protocol designers (crypto and security venues)** need a baseline number and a place to implement their gate. They cite if adding a protocol is cheap and the reported baseline is trusted. Need: documented "add a preset" path, per-protocol fidelity checks against official artifacts, rounds and bytes reported alongside time.
  - **ML/NLP privacy researchers (co-design, MPC-friendly architectures, the MPCFormer lineage)** need a Python library that loads Hugging Face checkpoints and runs on a GPU. They were CrypTen's main citers (recalled). Need: pip install, converters, notebooks, a migration guide.
  - **SoK and survey authors** need a system that slots cleanly into a taxonomy row with unambiguous threat model, and ideally a tool they can use to regenerate comparable numbers. Need: a one-table statement of threat model, truncation functionality and supported protocols.
  - **Cross-technology comparison papers (FHE vs MPC vs TEE, applied medical and finance)** need a single trustworthy MPC number for a named model. Need: a results table with provenance for standard models (BERT-base, GPT-2, a small LLM) under named network settings.
  - **Federated learning** is the largest adjacent community but, on the evidence retrieved, uses HE or secure aggregation and regards general MPC as heavy; a low-yield target unless the fine-tuning story is developed.
- A framework can serve the first two groups as a tool and the last three as a source of numbers. The numbers route needs committed, provenance-tracked results; local observation: the project's rule is that no results are committed until studies are rerun, so the numbers route is not yet open.

### Gaps
- No data on the venue or field distribution of papers citing CrypTen, MP-SPDZ or SPU (citation APIs were rate-limited). This would directly rank the citer communities and is worth doing with an API key.
- No evidence retrieved on TEE/confidential-computing comparison papers and which MPC baselines they cite.

## 5. Which dissemination tactics have evidence behind them?

### Takeaway
Only three tactics have quantitative support in what I retrieved: post a preprint early (about 20% association), release a durable artifact (about 34% adjusted in systems), and make the repository popular enough to be used (stars-citations correlation above 0.7). Everything else on the usual list is unmeasured practice.

### Cited Findings
- Preprint release: about 20.2% citation advantage on average (correlational) — [Colavizza et al. 2024, arXiv:2404.16171](https://arxiv.org/abs/2404.16171)
- Artifact release in systems: about 34% more citations after controls (correlational) — [Frachtenberg 2022, PeerJ CS](https://peerj.com/articles/cs-887)
- Durable hosting: about 20% of artifacts unreachable after four years, mainly on personal and academic sites — [Frachtenberg 2022, PeerJ CS](https://peerj.com/articles/cs-887)
- Repository popularity tracks citations (Spearman above 0.7), while a bare code link shows no significant advantage in the cross-field study — [arXiv:2010.02472](https://arxiv.org/abs/2010.02472); [arXiv:2404.16171](https://arxiv.org/abs/2404.16171)
- AE badges correlate with citations at some venues, causation not established — [Childers and Chrysanthis, ICDE 2018](https://db.cs.pitt.edu/assets/pdf/2018.icde.ChildersC18.pdf)
- People cite a describing paper far more than the software itself, and tools that recover a preferred citation depend on metadata most projects lack — [Druskat et al. 2024, arXiv:2402.14602](https://arxiv.org/abs/2402.14602)
- MP-SPDZ puts its preferred BibTeX in its documentation — [MP-SPDZ docs](https://mp-spdz.readthedocs.io/en/latest/reading.html)

### Inferences
- Evidence-backed, in priority order: (1) get a citable preprint out with the code public on the same day; (2) archive the artifact with a DOI in addition to GitHub; (3) invest in whatever makes the repository used, since use and not availability is what correlates.
- Plausible but unmeasured: CITATION.cff, README BibTeX, a leaderboard site, Hugging Face integration, conference tutorials, AE badges, contacting authors of implemented protocols and of the 2026 SoKs. These are cheap; the software-citation literature supports the first two indirectly (one unambiguous thing to cite).
- Local observations relevant to these tactics: the README already contains a BibTeX block (line 156) and Colab notebooks; there is no `CITATION.cff` at the repo root; the README advertises `pip install prix-jax` while the project instructions describe the package as unpublished, so the install path a reader would try first should be confirmed to work before any preprint.
- A SoK or benchmark companion is the tactic with the best fit to the documented gap (question 3), but two SoKs already exist for 2026; a third SoK is less differentiated than a reusable harness with regenerable tables.

### Gaps
- No evidence retrieved, for or against, on leaderboards, Hugging Face integration, tutorials, or author outreach as citation drivers.
- No evidence on venue choice. Precedents point both ways: CrypTen at NeurIPS, MP-SPDZ at CCS, SPU at USENIX ATC, SIGMA and Wave at PoPETs; I have no comparable citation counts to rank them.
- JMLR MLOSS track outcomes were not researched.
