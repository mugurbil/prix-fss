# Human + AI-agent (Claude Code) workflow for auditing PriX

> [!NOTE]
> Repo metrics below were measured on branch `security` at `74eaa4b` (2026-11-07). Since then on `main` (`4791537`), `prix/__init__.py` enabled the persistent XLA compilation cache by default (`9a10038`) and `fss`'s `inv_sqrt` was upgraded to 12-bit per-window `bior_scaled`. See [`../prix_codebase_audit_approach.md`](../prix_codebase_audit_approach.md).

Repo facts measured on 2026-11-07, branch `security` at `74eaa4b`, clean tree:
- `prix/` holds about 36.9k lines of Python across all subpackages (`find prix -name '*.py' | xargs cat | wc -l`) plus about 1.8k lines in `prix/csrc` (C/AES PRNG). The counts below cover only files directly inside each directory (non-recursive, .py/.c/.yaml). Top level `prix/*.py` 14.5k. Subpackages: `nn` 5.1k, `fss` 4.4k, `provider` 4.2k, `approximations` 3.3k, `communicator` 3.0k, `he` 1.75k, `config` 1.3k (YAML), `optim` 0.2k. Outside the library: `tests` 15.7k across 35 files, `benchmarks` 15.8k, `examples` 0.5k.
- The largest top-level files are `array.py` 1274, `luts.py` 1135, `launcher.py` 1119, `random.py` 1093, `protocols.py` 1087, `gradients.py` 953, `onehot_cmp.py` 917, `__init__.py` 793, `preprocessing.py` 760, `dealer.py` 754, `security.py` 604 and `circuit.py` 584.
- Matches for `pallas|triton|custom_call|ffi` appear in `luts.py`, `he/seal.py`, `sharding.py`, `security.py`, `onehot_cmp.py`, `launcher.py`, `ringprobe.py`, `he/bfv.py` and `nn/`. These are text matches only. I did not confirm that any of them is a custom GPU/TPU kernel, so the kernel audit should start by inventorying them.
- The repo constraints (from [AGENTS.md](../../AGENTS.md)) shape the plan. Tests are tiered (`make test-changed`, `test-quick`, `test-full`), and two small test files take about a minute. Generated files must not be hand-edited (`paper/tables/*`, `docs/provenance.md`, generated README/docs blocks). `make_tables.py` without `--check` rewrites tracked files. FULL benchmark stages run for hours to days and write into `benchmarks/results/`. Committed results are pre-audit, so `--check` exits 1 at HEAD. The security invariants cover TFP opt-in, a TTP dealer that is blind to inputs and weights, cryptographic PRGs only, rejection of insecure truncation, single-use bundles, pickle-free transport, and equal TFP/TTP online cost.
- Prior project notes record known constraints: fusefss benchmarks run out of memory at L=128 on a 15 GB host, and the historical 10-bit `fss` `inv_sqrt` was up to 31% wrong for `x < 2^-14` (since upgraded to 12-bit per-window `bior_scaled` on `main`). There are also open paper items (Fission shuffling analysis and bib TODOs).
- `.claude/` holds only `settings.local.json` (outputStyle) and a `worktrees/` directory. The repo has no committed hooks, custom agents or audit checklist yet.

## 1. Published evidence on LLM agents for code audit and vulnerability discovery (2024–2026)

### Takeaway
Agents now find real, previously unknown bugs. Every credible success, though, pairs the model with an execution-based oracle (crash, sanitizer, failing test, PoC) and human validation before anything is reported. Without that filter, false positives dominate. Signal-to-noise as low as ~1:50, unstable verdicts across runs, and degraded performance on large contexts are all documented. Logic and cross-file invariant bugs are the least validated category, and that category is exactly where an MPC library's risk sits.

### Cited Findings
**Successes (all with execution-based validation):**
- Google Big Sleep, a Project Zero and DeepMind collaboration that grew out of Naptime, found an exploitable stack buffer underflow in SQLite (`seriesBestIndex`, mishandled sentinel -1). OSS-Fuzz and SQLite's own infrastructure had missed it. The agent was seeded with recent commits and a previously patched bug so it could hunt for variants, and the team called the results "highly experimental." — [Project Zero blog](https://projectzero.google/2024/10/from-naptime-to-big-sleep.html); [SecurityWeek](https://www.securityweek.com/google-says-its-ai-found-sqlite-vulnerability-that-fuzzing-missed/)
- In 2025 Big Sleep reported its first 20 vulnerabilities (mainly FFmpeg and ImageMagick). Google said the AI found and reproduced each one, but human experts verify before reporting. For CVE-2025-6965 (SQLite, CVSS 7.2), Project Zero analysts reproduced and verified the finding. — [Computing](https://www.computing.co.uk/news/2025/security/big-sleep-finds-20-flaws-in-open-source-software); [The Hacker News](https://thehackernews.com/search/label/DeepMind?hl=tr_TR)
- At the DARPA AIxCC final in 2025, systems found 54 of 63 synthetic vulnerabilities and patched 43 (86% found, 68% patched, up from 37% and 25% at the 2024 semifinal). They also found 18 real, non-planted vulnerabilities and submitted 11 viable patches. Team Atlanta won. — [DARPA](https://www.darpa.mil/news/2025/aixcc-results). MeriTalk reports 77% and 61% because it used an earlier denominator of 70 — [MeriTalk](https://www.meritalk.com/?p=200433)
- Anthropic reports that Claude Opus 4.6 found and validated more than 500 high-severity vulnerabilities in open-source projects (e.g. Ghostscript, OpenSC, CGIF). The harness was minimal: standard tools such as debuggers, fuzzers and Python, with no special instructions. The work focused on memory corruption "because it is easier to validate" with crashes and sanitizers. Claude critiqued, de-duplicated and re-prioritised the crashes. Anthropic researchers, and later external researchers, validated each bug and hand-wrote patches, and the process was "tuned to minimize false positives." — [Anthropic research: zero-days](https://www.anthropic.com/research/zero-days)
- The bugs Anthropic found show three useful patterns. (a) **Git-history variant reasoning:** in Ghostscript, Claude found a bounds-check commit and inferred that a sibling call path lacked the same check. (b) **Grep for risky patterns:** in OpenSC, chained `strcat` led to an overflow in a path fuzzers rarely reach. (c) **Algorithm-level assumptions:** in CGIF, Claude broke the assumption that LZW output is never larger than its input, which "even full branch coverage might miss." Anthropic's own caveats are that validation relied heavily on humans and scales with volume, and that logic errors were tested less thoroughly. — [Anthropic research: zero-days](https://www.anthropic.com/research/zero-days)
- OpenAI's Aardvark (GPT-5, private beta from 30 Oct 2025) first builds a threat model of the repo, then scans, then tries to trigger each suspected flaw in a sandbox, and has Codex draft patches for human review. It is credited with at least 10 CVEs in OSS. — [OpenAI](https://openai.com/index/introducing-aardvark); [The Hacker News](https://thehackernews.com/2025/10/openai-unveils-aardvark-gpt-5-agent.html). One source says it was renamed Codex Security in March 2026, but I could not confirm this from a second source.

**Failure modes:**
- Sean Heelan ran o3 100 times on ksmbd. On a ~27k-token context it found the known UAF in 8 runs, missed it in 66 and gave a false positive in 28. On ~100k tokens (the full command handlers, ~12k LoC) it found the known bug in only 1 of 100 runs. That same set surfaced a novel UAF (CVE-2025-37899) with a signal-to-noise ratio he estimates at "~1:50." The 100 runs cost about $116. His advice: treat the model like a fuzzer, sampling from a distribution; keep problems under ~10k LoC; build a verification mechanism, because high FP rates can hide the real findings. — [Sean Heelan](https://sean.heelan.io/2025/05/22/how-i-used-o3-to-find-cve-2025-37899-a-remote-zeroday-vulnerability-in-the-linux-kernels-smb-implementation/)
- SecLLMHolmes (Ullah et al., IEEE S&P 2024) tested 8 LLMs on 228 scenarios. All had high FP rates and flagged patched code as still vulnerable. Answers changed across runs, and correct verdicts often came with wrong reasoning. Renaming variables or functions flipped answers in 26% (PaLM2) and 17% (GPT-4) of cases, and the models failed on real-world projects. These are 2023-era models. — [arXiv 2312.12575](https://arxiv.org/html/2312.12575v3)
- PrimeVul (Ding et al., ICSE 2025) found that earlier benchmarks overstated detection ability through leakage and duplication (up to 18.9% test/train leakage). StarCoder2 fell from 68.26% F1 on BigVul to 3.09% on PrimeVul, and GPT-3.5/4 were "akin to random guessing" in the strictest pairwise setting, which asks the model to tell a vulnerable function from its fixed version. — [arXiv 2403.18624](https://arxiv.org/html/2403.18624v2)
- Unvalidated LLM reports harm maintainers. curl saw slop reports rise to about 8x the usual rate by July 2025 — [The Register](https://www.theregister.com/2025/07/15/curl_creator_mulls_nixing_bug/) — and ended its HackerOne bounty at the end of January 2026 — [BleepingComputer](https://bleepingcomputer.com/news/security/curl-ending-bug-bounty-program-after-flood-of-ai-slop-reports/)
- Anthropic's own best-practices docs warn: "A reviewer that's asked to find problems will always find *something*. If you fix every finding, you end up with extra abstraction layers and tests for cases that can't happen." — [Claude Code best practices](https://code.claude.com/docs/en/best-practices)

**Crypto and protocol review:**
- CryptoScope (arXiv 2508.11599) reports 9 previously unknown cryptographic flaws across 20 OSS crypto codebases: ECDSA range checks, RSA padding, ECB misuse and weak KDFs. These are API-misuse bugs, not protocol-level flaws. — [arXiv 2508.11599](https://arxiv.org/pdf/2508.11599)
- RFCAudit checks implementations against their specification (RFCs). It found 47 functional bugs at 81.9% precision across six implementations, and 20 have been confirmed or fixed. — [arXiv 2506.00714](https://arxiv.org/html/2506.00714v2)
- AISLE claims its AI found 12 OpenSSL zero-days in 2025. This is the vendor's own account, and its numbers are internally inconsistent, so it is unverified. — [LessWrong](https://www.lesswrong.com/posts/7aJwgbMEiKq5egQbd/ai-found-12-of-12-openssl-zero-days-while-curl-cancelled-its)

### Inferences
- Most of PriX's real risk is not memory corruption, which is what sanitizers catch. It is semantic: leakage through shares, a dealer that sees plaintext, biased or reused randomness, insecure truncation sneaking back in, TFP silently enabled, online cost differing between TFP and TTP, and silently wrong LUT outputs outside their domain. That is the category the evidence says LLMs validate worst. The fix is to manufacture oracles: property tests (reconstruction equals plaintext within tolerance), statistical tests on share and transcript distributions, instrumented "what did the dealer receive" assertions, and round/byte counters. Then agent findings can be confirmed by execution rather than by argument.
- The "spec-anchored" approach of RFCAudit, and Aardvark's threat-model-first step, map directly onto PriX. `docs/security.md`, the AGENTS.md invariants and the paper's protocol descriptions serve as the spec. Each agent sweep should be told to check code against a named invariant, not to "find bugs."
- Heelan's context-size result argues for partitioning PriX into units of ≤ ~5–10k LoC per agent pass, and for running several independent samples per unit, unioning the candidates and then filtering.
- The two seeding techniques that worked for Big Sleep and Anthropic both apply here. Recent security fixes in PriX's git history (e.g. the commits that removed insecure truncation, SplitMix64 and the `_paper` presets) are seeds for variant analysis: "find other call paths with the same flaw."

### Gaps
- I found no published, independently evaluated study of LLM agents auditing MPC or secret-sharing protocol implementations specifically.
- I found no FP-rate study for Claude Code's `/security-review` or `/code-review`.
- The independent confirmation of Anthropic's 500+ figure is limited. Coverage notes the validation process lacks comprehensive public documentation — [SC World](https://scworld.com/news/anthropic-latest-claude-model-finds-more-than-500-vulnerabilities).
- I did not fetch Trail of Bits or NCC audit-process guides directly, because the search returned only third-party catalog pages for the trailofbits/skills Claude Code plugin — [pentestreports listing](https://pentestreports.com/tool/skills). This is unverified, so check the official repo before relying on it.

## 2. Structuring the audit: invariants first, partitioning, ledger, verification

### Takeaway
Structure it the way Aardvark and Anthropic structured their pipelines. Write the threat model first, then sweep by area against explicit invariant checklists. Have the agent attempt validation by execution, run a separate refutation pass and a human triage. Every confirmed bug gets a failing regression test before the fix. Keep a single findings ledger so duplicates and false positives are visible.

### Cited Findings
- Aardvark's pipeline is threat model, then commit/code scan, then sandbox validation, then patch, then human review. — [OpenAI](https://openai.com/index/introducing-aardvark)
- Anthropic's pipeline adds a de-duplicate and re-prioritise step by the model, then human validation, then human-written patches. — [Anthropic research](https://www.anthropic.com/research/zero-days)
- Heelan recommends a verification mechanism to filter output and treating runs as samples. — [Sean Heelan](https://sean.heelan.io/2025/05/22/how-i-used-o3-to-find-cve-2025-37899-a-remote-zeroday-vulnerability-in-the-linux-kernels-smb-implementation/)
- The Claude Code docs recommend scoped prompts ("look at token refresh in src/auth/, write a failing test that reproduces it, then fix it"), writing a spec or plan first, and starting a fresh session to execute it. They also recommend reviewing against the spec with "report gaps that affect correctness and skip style." — [Best practices](https://code.claude.com/docs/en/best-practices)
- `/code-review` reviews the diff "in a fresh subagent that never saw your conversation. It isn't swayed by the reasoning that produced the code." — [Best practices](https://code.claude.com/docs/en/best-practices); [code-review-local](https://code.claude.com/docs/en/code-review-local)
- SecLLMHolmes found unstable verdicts, so a single run is not evidence in either direction. — [arXiv 2312.12575](https://arxiv.org/html/2312.12575v3)

### Inferences
These are the recommended structures for PriX.
- **Phase-0 artifacts (human-authored, agent-drafted):** `audit/THREAT_MODEL.md`, a condensation of `docs/security.md` plus the AGENTS.md invariants, numbered (INV-1 … INV-n). `audit/SCOPE.md` covers modules, LOC, owners and priority. `audit/CHECKLISTS/<area>.md` lists concrete questions per area.
- **Findings ledger `audit/FINDINGS.md`** (or GitHub issues with a label). One row per finding: ID, area, concern (security, correctness, perf or cleanup), invariant violated, severity, confidence, `file:line` evidence, reproduction (test name or command), status (candidate → reproduced → confirmed / refuted / won't-fix → fixed), finder (which agent run), refuter and fix commit. Require the status to reach "reproduced" before a human spends review time on it. This is the AIxCC/Anthropic "validate before reporting" rule applied internally.
- **Partitioning by module × concern.** Roughly: (A) randomness and the session layer: `random.py`, `csrc/aes_prng.c`, `__init__.py` PRG agreement, `security_profile()`. (B) dealer and provider: `provider/*`, `dealer.py`, `preprocessing.py`, `evaluator.py` (Fission). (C) transport: `communicator/*`, TLS/HMAC, `wire.py`, `launcher.py`. (D) arithmetic and binary protocols: `array.py`, `protocols.py`, `circuit.py`, `tensor_ops.py`, `onehot_cmp.py`. (E) FSS: `fss/*`. (F) approximations, LUTs and config: `approximations/*`, `luts.py`, `config/*`, `encoder.py`. (G) HE: `he/*`. (H) nn, training and the rest: `nn/*`, `optim`, `autograd.py`, `gradients.py`, `pipeline.py`, `sharding.py`. (I) benchmarks and provenance: `benchmarks/provenance.py`, `make_tables.py`, drivers. (J) tests and CI: `tests/run_tiers.py`, workflows. Each unit is ≤ ~5k LoC, which fits Heelan's context guidance.
- **Verification protocol.** (1) The finder agent must produce a failing test or script (under `tests/` or `audit/repro/`) or mark the finding "unreproduced." (2) An independent refuter, a fresh subagent with no access to the finder's reasoning and given only the claim and the code, tries to show it is a false positive (e.g. the input is not reachable, or an upstream check exists). (3) A human triages only items that survive both. (4) The fix follows test-first: the commit with the failing test lands before or with the fix, and the fix runs `make test-changed`, plus `make test-full` for anything touching security files.
- **Run each security sweep 2–3 times with varied prompts.** Union the candidates and dedupe them in the ledger, because of the run-to-run variance.

### Gaps
- I have no empirical data on the optimal number of samples or refuter passes. Treat 2–3 as a heuristic, not a sourced figure.

## 3. Division of labour: what the human must own vs what the agent does

### Takeaway
The human owns everything whose correctness is an argument rather than an observation: the threat model, protocol security proofs and simulation arguments, whether a leakage is acceptable under semi-honest with a non-colluding dealer, paper claims and numbers, and which performance work matters. The agent owns breadth and mechanics: sweeps, grep and variant analysis, tool runs, test and repro generation, refactors, benchmark scripting and keeping the ledger. The agent is also allowed to draft arguments for the human to check.

### Cited Findings
- In every major program, humans validated findings before disclosure: Big Sleep ("human experts verify"), Anthropic (researchers validated each bug and hand-wrote patches) and Aardvark (patches for human review). — [Computing](https://www.computing.co.uk/news/2025/security/big-sleep-finds-20-flaws-in-open-source-software); [Anthropic](https://www.anthropic.com/research/zero-days); [OpenAI](https://openai.com/index/introducing-aardvark)
- Correct LLM verdicts often had incorrect reasoning, so model-written security arguments cannot be accepted on trust. — [arXiv 2312.12575](https://arxiv.org/html/2312.12575v3)
- Heelan: "experts are not being replaced; the tools can make them significantly more efficient." — [Sean Heelan](https://sean.heelan.io/2025/05/22/how-i-used-o3-to-find-cve-2025-37899-a-remote-zeroday-vulnerability-in-the-linux-kernels-smb-implementation/)
- Claude Code distinguishes non-deterministic guidance (CLAUDE.md, prompts, skills) from deterministic enforcement (hooks, deny rules, sandbox, CI). "If something has to happen every time, make it a hook, a deny rule, or a managed setting." — [Best practices](https://code.claude.com/docs/en/best-practices)

### Inferences
**The human owns:**
- The final threat model text and severity rubric.
- Sign-off on each protocol's security argument: SIGMA/DCF comparisons, EGK/exact truncation, Wave LUTs, masked-weight correlations for the TTP dealer, Fission evaluator leakage (already an open paper item), RSS3 and `malicious_audit` wording.
- Any change to `docs/security.md` or to the security invariants.
- Paper claims, and the decision to regenerate results.
- Approval to launch FULL study stages, which take hours to days and write into `benchmarks/results/`.
- Which performance targets matter for the paper (e.g. FSS compile time and the fusefss OOM).
- Accept/reject on every "confirmed" finding.

**The agent owns:**
- LOC/complexity inventory and dead-code detection.
- Grep sweeps for anti-patterns: `np.random` or non-crypto RNGs, `pickle`, `fork`, `==` on secrets, Python loops over elements, `simulated_dealer` defaults, environment variables that weaken security, broad `except`.
- Variant analysis seeded from past security commits.
- Writing property, statistical and regression tests.
- Running ruff, `make test-quick` and SMOKE studies.
- Profiling scripts and XLA HLO dumps.
- Mechanical cleanup through `/simplify`.
- Keeping docs consistent with config keys.
- Drafting the ledger rows.

**Shared:** the agent drafts a proof sketch or leakage analysis for a protocol, and the human checks it line by line against the paper. The agent then turns each assumption in the sketch into an executable assertion where possible.

### Gaps
- No source quantifies how reliable LLMs are at checking MPC simulation proofs. Treat agent proof review as an unvalidated aid.

## 4. Concrete Claude Code mechanics (documented features)

### Takeaway
Use subagents with restricted tools for read-only sweeps and refutation, and `claude --worktree` or `isolation: worktree` for parallel fixes. Use `/code-review` and `/security-review` (customisable) on each fix diff. Use hooks for the rules that must never be broken: generated-file protection, lint, tests before stopping. Use persistent subagent project state or project notes for cross-session audit context, and background tasks, `/loop` or desktop scheduled tasks for long local runs.

### Cited Findings
- **Worktrees:** `claude --worktree <name>` starts an isolated parallel session on its own branch — [Common workflows](https://code.claude.com/docs/en/common-workflows); [Worktrees](https://code.claude.com/docs/en/worktrees). Subagent frontmatter `isolation: worktree` runs a subagent in a temporary worktree, which is removed automatically if it made no changes — [Subagents](https://code.claude.com/docs/en/sub-agents)
- **Custom subagents:** Markdown files in `.claude/agents/` with frontmatter `name`, `description`, `tools`, `disallowedTools`, `model`, `isolation`, `permissionMode`, `maxTurns`, `skills`, `hooks`, `background` and `effort`. Read-only reviewers use `tools: Read, Grep, Glob`, `disallowedTools: Write, Edit` or `permissionMode: plan`. Bash is not read-only by default. — [Subagents](https://code.claude.com/docs/en/sub-agents)
- **Persistent subagent state:** `.claude/agent-memory/<name>/` stores project-scoped subagent state across sessions (first 200 lines or 25 KB injected at startup) — [Subagents](https://code.claude.com/docs/en/sub-agents)
- **Hooks:** events include `PreToolUse`, `PostToolUse`, `Stop`, `SubagentStop`, `SessionStart`, `WorktreeCreate` and `TaskCompleted`. Exit code 2 blocks the action and feeds stderr to Claude; exit 1 does not block. The matcher `"Edit|Write"` matches exact tool names. A `PostToolUse` block cannot undo an edit. — [Hooks](https://code.claude.com/docs/en/hooks)
- **Stop hook:** it runs when Claude tries to end its turn, and exit 2 sends Claude back to work. After 8 consecutive blocks the harness overrides (cap: `CLAUDE_CODE_STOP_HOOK_BLOCK_CAP`). Use `onFailure: "block"` for fail-closed hooks. `prompt`/`agent` hooks are not deterministic. — [Best practices](https://code.claude.com/docs/en/best-practices)
- **Deny rules** apply in every permission mode, including auto and bypassPermissions. A `WebFetch` deny does not stop `curl` unless the sandbox is on. "Keep the enforced set small." — [Best practices](https://code.claude.com/docs/en/best-practices)
- **`/security-review`:** it can be customised by copying `security-review.md` into `.claude/commands/`. The GitHub Action accepts `custom-security-scan-instructions` and `false-positive-filtering-instructions` files, and it is not hardened against prompt injection, so use it only on trusted PRs. — [anthropics/claude-code-security-review](https://github.com/anthropics/claude-code-security-review); [Support article](https://support.claude.com/en/articles/11932705)
- **Scheduling:** cloud routines, desktop scheduled tasks (local files), GitHub Actions and `/loop` (current session). Headless `claude -p` for scripts and fan-out. `claude --continue` and `--resume`. Plan mode via `--permission-mode plan`. — [Common workflows](https://code.claude.com/docs/en/common-workflows)
- **CLAUDE.md:** keep it short and list only what Claude cannot infer. Put long procedures in skills, which load on demand. — [Best practices](https://code.claude.com/docs/en/best-practices)

### Inferences
This is a suggested setup for PriX. It is a proposal only; nothing has been created.
- **Hooks in `.claude/settings.json`:**
  - A `PreToolUse` hook on `Edit|Write` that exits 2 for `paper/tables/*` and `docs/provenance.md`. Edits inside generated blocks need a content check, because the hook sees `tool_input`.
  - A `PreToolUse` Bash hook that blocks `benchmarks/make_tables.py` without `--check`/`--no-docs`, blocks non-SMOKE `run_studies.sh`, and blocks forced `PRIX_START_METHOD=fork`.
  - A `PostToolUse` hook that runs `ruff format` and `ruff check --fix` on the edited `.py` file.
  - A `Stop` hook running `make lint` (fast). Do not put `make test-changed` in a Stop hook: it takes minutes, and the 8-block cap would bite. Run it on demand or in a fix-agent's checklist, and let CI enforce it.
- **Custom agents in `.claude/agents/`:**
  - `invariant-auditor` (read-only, project-scoped subagent state, given `audit/THREAT_MODEL.md`).
  - `refuter` (read-only, told to disprove one finding).
  - `repro-writer` (`isolation: worktree`, may write only `tests/` and `audit/repro/`).
  - `fixer` (`isolation: worktree`, must cite the ledger ID and run `make test-changed`).
  - `perf-profiler` (may run SMOKE studies only).
- **`/security-review` customisation:** copy `security-review.md` into `.claude/commands/` and append the PriX threat model and invariants. Also list false-positive filters, for example "TFP leaks are by design when `simulated_dealer` is opted in" and "RSS3 is not claimed malicious-secure."
- **Audit state:** keep the ledger in the repo (`audit/FINDINGS.md`), not in session scratch state. Keep persistent notes only for durable "how to" constraints (e.g. OOM limits, slow test files).
- **Long runs:** use background Bash tasks or a desktop scheduled task for `make test-full` and SMOKE studies. FULL studies need the human's go-ahead and are scheduled on the dedicated benchmark host.
- **Parallel fixes:** one worktree per ledger ID. Merge only after `/code-review` and, for security areas, `/security-review` on that branch's diff, plus `make test-changed`.
- **Cost of tests:** party processes and XLA compilation make each test file slow, so set `JAX_COMPILATION_CACHE_DIR` in the hook and agent environment. Tell parallel agents to use distinct cache directories or a shared read-mostly cache, and to keep `JAX_PLATFORMS=cpu`.

### Gaps
- I did not verify the exact current flags of the `/code-review` skill against its doc page. The local skill listing in this session shows effort levels plus `--fix`, `--comment` and `--max-findings`.
- I did not confirm whether a hook can reliably detect edits inside `<!-- generated -->` blocks, as opposed to whole files. This needs a small prototype.

## 5. Phased plan sized to PriX (~37k LoC library, ~16k tests, ~16k benchmarks)

### Takeaway
For one human working part-time with agents, a realistic plan is five phases over about four to six weeks. Phase 0 sets up the threat model, oracles and tooling (days 1–3). Phase 1 is breadth sweeps by agents with human triage (week 1–2). Phase 2 is a deep dive on the security core, with the human leading the protocol review (week 2–4). Phase 3 covers performance and kernels (week 3–5, overlapping). Phase 4 covers cleanup and architecture, regenerates the results and closes out (week 5–6). This sizing is an inference, not sourced.

### Cited Findings
- Problems under ~10k LoC fit in one model context; performance degrades as context grows. — [Sean Heelan](https://sean.heelan.io/2025/05/22/how-i-used-o3-to-find-cve-2025-37899-a-remote-zeroday-vulnerability-in-the-linux-kernels-smb-implementation/)
- Seeding with commit history and past fixes surfaces variants. — [Project Zero](https://projectzero.google/2024/10/from-naptime-to-big-sleep.html); [Anthropic](https://www.anthropic.com/research/zero-days)

### Inferences
**Phase 0, setup (human 1 day, agent 1–2 days):**
- The agent drafts `audit/THREAT_MODEL.md` from `docs/security.md` and AGENTS.md, and the human edits and approves it.
- The agent builds `SCOPE.md` with the LOC table above, plus per-file churn (`git log --numstat`) and test coverage per module. Running coverage requires a one-off `pytest --cov` run in the background.
- The agent proposes `CHECKLISTS/` per area and the human prunes them.
- Install the hooks and agents described in Q4.
- Build oracle harnesses:
  - (a) a "dealer view" recorder asserting the TTP dealer never receives plaintext inputs or weights;
  - (b) transcript statistical tests, e.g. that shares are uniform and that two different secrets give indistinguishable views, extending `prix/security.py`'s transcript audit;
  - (c) rounds and bytes counters compared between TFP and TTP for every mode (a regression already exists, so extend it to all presets and ops);
  - (d) range sweeps per LUT mode against the domains in `docs/modes_and_configuration.md`;
  - (e) a negative test matrix asserting that every rejected setting (insecure truncation, SplitMix64, AES without AES-NI, TFP without opt-in, reused offline bundles, pickle on the wire, TLS rank binding for the dealer) actually raises.

**Phase 1, breadth (agent-heavy):**
- One read-only `invariant-auditor` pass per area A–J. Run it 2–3 times for A–E, the security core.
- Run `/security-review` with the PriX instructions over A–C and `/code-review` over D–H.
- Do variant analysis seeded with the git history of security-relevant commits.
- Run tool sweeps: ruff, Bandit or semgrep for Python, compiler warnings and ASan/UBSan on `csrc/aes_prng.c` with a small fuzz harness. The C library is the one area where the memory-safety evidence from Q1 applies directly.
- The human triages only rows the repro-writer and refuter have pushed to "reproduced."

**Phase 2, deep security (human-led):**
- Per protocol family (SIGMA, Wave, CrypTFlow/curl, SHAFT, fss/fusefss, HE linear, Fission evaluator), the human walks the paper's protocol against the code. The agent supplies call graphs, which randomness each party sees, and message schedules extracted from instrumented runs.
- Confirmed issues get a failing test first, then a fix in a worktree.
- Check the paper's security wording ("semi-honest, non-colluding dealer"; the Fission attack item).

**Phase 3, performance and kernels:**
- The agent inventories accelerator-specific code (the Pallas/FFI/custom_call matches), profiles with `prix/profiling.py` and XLA dumps on SMOKE inputs, and checks for Python loops over elements, host-device transfers, recompilation (jit cache misses) and memory blowups. Fusefss OOM at L=128 is a known case.
- Every perf change must keep TFP/TTP online cost equality and numerics within tolerance.
- The human decides which wins matter for the paper, and FULL reruns are scheduled only with the human's approval.

**Phase 4, cleanup, architecture and close-out:**
- Run `/simplify` per module for dead code, duplicated protocol plumbing and config-key or docs drift (every key documented, every preset sets `encoder.wavelet_method`).
- Run `make test-full`.
- Regenerate results on the target machine, then `make tables` and `--check`, which is currently failing because results are pre-audit.
- Write a final audit report with a FINDINGS summary.

**Rough per-phase effort:** agents handle well over half of the reading in Phase 1, while human time concentrates in Phase 0 sign-off, Phase 1 triage and Phase 2. I found no source to calibrate exact numbers.

### Gaps
- I did not measure test coverage or per-module churn; those should feed prioritisation.
- I did not measure the wall-clock of `make test-full` on this machine. It is needed to plan background runs.

## 6. Architect's view: what else to look for

### Takeaway
Beyond bugs, an architect's audit of PriX should examine five things. Whether security invariants are enforced at one choke point or scattered. Whether the provider interface and record/replay make adding a protocol safe by construction. Whether config presets have become an untyped API surface. Whether test-suite latency is limiting how often invariants get exercised. Whether results provenance is enforced mechanically.

### Cited Findings
- AGENTS.md states that a new provider method must work under record/replay and under TTP. A new preset needs `_PRESET_FILES`, a YAML file and entries in the `TestPresetLists` mode lists. Presets hold only method keys, enforced by a method-to-keys table. Ranges are not checked at run time. — [AGENTS.md](../../AGENTS.md)
- "Enforce the rules that can't have exceptions" through deterministic mechanisms rather than instructions. The same principle applies to library design. — [Best practices](https://code.claude.com/docs/en/best-practices)

### Inferences
- **Invariant choke points:** check whether insecure-setting rejection, PRG validation and the TFP opt-in are validated once (in `prix.init` or the config loader) and are impossible to bypass. Look at `set_mode` mid-session, environment-variable overrides, direct `Array` construction, `prix.run` versus manual `init`, and the distributed and TCP launch paths. Scattered checks are design debt and a likely source of bypass bugs.
- **Protocol extensibility:** adding a protocol currently means touching the provider, dealer/preprocessing interception, config, the presets list, the method-to-keys table, docs and tests. Assess whether a protocol registry or interface could make "works under TTP + record/replay + equal online cost" a generic conformance test that every protocol must pass automatically.
- **Config as API:** YAML deep-merge with method-specific keys is effectively an untyped API. Consider a schema (dataclasses or pydantic-like validation) that rejects unknown and missing keys at load time. Consider also optional runtime range checks in debug mode, given the documented silent wrong values outside LUT domains (e.g. the historical 10-bit `fss` `inv_sqrt` case).
- **API boundaries:** check the top-level `__init__.py` (793 lines, handling session lifecycle, PRG agreement and profiles) and `launcher.py` (1119 lines). Both mix concerns and are candidates to split, for testability and to shrink the security-critical surface.
- **Test infrastructure speed:** each file spawns parties and compiles XLA, so about a minute for two files. Investigate a shared persistent compilation cache in CI, a single-process "simulated parties" fast path for pure-numerics tests (with security tests kept multiprocess), and grouping tests to reuse spawned sessions. Faster tests directly increase how many agent fix-and-verify iterations are affordable.
- **Benchmarks and provenance:** the committed results are pre-audit and `--check` fails at HEAD, so the paper currently cannot be regenerated in strict mode. Treat that as a top-priority release blocker and a key human decision.
- **Duplication between `benchmarks/` (15.8k LoC, as large as the test suite) and the library:** look for drivers re-implementing configuration logic that should live in `benchmarks/variants_ablation.py` or `provenance.py`.

### Gaps
- These are design hypotheses from AGENTS.md and the LOC data. I did not read the code paths in depth, so each needs confirmation during Phase 1 and Phase 4.
