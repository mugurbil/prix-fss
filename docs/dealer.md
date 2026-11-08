# Dealers (online, offline, files, simulated)

MPC protocols in the *preprocessing model* split each computation into two phases:

- **Offline:** before any input exists, a dealer generates correlated randomness (Beaver triples,
  truncation and comparison masks, FSS keys) and gives each party only its own share.
- **Online:** the parties compute on their real inputs, consuming that randomness, without talking
  to the dealer.

PriX selects how correlated randomness is supplied through one setting, `cfg.mpc.dealer`
(`"online"` | `"offline"` | `"files"` | `"simulated"`):

| `mpc.dealer` | What it is | Use it for |
|---|---|---|
| **`"online"`** (default) | Separate dealer process (`OnlineDealerServer`, rank `world_size`, auto-started by `prix.run`) answering per-operation requests **during** the online phase | Interactive semi-honest execution with a non-colluding dealer when upfront bundle tracing is not needed |
| **`"offline"`** | Separate offline dealer process (`OfflineDealerServer`, rank `world_size`, configured via `dealer=prix.dealer.Job(trace, n)`) that pre-generates all `n` bundles upfront in the offline phase via `generate()` and serves party pulls (`receive_setup()`, `receive()`) over TCP/SHM | Measuring end-to-end offline generation + network delivery, or serving pre-generated bundles to parties without persistent shared storage |
| **`"files"`** | Parties replay pre-generated `.prixpre` bundles loaded from disk (`load()`, `iter_bundles()`), with **no dealer process** running | Separating offline generation (`generate` / `generate_to_dir`) from the online phase cleanly in deployments |
| **`"simulated"`** + opt-in | Simulated dealer (`SimulatedDealer`): the parties expand the same shared seeds locally, so each knows every share. Requires explicit opt-in (`mpc.simulated_dealer: True` or `PRIX_SIMULATED_DEALER=1`) and logs a loud warning | Cost benchmarks only (same online rounds, bytes and computation as a real dealer). **Not secure** |

With one party (`world_size=1`) the session silently uses `SimulatedDealer`. `prix.security_profile()`
reports which mode is active ([Security](security.md#prixsecurity_profile)).

> [!NOTE]
> Why `"offline"` (`OfflineDealerServer`) rather than `"stream"`? Even over a TCP connection, the
> offline network dealer generates every bundle upfront from `Job(trace, n)` via `generate()` before
> serving any request—so the dealer cost is strictly offline, and parties merely pull prepared
> bundles (`receive_setup` / `receive`) in order rather than streaming correlations generated on the
> fly.

In both `"offline"` and `"files"` modes, the parties only replay bundles: any randomness request
outside `prix.dealer.replay()` raises.

`prix.dealer` provides both local record/replay (`record()`, `replay()`, which splits a run into
offline and online parts on the running parties for timing—`record()` stores fresh randomness that
its own dry run never used) and real separate-dealer offline pipelines (`trace()`, `generate()`,
`generate_to_dir()`, `Job` / `OfflineDealerServer`).

## The four steps

```python
import numpy as np
import prix
import prix.dealer

prix.cfg.load_config(
    "default"
)  # prng / fss_prg "auto": AES-128 or ChaCha12 (see Security)


def make_model(): ...  # same architecture on every party (weights only on party 0)


# 1. Trace: the request sequence of one inference. It depends only on the architecture, the
#    shapes and the mode, never on values, so it is public and dummy inputs are fine.
def step_on_dummy_inputs():
    model = make_model()
    model.make_private(src=0)
    model.eval()
    return model(
        prix.array(np.zeros((1, 128, 768), np.float32), src=1)
    ).reconstruct()


# 3 + 4. Party r: bind the setup once, then one bundle per inference.
#        Run with prix.cfg.mpc.dealer = "files" (no dealer process).
def party():
    r = prix.comm.get().get_rank()
    model = make_model()
    model.make_private(src=0)
    model.eval()
    prix.dealer.bind_setup(prix.dealer.load(f"bundles/setup_party{r}.prixpre"))
    pre = prix.dealer.prepare(
        prix.dealer.load(f"bundles/party{r}_00000.prixpre")
    )
    x = prix.array(  # the shape is public; only party 1 holds the values
        client_input if r == 1 else None, src=1, size=(1, 128, 768)
    )
    with prix.dealer.replay(pre):  # online: no randomness is generated
        return model(x).reconstruct()


# prix.run spawns processes that re-import this file, so the calls go under a guard.
if __name__ == "__main__":
    tr = prix.dealer.trace(step_on_dummy_inputs, world_size=2)
    tr.save("bert.trace.json")

    # 2. Dealer: n inference bundles per party plus a one-time setup bundle per party.
    #    For large n, use prix.dealer.generate_to_dir(tr, "bundles/", n=100) to write
    #    directly to disk in O(1) memory, and prix.dealer.iter_bundles("bundles/", prefetch=True)
    #    on the parties to load and background-prefetch one bundle at a time.
    setup, bundles = prix.dealer.generate(tr, n=100)
    prix.dealer.write_bundles(
        setup, bundles, "bundles/"
    )  # setup_party{r}.prixpre, party{r}_{i:05d}.prixpre

    prix.cfg.mpc.dealer = "files"
    out = prix.run(party, world_size=2)
```

`prix.dealer.trace` runs the step under the simulated dealer (it only records the request
sequence), so never trace on real inputs.

Instead of files, `OfflineDealerServer` can deliver pre-generated bundles over PriX's TCP transport
(mutual TLS if configured):

```python
def party():
    model = make_model()
    model.make_private(src=0)
    model.eval()
    prix.dealer.bind_setup(prix.dealer.receive_setup())
    pre = prix.dealer.prepare(prix.dealer.receive())
    with prix.dealer.replay(pre):
        return model(prix.array(...)).reconstruct()


prix.run(party, world_size=2, dealer=prix.dealer.Job(tr, n=1))
```

Passing `dealer=prix.dealer.Job(...)` to `prix.run` sets `cfg.mpc.dealer = "offline"` for that run
automatically. Across machines, the dealer is the process with rank `world_size` (the same slot
used by the `"online"` dealer): run `prix.serve(rank=world_size, world_size=2,
dealer=prix.dealer.Job(tr, n=100), transport="tcp", peers=PEERS, tls=TLS, session=SESSION)` on the
dealer machine, and set `prix.cfg.mpc.dealer = "offline"` on the parties before `prix.init(...)`
(peers list: parties, then the dealer, then any Fission evaluators; multi-host runs need the shared
`session` secret, and with TLS the dealer needs its own `prix-rank-{world_size}` certificate, see
[Transports](transports.md)). The dealer exits when party 0 shuts down; it is not contacted during
the online phase.

## Static weights

In the FSS presets, a layer with secret-shared static weights $[W]$ uses linear triples
$([a], [a W])$, so only $x - a$ is opened online. A dealer cannot compute $aW$ without $W$, and it
must never see the model. PriX therefore uses **masked weights**:

1. **Setup (once per model):** the dealer sends shares of a random mask $[b]$ for every weight.
   The parties open $\delta = W - b$ (`bind_setup`). Because $b$ is uniform, $\delta$ reveals nothing.
2. **Per inference:** the dealer sends $([a], [a b])$.
3. **Before the online phase:** each party computes $[a W] = [a b] + [a]\,\delta$ locally (`prepare`).

The online phase is unchanged. The `"online"` dealer uses the same protocol; before PriX 0.3.0 it
sent the plaintext weights to the dealer process. The one-time opening of $W - b$ is a setup cost
of every real dealer (`"online"`, `"offline"`, or `"files"`) that the simulated dealer does not
have, e.g. 8 KB for a 64×16 embedding. The weights may be owned by either party (`.make_private(src=0)`
or `.make_private(src=1)`; HE linear layers (`mpc.he_linear: True`) require `src=1`). If the
weights change (training), re-share the model (`make_private`) and run a new setup: reusing a mask
for new weights would reveal the update.

## Checks

Replay is strict. A bundle must be for this party's rank, the session's number of parties, and
the same configuration as the dealer's (`prix.dealer.config_hash()`: mode, precision, the
*resolved* PRG tags such as `aes128-ni` or `chacha12`, ...). Every request must match the trace's
method and shapes in order. Errors name the first mismatching request.

Bundles are single use:

- Every inference bundle carries a random `bundle_id` shared by all parties' bundles; `replay()`
  checks with one message exchange (not counted in the communication statistics) that every party
  replays the same id. Time the online phase inside the `with` block.
- Bundles loaded with `prix.dealer.load` / `loads` are recorded in a persistent
  consumed-bundle ledger (`$PRIX_BUNDLE_LEDGER`, default `~/.cache/prix/consumed_bundles`), so a
  bundle file cannot be replayed twice, even across processes.
- Bundle metadata records `bundle_id`, `prng`, `fss_prg` and `seed_bits`.

## Costs

`benchmarks/benchmark_dealer.py` measures, per mode and block: dealer generation time, bytes
shipped per party, the seed-compressed size a dealer could send instead, the one-time setup,
transfer under emulated LAN/WAN, load and conversion time, and the online phase.

> [!NOTE]
> These numbers have not yet been regenerated with the current code.

<!-- generated:dealer:begin -->
| Mode · block | Dealer gen. | Shipped / party | Seed-compressed (λ=128) | Setup / model | Receive | Prepare | Online | Rounds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default · bert_base | 41.43 s | 1066 MB | 984 MB | 57 MB | 5.62 s | 0.00 s | 10.78 s | 72.0 |
| default · gpt2_64 | 16.07 s | 420 MB | 386 MB | 57 MB | 1.33 s | 0.00 s | 3.80 s | 70.0 |
| sigma · bert_base | 103.87 s | 2235 MB | 2144 MB | 57 MB | 8.18 s | 0.00 s | 22.78 s | 86.0 |
| sigma · gpt2_64 | 35.31 s | 889 MB | 852 MB | 57 MB | 2.48 s | 0.00 s | 9.34 s | 84.0 |
| wave · bert_base | 39.24 s | 979 MB | 913 MB | 57 MB | 2.94 s | 0.00 s | 21.39 s | 64.0 |
| wave · gpt2_64 | 13.04 s | 340 MB | 314 MB | 57 MB | 1.62 s | 0.00 s | 18.21 s | 62.0 |
| curl · bert_base | 7.38 s | 592 MB | 536 MB | 57 MB | 1.84 s | 0.00 s | 1.02 s | 139.0 |
| curl · gpt2_64 | 2.62 s | 237 MB | 213 MB | 57 MB | 0.77 s | 0.00 s | 0.65 s | 138.0 |
| shaft · bert_base | 7.32 s | 760 MB | 760 MB | 57 MB | 2.08 s | 0.00 s | 1.14 s | 100.0 |
| shaft · gpt2_64 | 2.40 s | 340 MB | 340 MB | 57 MB | 1.02 s | 0.00 s | 0.74 s | 100.0 |
| crypten · bert_base | 14.33 s | 557 MB | 555 MB | 57 MB | 1.67 s | 0.00 s | 1.08 s | 199.0 |
| crypten · gpt2_64 | 8.97 s | 251 MB | 251 MB | 57 MB | 1.35 s | 0.00 s | 1.02 s | 198.0 |

2 parties, one block per inference, CPU (`linux-workstation`), cryptographic PRNGs (SipHash-2-4, ChaCha12), medians of 3 inferences, commit `9623656`. Receive and online times are on loopback.
- default/bert_base: with SplitMix64 (not secure) generation takes 2.79 s instead of 41.43 s.
- default/bert_base over emulated LAN: receiving one bundle takes 12.3 s, the online phase 9.2 s.
- default/bert_base over emulated WAN: receiving one bundle takes 89.9 s, the online phase 16.2 s.
- default/gpt2_64: with SplitMix64 (not secure) generation takes 0.87 s instead of 16.07 s.
- sigma/bert_base: with SplitMix64 (not secure) generation takes 4.23 s instead of 103.87 s.
- sigma/gpt2_64: with SplitMix64 (not secure) generation takes 1.81 s instead of 35.31 s.
- wave/bert_base: with SplitMix64 (not secure) generation takes 1.87 s instead of 39.24 s.
- wave/gpt2_64: with SplitMix64 (not secure) generation takes 0.99 s instead of 13.04 s.
- curl/bert_base: with SplitMix64 (not secure) generation takes 0.83 s instead of 7.38 s.
- curl/gpt2_64: with SplitMix64 (not secure) generation takes 0.43 s instead of 2.62 s.
- shaft/bert_base: with SplitMix64 (not secure) generation takes 0.96 s instead of 7.32 s.
- shaft/gpt2_64: with SplitMix64 (not secure) generation takes 0.43 s instead of 2.40 s.
- crypten/bert_base: with SplitMix64 (not secure) generation takes 1.63 s instead of 14.33 s.
- crypten/gpt2_64: with SplitMix64 (not secure) generation takes 2.07 s instead of 8.97 s.
<!-- generated:dealer:end -->

Bundles currently carry each party's **expanded** material. A dealer can instead send some of it
as PRG seeds (CrypTen's TTP does this for every party but one); PriX reports that compressed size
next to the shipped size, and implementing it is a bandwidth optimization with no effect on
security.

## Security

- The dealer is a **semi-honest third party that must not collude** with any party. It sees the
  trace (shapes) and generates every share; it never sees inputs, outputs or weights.
- **Cryptographic PRGs are required.** The dealer expands party material from seeds. With a
  non-cryptographic PRG (SplitMix64), a party could recover the seeds from its own material and
  compute the other parties' shares. `generate` therefore refuses unless `mpc.prng` and
  `mpc.fss_prg` resolve to a cryptographic PRG: the default `auto` (AES-128 with AES-NI on CPU,
  otherwise ChaCha12), or an explicit `aes128-ni`, `chacha8/12/20` or (stream PRG) `siphash24`.
  There is no opt-out.
  All dealer seeds are 128 bits of OS entropy.
- Bundles are single use (bundle ids plus the persistent ledger above) and must be kept secret like
  keys. Files are not encrypted; protect them in transit (the TCP transport with mutual TLS does)
  and at rest.
- Input sharing, Fission evaluator round trips, and protocol randomness such as `prix.rand` stay
  online, as in the simulated setting.
