# Transports, Multi-Terminal, and Multi-Host Deployment

PriX parties exchange messages through a **transport**. Pick one based on what you are doing:

| Transport | Use it for | How |
|---|---|---|
| `"tcp"` (default for `prix.run`) | Everything: single-host runs and benchmarks, multi-terminal testing, and real multi-host LAN/WAN deployments | `prix.run(fn, world_size=2)` or `prix.init(..., transport="tcp", peers=[...])` |
| `"shm"` | Single-host simulation through shared memory | `prix.run(..., transport="shm")` |

> [!NOTE]
> `"shm"` passes openings through shared memory between processes on one machine. That is a
> simulation shortcut, not how MPC is deployed, so `"tcp"` is the default. Above 16 MiB per
> opening it falls back to pickled queues.

---

## The Peer-to-Peer TCP Transport

- **Direct connections.** Every pair of processes (MPC parties, the dealer process if
  `mpc.dealer in ("online", "offline")`, and Fission evaluators) shares one TCP connection. There is
  no coordinator in the data path.
- **No pickle.** Messages use a small binary format that only carries plain data (numbers,
  strings, lists, dicts, and numeric arrays), so a malicious peer cannot make the receiver run
  code.
- **No deadlocks on large messages.** Sockets are non-blocking, and every wait keeps flushing
  queued outgoing data, so two parties can send each other large tensors at the same time.
- **Session authentication.** Every connection runs a mutual HMAC-SHA256 challenge-response
  keyed with `SHA256(session | peer list | network-emulation settings)`, so processes outside the
  run (or with a different peer list) cannot join it. `prix.run` draws a random session for its
  local processes; **multi-host runs require a shared session secret of at least 16 characters**
  (`session=` or `PRIX_SESSION`), otherwise `prix.init` raises `ValueError`. Here and below,
  "single-host" applies strictly to loopback addresses (`127.0.0.0/8`, `::1`, `localhost`): any run
  addressing or binding a non-loopback NIC or LAN IP—even if all processes run on the same
  machine—is treated as multi-host.
- **Mutual TLS, bound to ranks; required between hosts.** Pass `tls={"certfile": ..., "keyfile": ..., "cafile": ...}`
  to encrypt and authenticate every connection. Each side must present a certificate signed by the
  shared CA **and issued to the rank it claims** (see [the TLS reference](#certificates--mutual-tls-reference)).

---

## Step-by-Step Examples (`examples/multi_party_tcp.py`)

We include a ready-to-run script, [`examples/multi_party_tcp.py`](../examples/multi_party_tcp.py), that works across **multiple terminals on one computer** or **multiple computers over a LAN/WAN**.

### 1. Single-Process Launcher (Default `prix.run`)

When prototyping on one machine, `prix.run` spawns the processes (the parties, the online dealer
process at rank `world_size`, and any Fission evaluators), assigns free loopback TCP ports and a
random session secret automatically:

```python
import prix

out = prix.run(
    my_fn, world_size=2, mode="shaft"
)  # transport="tcp" is the default
```

To pass TLS settings to `prix.run`, use `{rank}` in the file names (e.g.
`tls={"certfile": "certs/party{rank}.pem", "keyfile": "certs/party{rank}.key", "cafile": "certs/ca.pem"}`):
every process, including the dealer, needs its own certificate.

### 2. Two Terminals on One Machine (Simulated Dealer, Insecure)

You do **not** need multiple computers to test the multi-host TCP stack. Open terminal tabs on the
same machine; each process binds to its own port on `127.0.0.1` (`29500`, `29501`, ... by default).

> [!IMPORTANT]
> `examples/multi_party_tcp.py` defaults to `--dealer online`, which requires a third terminal for
> the dealer process ([section 3](#3-three-terminals-on-one-machine-online-dealer-or-fission-evaluator)).
> For a quick two-terminal **cost/debug** run without a dealer process (no privacy), pass
> `--dealer simulated` (which opts in to the insecure simulated dealer inside the example script):

**Terminal 1 (Party 0, holds the secret input `x`):**
```bash
python3 examples/multi_party_tcp.py --rank 0 --mode shaft --workload mlp --dealer simulated
```

**Terminal 2 (Party 1, holds the secret model weights `W`):**
```bash
python3 examples/multi_party_tcp.py --rank 1 --mode shaft --workload mlp --dealer simulated
```

To run a full private Pre-LN Transformer block (`MultiheadAttention` + `LayerNorm` + `GELU` FFN) instead of the MLP:
```bash
# Terminal 1
python3 examples/multi_party_tcp.py --rank 0 --mode shaft --workload transformer --dealer simulated
# Terminal 2
python3 examples/multi_party_tcp.py --rank 1 --mode shaft --workload transformer --dealer simulated
```

### 3. Three Terminals on One Machine (Online Dealer or `fission` Evaluator)

When you use the default **online dealer** (`cfg.mpc.dealer = "online"`) or a **Fission plaintext evaluator** (`mode="fission"`), the helper process has `rank >= world_size` and calls `prix.serve(...)`. Ranks are ordered parties, then the dealer (`online` or `offline`), then evaluators:

#### With a non-colluding online dealer (`--dealer online`, default):
```bash
# Terminal 1 (Party 0)
python3 examples/multi_party_tcp.py --rank 0 --mode curl --dealer online
# Terminal 2 (Party 1)
python3 examples/multi_party_tcp.py --rank 1 --mode curl --dealer online
# Terminal 3 (Online dealer, rank 2)
python3 examples/multi_party_tcp.py --rank 2 --mode curl --dealer online
```

#### With a Fission hybrid evaluator (`--mode fission`):
Fission reveals permuted plaintext activations to the evaluator, so every process needs `PRIX_ALLOW_FISSION_REVEAL=1`. With the default `--dealer online`, run four processes: the online dealer is rank 2 and the evaluator is rank 3:
```bash
# Terminal 1 (Party 0)
PRIX_ALLOW_FISSION_REVEAL=1 python3 examples/multi_party_tcp.py --rank 0 --mode fission
# Terminal 2 (Party 1)
PRIX_ALLOW_FISSION_REVEAL=1 python3 examples/multi_party_tcp.py --rank 1 --mode fission
# Terminal 3 (Online dealer, rank 2)
PRIX_ALLOW_FISSION_REVEAL=1 python3 examples/multi_party_tcp.py --rank 2 --mode fission
# Terminal 4 (Fission evaluator, rank 3)
PRIX_ALLOW_FISSION_REVEAL=1 python3 examples/multi_party_tcp.py --rank 3 --mode fission
```
With `--dealer simulated` (insecure, for cost runs; also needs `PRIX_SIMULATED_DEALER=1`), the evaluator is rank 2 and only 3 terminals are needed.

### 4. Separate Machines Over a LAN or WAN

To run across separate computers or cloud VMs (e.g., `10.0.0.1`, `10.0.0.2`, `10.0.0.3`), pass `--peers` (or set `PRIX_PEERS`) with each process's reachable `host:port` in rank order (**MPC parties first, then the dealer if `mpc.dealer in ("online", "offline")`, then evaluators**), and give every process the same random session secret through `PRIX_SESSION` (at least 16 characters, e.g. `python3 -c "import secrets; print(secrets.token_hex(16))"`):

1. **(Optional, recommended on untrusted networks) Generate a CA and per-rank certificates** (CN `prix-rank-<r>` for ranks 0–3) on one machine and copy `ca.pem` plus each rank's `party<rank>.{pem,key}` to the corresponding machine:
   ```bash
   python3 examples/multi_party_tcp.py --generate-certs ./prix_certs
   ```
2. **On Machine A (`10.0.0.1`, Rank 0):**
   ```bash
   PRIX_SESSION=$SESSION PRIX_BIND_HOST=0.0.0.0 python3 examples/multi_party_tcp.py \
       --rank 0 --peers 10.0.0.1:29500,10.0.0.2:29500,10.0.0.3:29500 \
       --mode shaft --workload transformer --tls-dir ./prix_certs
   ```
3. **On Machine B (`10.0.0.2`, Rank 1):**
   ```bash
   PRIX_SESSION=$SESSION PRIX_BIND_HOST=0.0.0.0 python3 examples/multi_party_tcp.py \
       --rank 1 --peers 10.0.0.1:29500,10.0.0.2:29500,10.0.0.3:29500 \
       --mode shaft --workload transformer --tls-dir ./prix_certs
   ```
4. **On Machine C (`10.0.0.3`, Rank 2 — online dealer):**
   ```bash
   PRIX_SESSION=$SESSION PRIX_BIND_HOST=0.0.0.0 python3 examples/multi_party_tcp.py \
       --rank 2 --peers 10.0.0.1:29500,10.0.0.2:29500,10.0.0.3:29500 \
       --mode shaft --workload transformer --tls-dir ./prix_certs
   ```

For a 2-machine cost measurement without a dealer host (insecure), pass `--dealer simulated` and
a 2-peer list (`10.0.0.1:29500,10.0.0.2:29500`).

> [!TIP]
> **Cloud VM / NAT tip:** On cloud instances (AWS EC2, GCP GCE, Azure) where the public or VPC IP is not directly assigned to a local interface name, set `PRIX_BIND_HOST=0.0.0.0` so the listening socket binds to all local interfaces while peers connect to the address in `peers`. Make sure TCP port `29500` is open in your firewall / security group.

### 5. Containers and Pre-Warmed XLA Cache (Multi-Host Cloud)

Because Party 0 and Party 1 compile symmetric rank-invariant XLA kernels (`party_id` / `is_rank0` are runtime scalars on symmetric protocol kernels), you can pre-warm `/opt/prix/xla_cache` once on a staging node matching your target GPU/CPU hardware and reuse it across every party VM without cold-start JIT waits:

```bash
# 1. Build the base GPU image (pass --build-arg JAX_EXTRAS= for CPU-only)
docker build -t prix:gpu .

# 2. Pre-warm the XLA persistent cache into ./xla_cache on one machine with the target GPU
mkdir -p ./xla_cache
docker run --rm --gpus all \
  -v "$(pwd)/xla_cache:/opt/prix/xla_cache" \
  prix:gpu python3 benchmarks/warm_xla_cache.py --device cuda

# 3a. Either bake ./xla_cache into a deployable image (`cached` stage):
docker build --target cached --build-context xla_cache=./xla_cache -t prix:gpu-cached .

# 3b. Or mount the populated cache read-only at runtime (never mount an empty dir :ro):
docker run --rm --gpus all --network host \
  -v "$(pwd)/xla_cache:/opt/prix/xla_cache:ro" \
  -v "$(pwd)/prix_certs:/certs:ro" \
  -e PRIX_SESSION="$SESSION" -e PRIX_BIND_HOST=0.0.0.0 \
  prix:gpu python3 examples/multi_party_tcp.py \
    --rank 0 --peers 10.0.0.1:29500,10.0.0.2:29500,10.0.0.3:29500 \
    --mode fss --workload transformer --tls-dir /certs
```

Pass `PRIX_BIND_HOST=0.0.0.0` and `PRIX_SESSION` at `docker run` time rather than baking `PRIX_BIND_HOST` into the image so local loopback runs inside containers continue to work. When sharing a writable cache directory among local party processes on one machine, PriX's cross-process compile lock (`PRIX_COMPILE_LOCK=1`, enabled by default) serializes cold cache misses with zero overhead on warm hits.

---

## Writing Your Own Multi-Host Script

In your own code, computing parties call `prix.init(...)` and helper processes (online/offline dealer or Fission evaluators) call `prix.serve(...)`. With the default `mpc.dealer: "online"`, the dealer is rank `world_size` and must run on some host:

```python
# Run on Host A (RANK=0), Host B (RANK=1) and the dealer host (RANK=2)
import os
import prix

RANK = int(os.environ["RANK"])
PEERS = [
    "10.0.0.1:29500",
    "10.0.0.2:29500",
    "10.0.0.3:29500",
]  # parties, then the dealer
SESSION = os.environ["PRIX_SESSION"]  # >= 16 chars, same on every host
TLS = {
    "certfile": "party{rank}.pem",
    "keyfile": "party{rank}.key",
    "cafile": "ca.pem",
}

if RANK >= 2:
    prix.serve(
        rank=RANK,
        world_size=2,
        mode="shaft",
        transport="tcp",
        peers=PEERS,
        tls=TLS,
        session=SESSION,
    )
    raise SystemExit

prix.init(
    rank=RANK,
    world_size=2,
    mode="shaft",
    transport="tcp",
    peers=PEERS,
    tls=TLS,
    session=SESSION,
)

# Each secret input comes from one party; the others pass None and learn only its shape.
x = prix.array(features if RANK == 0 else None, src=0, broadcast_size=True)
w = prix.array(weights if RANK == 1 else None, src=1, broadcast_size=True)
y = (x @ w).gelu().reconstruct()

prix.uninit()
```

A Fission evaluator on another host runs (here after the dealer, so rank 3; every process sets `PRIX_ALLOW_FISSION_REVEAL=1`):

```python
prix.serve(
    rank=3,
    world_size=2,
    evaluator_size=1,
    mode="fission",
    transport="tcp",
    peers=PEERS_WITH_DEALER_AND_EVALUATOR,
    tls=TLS,
    session=SESSION,
)
```

Useful environment variables:
- `PRIX_PEERS`: comma-separated `host:port` list in rank order (used when `peers=` is omitted).
- `PRIX_SESSION`: the session secret shared by all processes of one run (used when `session=` is omitted). It keys the HMAC handshake, so connections from other runs are rejected; required (≥ 16 characters) whenever any peer is non-loopback.
- `PRIX_BIND_HOST`: local listen address (e.g. `0.0.0.0`) if a machine's advertised address is behind NAT. Cannot be set to a non-loopback or wildcard address (`0.0.0.0`, `::`, `""`) when all `peers` are loopback.
- `PRIX_MAX_PEER_BUFFER_BYTES`: per-peer budget for received but unconsumed bytes (default 16 GiB).

---

## Emulating LAN and WAN on One Machine

The TCP transport can emulate a network itself, with no root access or `tc`: every message waits
for its one-way propagation delay and for its serialization time at the given link rate.

```python
prix.run(
    fn, world_size=2, network="wan"
)  # 20 ms one-way (40 ms RTT), 100 Mbit/s
prix.run(
    fn, world_size=2, network="lan"
)  # 0.1 ms one-way (0.2 ms RTT), 10 Gbit/s
prix.run(fn, world_size=2, network=(10, 400))  # (latency_ms, bandwidth_mbps)
prix.init(
    rank=r, world_size=2, transport="tcp", peers=PEERS, network="wan"
)  # multi-terminal: on every process
```

The same settings are available as environment variables (`PRIX_NET_LATENCY_MS`,
`PRIX_NET_BANDWIDTH_MBPS`). The emulation applies to every TCP connection of the process,
including the dealer's and Fission evaluators'. How it works:

- **Same host only.** Every frame carries its sender's departure time (`time.monotonic()`, a
  16-byte frame header while emulation is on), so emulation raises `ValueError` unless every peer
  (and `PRIX_BIND_HOST`, if set) is loopback; emulate cross-host networks with `tc netem` instead.
  All processes must use the same settings (they enter the session key).
- **Link occupancy** is computed at arrival, in link order: a frame is delivered at
  `max(departure, link idle) + size / rate + latency`.
- **Shared uplink.** A sender's outgoing bandwidth is shared across all its destinations, so the
  dealer's and evaluators' broadcasts queue behind each other.
- It models per-frame latency and bandwidth only: no TCP slow start or packet loss.

`benchmarks/run_network.sh` runs the FSS modes under these profiles (one-way latency / bandwidth):

| Profile | Latency | Bandwidth | RTT |
|---|---:|---:|---:|
| `local` | none | none | loopback |
| `lan` | 0.1 ms | 10 Gbit/s | 0.2 ms |
| `lan1g` | 0.5 ms | 1 Gbit/s | 1 ms |
| `wan` | 20 ms | 100 Mbit/s | 40 ms |

`lan1g` exists only in `run_network.sh` (pass `network=(0.5, 1000)` to `prix.run`); `local`,
`lan` and `wan` are named profiles of `prix.run` / `prix.init`.

### Communication counters

With verbose mode on (`cfg.communicator.verbose = True` or `comm.get().set_verbosity(True)`;
nothing is counted otherwise), every communicator keeps these statistics, reset by
`reset_communication_stats()` and returned by `get_communication_stats()`. Counting happens in the
transports, once per destination, and only on the sending rank:

- **`comm_bytes`:** payload bytes this party sends to other computing parties, summed over
  destinations (an `all_reduce` among 3 parties counts its payload twice). Arrays count `nbytes`
  at their true dtype; other objects (`send_obj`) their wire-encoded size.
- **`eval_comm_bytes`:** the same for traffic to or from helpers (the online/offline dealer and Fission
  evaluators), or all traffic of a helper process.
- **`comm_wire_bytes`:** everything sent, including framing and headers.
- **`comm_bytes_by_dst`:** `{dst_rank: payload bytes}`.
- **Rounds** (`comm_rounds`, `eval_comm_rounds`): synchronous wait points. A round is counted when
  the party blocks on data from a peer after having sent something since its previous wait; the
  first wait after a reset counts. Overlapped asynchronous openings that are dispatched together
  and waited on together count once; a receive that follows another receive without an intervening
  send is part of the same round; sends alone never count. Barriers count as one round.

### Core pinning

Parties that share one host compete for the same cores. `prix.run(..., pin_cores=True)` (or
`PRIX_PIN_CORES=1`) splits the CPUs this process may use evenly into disjoint sets, one per local
process in rank order (parties, dealer, evaluators), pins each process and sizes its XLA /
OpenMP / BLAS thread pools to its set. `PRIX_PIN_CORES_PER_PROCESS` caps the set size, and
`pin_cores` also accepts an explicit list of CPU lists. `prix.launcher.runtime_env()` reports the
placement actually in force (`pinned`, `pinned_cpus`, `affinity`, `n_cpus`, `intra_op_threads`,
`XLA_FLAGS`, `OMP_NUM_THREADS`, `transport`, `net_latency_ms`, `net_bandwidth_mbps`); it is also
part of `prix.security_profile()`.

### Alternative: `tc netem`

Following standard practice in MPC evaluations (CrypTen, Curl, SHAFT, PUMA), you can also shape the loopback interface (`lo`) with `tc netem`. This needs root and affects every program on the machine:

```bash
# Example A: Emulate a fast datacenter LAN (0.2 ms RTT = 0.1 ms one-way delay, 10 Gbps)
sudo tc qdisc add dev lo root netem delay 0.1ms rate 10Gbit

# Example B: Emulate a cross-region WAN (40 ms RTT = 20 ms one-way delay, 200 Mbps)
sudo tc qdisc replace dev lo root netem delay 20ms rate 200Mbit

# Run your benchmark or two-terminal script while shaping is active:
python3 examples/multi_party_tcp.py --rank 0 --mode shaft --workload transformer --dealer simulated &
python3 examples/multi_party_tcp.py --rank 1 --mode shaft --workload transformer --dealer simulated &
wait

# IMPORTANT: Always remove the loopback rule when finished!
sudo tc qdisc del dev lo root
```

---

## Certificates & Mutual TLS Reference

### Do I need TLS?

- **Loopback (`127.0.0.1`, `::1`, `localhost`):** no (same-machine non-loopback NIC/LAN IPs count as multi-host).
- **Between hosts:** yes. `prix.init` raises without `tls`. For cost measurements on a trusted isolated lab network (CrypTen's `gloo` has no TLS either), pass `tls=False` to opt in to plaintext: PriX logs a warning and `prix.security_profile()` reports `plaintext_transport: True` and `secure: False`.
- **Why:** the session handshake authenticates connections but not the frames after it, and nothing is encrypted. Without TLS an eavesdropper can record the PRNG seeds exchanged at startup, the dealer's messages and output shares, which together reveal secrets, and an on-path attacker can inject or change frames.

### Certificates are bound to ranks

A CA signature alone is not enough: any participant holding a CA-signed certificate could otherwise claim to be another rank (for example the dealer). PriX checks on both the accepting and the connecting side that the peer's certificate belongs to the rank it claims:

| `tls` key | Effect |
|---|---|
| `peer_name` (default `"prix-rank-{rank}"`) | The certificate must carry `peer_name.format(rank=r)` as its CN or as a DNS/URI SAN. |
| `fingerprints` | `{rank: sha256_hex}`: the certificate's SHA-256 (DER) fingerprint must match the pinned one. With `peer_name=None`, fingerprints alone identify the ranks. |
| `verify_rank` | `False` disables the rank check (not recommended). |
| `certfile`, `keyfile` | May contain `{rank}`, replaced by this process's rank, so one `tls` dict serves every process (as `prix.run` needs). |
| `check_hostname` | `True` additionally enables DNS hostname checking (off by default because peers are often addressed by IP). |

Every process needs its own certificate, **including the online dealer, the offline dealer and Fission evaluators** (they are ranks `world_size`, `world_size + 1`, ...). `examples/multi_party_tcp.py --generate-certs DIR` creates a CA and certificates with `CN=prix-rank-0` … `prix-rank-3`.

### Creating certificates manually with `openssl`

You can generate test certificates in one command with `python3 examples/multi_party_tcp.py --generate-certs ./certs`, or directly with `openssl` (including RFC 5280 extensions required by Python 3.13+):

```bash
# Certificate authority (keep ca.key offline)
openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.pem -days 365 \
  -subj "/CN=prix-ca" -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign" -addext "subjectKeyIdentifier=hash"

# One certificate per process, issued to its rank (CN=prix-rank-<rank>)
cat > leaf.ext <<'EOF'
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth,clientAuth
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EOF
openssl req -newkey rsa:2048 -nodes -keyout party0.key -out party0.csr -subj "/CN=prix-rank-0"
openssl x509 -req -in party0.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out party0.pem \
  -days 365 -extfile leaf.ext
```

Use a CA dedicated to one deployment.

## Asynchronous Non-Blocking Collectives & Communication-Computation Overlap

In standard MPC, communication rounds are synchronous and block the accelerator/CPU until the cross-party collective finishes. PriX supports asynchronous non-blocking communication primitives and software pipelining to overlap cross-party network data exchange with local accelerator computations.

### Asynchronous Operations (`async_op=True`)

All collective operations (`all_reduce`, `reduce`, `broadcast`, `all_gather`) and tensor decryption/reveal methods (`Array.reveal`, `Array.reconstruct`, `Array.reveal_batch`) accept `async_op=True` and immediately return an `AsyncCommHandle`:

```python
import prix
import prix.communicator as comm

# Non-blocking collective dispatch:
handle = comm.get().all_reduce(tensor_share, op="sum", async_op=True)

# Accelerator can run compute kernels (e.g. GEMM, activations) while data travels across the wire:
local_result = jnp.dot(a_local, b_local)

# Check completion or await the network result when needed:
if not handle.is_completed():
    print("Network transfer still in-flight...")
revealed_tensor = handle.wait()
```

### Micro-Batch Pipelining (`prix.pipeline`)

For multi-layer networks and Transformer blocks, `prix.pipeline.MicroBatchPipeline` and `prix.pipeline.pipelined_linear` double-buffer intermediate activations across micro-batches:

```python
from prix.pipeline import MicroBatchPipeline, pipelined_linear

# 1. Automatic micro-batch scheduling across modules:
pipeline = MicroBatchPipeline(num_microbatches=4)
y = pipeline.run(model, x, dim=0)

# 2. Pipelined linear layer with Beaver difference double-buffering:
# Micro-batch k Beaver difference is exchanged over the network while
# micro-batch k-1 GEMM combination runs on the TPU/GPU.
outputs = pipelined_linear(x_microbatches, weight, bias)
```

### Key Scenarios for Overlap Optimization:
1. **Batch Transformer Inference ($B \ge 16$)**: Concurrently saturates network bandwidth and TPU/GPU ALUs.
2. **High-Latency WAN Deployments ($\ge 40\text{ ms}$ RTT)**: Hides long round-trip propagation delays behind compute-intensive feed-forward network (FFN) expansions.
3. **Private Mixture-of-Experts (MoE)**: Computes shared, unconditional expert layers locally while exchanging router gating and top-$k$ selection masks across parties.

---

## Security Notes

The transport protects messages in flight (TLS) and authenticates the processes of a run (session HMAC, rank-bound certificates). It does not change PriX's threat model (semi-honest parties, non-colluding dealer and evaluators); see [Security](security.md).
