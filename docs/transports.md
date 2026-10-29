# Transports, Multi-Terminal, and Multi-Host Deployment

PriX parties exchange messages through a **transport**. Pick one based on what you are doing:

| Transport | Use it for | How |
|---|---|---|
| `"tcp"` (default for `prix.run`) | Everything: single-host runs and benchmarks, multi-terminal testing, and real multi-host LAN/WAN deployments | `prix.run(fn, world_size=2)` or `prix.init(..., transport="tcp", peers=[...])` |
| `"shm"` | Single-host simulation through shared memory | `prix.run(..., transport="shm")` |
| `"jax"` (legacy) | Nothing new; kept for compatibility | `prix.init(..., use_distributed=True)` |

> [!NOTE]
> `"shm"` passes openings through shared memory between processes on one machine. That is a
> simulation shortcut, not how MPC is deployed, so `"tcp"` is the default. Above 16 MiB per
> opening it falls back to pickled queues.

---

## The Peer-to-Peer TCP Transport

- **Direct connections.** Every pair of processes (MPC parties, the TTP dealer if used, and
  Fission evaluators) shares one TCP connection. There is no coordinator in the data path.
- **No pickle.** Messages use a small binary format that only carries plain data (numbers,
  strings, lists, dicts, and numeric arrays), so a malicious peer cannot make the receiver run
  code.
- **No deadlocks on large messages.** Sockets are non-blocking, and every wait keeps flushing
  queued outgoing data, so two parties can send each other large tensors at the same time.
- **Optional mutual TLS.** Pass `tls={"certfile": ..., "keyfile": ..., "cafile": ...}` to
  encrypt and authenticate every connection. Each side must present a certificate signed by
  the shared CA.

---

## Step-by-Step Examples (`examples/multi_party_tcp.py`)

We include a ready-to-run script, [`examples/multi_party_tcp.py`](../examples/multi_party_tcp.py), that works across **multiple terminals on one computer** or **multiple computers over a LAN/WAN**.

### 1. Single-Process Launcher (Default `prix.run`)

When prototyping on one machine, `prix.run` spawns the processes and assigns free loopback TCP ports automatically:

```python
import prix
out = prix.run(my_fn, world_size=2, mode="shaft")  # transport="tcp" is the default
```

### 2. Two Terminals on One Machine (2-Party MPC)

You do **not** need two computers to test the multi-host TCP stack. Open two terminal tabs on the same machine; each process binds to its own port on `127.0.0.1` (`29500` and `29501` by default):

**Terminal 1 (Party 0, holds the secret input `x`):**
```bash
python3 examples/multi_party_tcp.py --rank 0 --mode shaft --workload mlp
```

**Terminal 2 (Party 1, holds the secret model weights `W`):**
```bash
python3 examples/multi_party_tcp.py --rank 1 --mode shaft --workload mlp
```

To run a full private Pre-LN Transformer block (`MultiheadAttention` + `LayerNorm` + `GELU` FFN) instead of the MLP:
```bash
# Terminal 1
python3 examples/multi_party_tcp.py --rank 0 --mode shaft --workload transformer
# Terminal 2
python3 examples/multi_party_tcp.py --rank 1 --mode shaft --workload transformer
```

### 3. Three Terminals on One Machine (`TTP` Dealer or `fission` Evaluator)

When you use a separate **Trusted Third Party (`TTP`) dealer** (`cfg.mpc.provider = "TTP"`) or a **Fission plaintext evaluator** (`mode="fission"`), the helper process has `rank >= world_size` and calls `prix.serve(...)`:

#### With a non-colluding `TTP` dealer (`--provider TTP`):
```bash
# Terminal 1 (Party 0)
python3 examples/multi_party_tcp.py --rank 0 --mode curl --provider TTP
# Terminal 2 (Party 1)
python3 examples/multi_party_tcp.py --rank 1 --mode curl --provider TTP
# Terminal 3 (TTP dealer, rank 2)
python3 examples/multi_party_tcp.py --rank 2 --mode curl --provider TTP
```

#### With a Fission hybrid evaluator (`--mode fission`):
```bash
# Terminal 1 (Party 0)
python3 examples/multi_party_tcp.py --rank 0 --mode fission
# Terminal 2 (Party 1)
python3 examples/multi_party_tcp.py --rank 1 --mode fission
# Terminal 3 (Fission evaluator, rank 2)
python3 examples/multi_party_tcp.py --rank 2 --mode fission
```

### 4. Two (or More) Separate Machines Over a LAN or WAN

To run across separate computers or cloud VMs (e.g., `10.0.0.1` and `10.0.0.2`), pass `--peers` (or set `PRIX_PEERS`) with each process's reachable `host:port` in rank order (**MPC parties first, then the TTP dealer if `provider == "TTP"`, then evaluators**):

1. **(Optional, recommended on untrusted networks) Generate a CA and per-rank certificates** on one machine and copy `ca.pem` plus each rank's `party<rank>.{pem,key}` to the corresponding machine:
   ```bash
   python3 examples/multi_party_tcp.py --generate-certs ./prix_certs
   ```
2. **On Machine A (`10.0.0.1`, Rank 0):**
   ```bash
   PRIX_BIND_HOST=0.0.0.0 python3 examples/multi_party_tcp.py \
       --rank 0 --peers 10.0.0.1:29500,10.0.0.2:29500 \
       --mode shaft --workload transformer --tls-dir ./prix_certs
   ```
3. **On Machine B (`10.0.0.2`, Rank 1):**
   ```bash
   PRIX_BIND_HOST=0.0.0.0 python3 examples/multi_party_tcp.py \
       --rank 1 --peers 10.0.0.1:29500,10.0.0.2:29500 \
       --mode shaft --workload transformer --tls-dir ./prix_certs
   ```

> [!TIP]
> **Cloud VM / NAT tip:** On cloud instances (AWS EC2, GCP GCE, Azure) where the public or VPC IP is not directly assigned to a local interface name, set `PRIX_BIND_HOST=0.0.0.0` so the listening socket binds to all local interfaces while peers connect to the address in `peers`. Make sure TCP port `29500` is open in your firewall / security group.

---

## Writing Your Own Multi-Host Script

In your own code, computing parties call `prix.init(...)` and helper processes (`TTP` or Fission evaluators) call `prix.serve(...)`:

```python
# Run on Host A (RANK=0) and Host B (RANK=1)
import os
import prix

RANK = int(os.environ["RANK"])
PEERS = ["10.0.0.1:29500", "10.0.0.2:29500"]
TLS = {"certfile": f"party{RANK}.pem", "keyfile": f"party{RANK}.key", "cafile": "ca.pem"}

prix.init(rank=RANK, world_size=2, mode="shaft", transport="tcp", peers=PEERS, tls=TLS)

# Each secret input comes from one party; the others pass None and learn only its shape.
x = prix.array(features if RANK == 0 else None, src=0, broadcast_size=True)
w = prix.array(weights if RANK == 1 else None, src=1, broadcast_size=True)
y = (x @ w).gelu().reconstruct()

prix.uninit()
```

A TTP dealer or Fission evaluator on another host runs:

```python
prix.serve(rank=2, world_size=2, evaluator_size=1, mode="fission",
           transport="tcp", peers=PEERS_WITH_EVALUATOR, tls=TLS)
```

Useful environment variables:
- `PRIX_PEERS`: comma-separated `host:port` list in rank order (used when `peers=` is omitted).
- `PRIX_SESSION`: any string shared by all processes of one run; connections from other runs are rejected.
- `PRIX_BIND_HOST`: local listen address (e.g. `0.0.0.0`) if a machine's advertised address is behind NAT.

---

## Emulating LAN and WAN on One Machine

The TCP transport can emulate a network itself, with no root access or `tc`: every message waits
for its one-way propagation delay and for its serialization time at the given link rate.

```python
prix.run(fn, world_size=2, network="wan")          # 20 ms one-way (40 ms RTT), 100 Mbit/s
prix.run(fn, world_size=2, network="lan")          # 0.5 ms one-way, 1 Gbit/s
prix.run(fn, world_size=2, network=(10, 400))      # (latency_ms, bandwidth_mbps)
prix.init(rank=r, world_size=2, transport="tcp", peers=PEERS, network="wan")  # multi-terminal: on every process
```

The same settings are available as environment variables (`PRIX_NET_LATENCY_MS`,
`PRIX_NET_BANDWIDTH_MBPS`), which is how `benchmarks/run_network.sh` runs the FSS modes under
local, LAN and WAN profiles. The emulation applies to every TCP connection of the process,
including the dealer's and Fission evaluators'.

### Alternative: `tc netem`

Following standard practice in MPC evaluations (CrypTen, Curl, SHAFT, PUMA), you can also shape the loopback interface (`lo`) with `tc netem`. This needs root and affects every program on the machine:

```bash
# Example A: Emulate a fast datacenter LAN (0.2 ms RTT = 0.1 ms one-way delay, 10 Gbps)
sudo tc qdisc add dev lo root netem delay 0.1ms rate 10Gbit

# Example B: Emulate a cross-region WAN (40 ms RTT = 20 ms one-way delay, 200 Mbps)
sudo tc qdisc replace dev lo root netem delay 20ms rate 200Mbit

# Run your benchmark or two-terminal script while shaping is active:
python3 examples/multi_party_tcp.py --rank 0 --mode shaft --workload transformer &
python3 examples/multi_party_tcp.py --rank 1 --mode shaft --workload transformer &
wait

# IMPORTANT: Always remove the loopback rule when finished!
sudo tc qdisc del dev lo root
```

---

## Certificates & Mutual TLS Reference

### Do I need TLS?

- **Benchmarks on one machine or a trusted isolated lab network:** no. CrypTen's `gloo` transport has no TLS either, so comparisons stay fair.
- **Anything protecting real data or running over an untrusted network:** yes. Without TLS an eavesdropper can record the PRNG seeds exchanged at startup, the TTP dealer's messages, and output shares, which together reveal secrets; and nothing stops a machine in the middle from impersonating a party. PriX logs a warning when you use TCP between distinct hosts without TLS.

### Creating certificates manually with `openssl`

You can generate test certificates in one command with `python3 examples/multi_party_tcp.py --generate-certs ./certs`, or directly with `openssl` (including RFC 5280 extensions required by Python 3.13+):

```bash
# Certificate authority (keep ca.key offline)
openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.pem -days 365 \
  -subj "/CN=prix-ca" -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign" -addext "subjectKeyIdentifier=hash"

# One certificate per process
cat > leaf.ext <<'EOF'
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth,clientAuth
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EOF
openssl req -newkey rsa:2048 -nodes -keyout party0.key -out party0.csr -subj "/CN=prix-party-0"
openssl x509 -req -in party0.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out party0.pem \
  -days 365 -extfile leaf.ext
```

Any process holding a certificate from this CA is trusted, so use a CA dedicated to one deployment. Hostname checking is off by default because peers are often addressed by IP; pass `"check_hostname": True` in `tls` (and put the hostnames/SANs in the certificates) to enable it.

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

The transport protects messages in flight. It does not change PriX's threat model (semi-honest parties, non-colluding dealer and evaluators) or its other limitations, such as the non-cryptographic PRNGs; see [Security](security.md).
