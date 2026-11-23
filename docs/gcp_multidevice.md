# Multi-Instance, Multi-Accelerator Execution on Google Cloud (CPU / GPU / TPU)

PriX supports **orthogonal 2-tier parallelism** for secure multi-party computation (MPC):

1. **Inter-Party MPC Communication (Over the Network):**
   Each MPC party runs as a separate OS process on its own Google Cloud VM instance, communicating secret shares over TCP sockets (`prix.init(..., transport="tcp", peers=[...], session=...)` / `TCPCommunicator`) with configurable multi-stream TCP sockets (`num_streams`, `PRIX_TCP_STREAMS`). Multi-host runs need a shared session secret of at least 16 characters (`session=` or `PRIX_SESSION`) and, on untrusted networks, mutual TLS with one certificate per rank ([Transports](transports.md)).
2. **Intra-Party Multi-Accelerator Parallelism (Within Each Party's Instance):**
   Each party independently shards its own secret shares $[x]_p, [W]_p \in \mathbb{Z}_{2^{64}}$ across all local accelerators (`K` GPUs, `K` TPU cores, or `K` CPU devices) using JAX `Mesh`, `NamedSharding`, and XLA GSPMD (`prix.distributed.sharding` and `prix.nn.sharded`).

```
+---------------------------------------+         TCP / gVNIC          +---------------------------------------+
|           Party 0 (GCP VM 0)          | <=========================>  |           Party 1 (GCP VM 1)          |
|  JAX Mesh('tp': K) over Local Devs    |    Secret Shares [eps], [d]  |  JAX Mesh('tp': K) over Local Devs    |
|  +---------------+  +---------------+ |                              |  +---------------+  +---------------+ |
|  | GPU/TPU 0     |  | GPU/TPU 1     | |                              |  | GPU/TPU 0     |  | GPU/TPU 1     | |
|  | Shard [W]_0^0 |  | Shard [W]_0^1 | |                              |  | Shard [W]_1^0 |  | Shard [W]_1^1 | |
|  +---------------+  +---------------+ |                              |  +---------------+  +---------------+ |
|         ^                  ^          |                              |         ^                  ^          |
|         +--- NVLink/ICI ---+          |                              |         +--- NVLink/ICI ---+          |
+---------------------------------------+                              +---------------------------------------+
```

---

## 1. Quick Start: Python API

Inside each party's process, initialize the intra-party device mesh via `prix.distributed.sharding.init_device_mesh` and use drop-in tensor-parallel modules from `prix.nn`:

```python
import prix
import prix.nn as nn
from prix.distributed.sharding import init_device_mesh, replicated, shard_array

# 1. Initialize party's local accelerator mesh (e.g. K=2 GPUs or TPU cores)
mesh = init_device_mesh(tp_degree=2)

# 2. Construct Tensor-Parallel / Head-Parallel / Expert-Parallel modules
attn = nn.ParallelMultiheadAttention(
    embed_dim=768, num_heads=12, mesh=mesh
).make_private()
ffn = nn.ParallelFFN(
    embed_dim=768, ffn_dim=3072, activation="gelu", mesh=mesh
).make_private()
moe = nn.ShardedMoE(
    dim=768, n_experts=8, top_k=2, ffn_dim=768, mesh=mesh
).make_private()

# 3. Secret-share input on the mesh and run forward pass
x = shard_array(prix.array(x_np), replicated(mesh))
y = x + attn(x)
y = y + ffn(y)
```

### How Intra-Party Sharding Reduces Both Compute and Memory Per Accelerator

- **`ColumnParallelLinear`**: Shards `weight` $(D_{\text{out}}, D_{\text{in}})$ as `PartitionSpec('tp', None)` so `weight.T` is `PartitionSpec(None, 'tp')`. Output shares have `PartitionSpec(..., 'tp')` with **zero intra-party collective communication**.
- **`ParallelFFN` (`ColumnParallelLinear -> activation -> RowParallelLinear`)**: Because the hidden state after `fc1` has sharding `PartitionSpec(..., 'tp')`, non-linear MPC protocols (`gelu`, `silu`, `relu`, Wave Biorthogonal LUTs, SIGMA DPF/DCF evaluations) execute on $1/K$ of the elements per accelerator.
- **`RowParallelLinear`**: Shards `weight` as `PartitionSpec(None, 'tp')` (`weight.T` is `PartitionSpec('tp', None)`). XLA GSPMD automatically emits an intra-party `psum` across NVLink (GPU) or ICI (Cloud TPU) to sum the partial products into a replicated `PartitionSpec()` output share.
- **`ParallelMultiheadAttention`**: Partitions attention heads across `'tp'` (`PartitionSpec(None, 'tp', None, None)`). Each accelerator computes $Q K^T$, secure `softmax`, and $P V$ on $H / K$ heads independently.
- **`ShardedMoE`**: Partitions expert weight stacks $(E, D, F)$ along the expert dimension `PartitionSpec('tp', None, None)` so each accelerator stores and evaluates $E / K$ experts.

---

## 2. Provisioning Multi-Instance Topologies on Google Cloud

### Option A: 2 GPU Instances with Multiple GPUs Each (e.g., 2x `g2-standard-24` with 2x L4 GPUs each, or 2x `a2-highgpu-2g` with 2x A100 GPUs each)

```bash
export PROJECT_ID="your-gcp-project"
export ZONE="us-central1-a"

# Provision Party 0 and Party 1 GPU VMs in the same zone with gVNIC TIER_1 networking
for i in 0 1; do
  gcloud compute instances create prix-gpu-party-${i} \
    --project=${PROJECT_ID} \
    --zone=${ZONE} \
    --machine-type=g2-standard-24 \
    --accelerator=count=2,type=nvidia-l4 \
    --network-interface=nic-type=GVNIC \
    --maintenance-policy=TERMINATE \
    --image-family=common-cu124-ubuntu-2204-nvidia-550 \
    --image-project=deeplearning-platform-release \
    --boot-disk-size=200GB
done
```

### Option B: 2 Cloud TPU v5e / v6e Instances (e.g., 2x `v5litepod-4`, 4 TPU Chips Per Party)

```bash
for i in 0 1; do
  gcloud compute tpus tpu-vm create prix-tpu-party-${i} \
    --project=${PROJECT_ID} \
    --zone=${ZONE} \
    --accelerator-type=v5litepod-4 \
    --version=tpu-ubuntu2204-base
done
```

### Option C: 2 High-Core CPU Instances (e.g., 2x `c3-standard-88`)

```bash
for i in 0 1; do
  gcloud compute instances create prix-cpu-party-${i} \
    --project=${PROJECT_ID} \
    --zone=${ZONE} \
    --machine-type=c3-standard-88 \
    --network-interface=nic-type=GVNIC \
    --image-family=ubuntu-2204-lts \
    --image-project=ubuntu-os-cloud \
    --boot-disk-size=100GB
done
```

---

## 3. Running Multi-Party, Multi-Device Benchmarks

Suppose Party 0 has internal VPC IP `10.128.0.2` and Party 1 has internal VPC IP `10.128.0.3`:

> [!NOTE]
> `benchmark_multidevice.py` is a cost benchmark: it opts in to the insecure simulated dealer
> (`provenance.use_simulated_dealer()`), so no dealer machine is needed. Export the same random
> `PRIX_SESSION` (at least 16 characters, e.g. `python3 -c "import secrets; print(secrets.token_hex(16))"`)
> on both VMs before running the commands below. A secure deployment uses the default `"online"`
> dealer, i.e. a third, non-colluding machine for the dealer (`prix.serve(rank=2, ...)`).

**On Party 0 (`10.128.0.2`):**
```bash
python benchmarks/benchmark_multidevice.py \
  --device tpu \
  --rank 0 \
  --peers 10.128.0.2:29500,10.128.0.3:29500 \
  --tls-dir /certs \
  --num-streams 4 \
  --infer-model qwen3_8b --tp-degrees 1,2,4,8 \
  --train-model bert_small --dp-degrees 1,2,4,8 \
  --output benchmarks/results/multidevice_tpu.json
```

**On Party 1 (`10.128.0.3`):**
```bash
python benchmarks/benchmark_multidevice.py \
  --device tpu \
  --rank 1 \
  --peers 10.128.0.2:29500,10.128.0.3:29500 \
  --tls-dir /certs \
  --num-streams 4 \
  --infer-model qwen3_8b --tp-degrees 1,2,4,8 \
  --train-model bert_small --dp-degrees 1,2,4,8
```

### Single-Host Multi-Device Simulation (No Extra Hardware Needed)

You can test and benchmark the exact same XLA GSPMD tensor-parallel (`tp`) and data-parallel (`dp`) shardings on a single CPU workstation by exposing 4 virtual XLA host devices (2 devices per party across 2 parties):

```bash
XLA_FLAGS="--xla_force_host_platform_device_count=4" JAX_PLATFORMS=cpu \
  python benchmarks/benchmark_multidevice.py \
  --infer-model tiny_tp --tp-degrees 1,2 \
  --train-model tiny_bert --dp-degrees 1,2
```

---

## 4. Docker Deployment with Pre-Warmed XLA Cache

For identical GCP VM families (e.g., two `g2-standard-24` L4 instances), build and pre-warm once to avoid cold XLA compilation across Party 0 and Party 1:

```bash
# Build GPU container image and warm XLA cache on one staging VM
docker build -t prix:gpu .
mkdir -p ./xla_cache
docker run --rm --gpus all \
  -v "$(pwd)/xla_cache:/opt/prix/xla_cache" \
  prix:gpu python3 benchmarks/warm_xla_cache.py --device cuda

# Optional: bake ./xla_cache into the image (`--target cached`) and push to Artifact Registry
docker build --target cached --build-context xla_cache=./xla_cache -t prix:gpu-cached .

# Launch Party 0 / Party 1 on each VM (`--network host`, mTLS certs, and PRIX_BIND_HOST per run).
# Only mount ./xla_cache :ro after populating it; never mount an empty directory :ro.
docker run --rm --gpus all --network host \
  -v "$(pwd)/xla_cache:/opt/prix/xla_cache:ro" \
  -v "$(pwd)/prix_certs:/certs:ro" \
  -e PRIX_SESSION="$PRIX_SESSION" -e PRIX_BIND_HOST=0.0.0.0 \
  prix:gpu python3 benchmarks/benchmark_fss_modes.py \
    --rank 0 --peers 10.128.0.2:29500,10.128.0.3:29500 \
    --device cuda --tls-dir /certs --modes fusefss,sigma
```

See [Transports](transports.md) for the single-use `PRIX_SESSION`, certificate generation, and `PRIX_COMPILE_LOCK` details.
