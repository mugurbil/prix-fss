# Network and compute parameters for 2-party (plus dealer) MPC Transformer training on GPU/TPU clusters

Scope: what hardware numbers (links, latency, compute, memory, crypto) set the speed of secret-sharing/FSS MPC training when each party is a cluster of accelerators, and a back-of-envelope cost model for 125M/1B/7B/70B models. Researched 2026-11-07. Caveats: several spec pages I could reach were reseller or cloud listings rather than vendor datasheets; they are marked as such. I could not extract text from the SIGMA and Orca PDFs (the fetch returned binary PDF and no PDF text tool was available locally), so the per-model SIGMA/Orca communication and key-size tables are **not** in these notes (see Gaps).

## 1. Interconnect numbers (NVLink, InfiniBand/RoCE/UEC, TPU ICI/DCN, RTTs)

### Takeaway
Inside a party, the scale-up fabric (NVLink 900 GB/s to 1.8 TB/s per GPU; TPU ICI 0.8 to 1.2 TB/s per chip) is 10 to 40 times faster than the scale-out NIC (400 Gb/s = 50 GB/s per GPU with ConnectX-7/NDR, 800 Gb/s = 100 GB/s with ConnectX-8/XDR; only 50 to 100 Gb/s DCN per TPU chip). MPC traffic between parties has to cross the scale-out or WAN link. So the **cross-party link per accelerator** is the number that matters, and on TPU it is an order of magnitude worse than on GPU. Latency is about 1 µs in a fabric, but fiber adds about 5 µs per km one way, so a metro deployment between separate admin domains (10 to 100 km) has a 0.1 to 1 ms RTT floor before any equipment delay.

### Cited Findings
- H100 SXM: NVLink 900 GB/s (bidirectional; 450 GB/s per direction), PCIe Gen5 128 GB/s, 80 GB HBM3 at 3.35 TB/s, 700 W — [H100 datasheet copy (openzeka mirror, 2023)](https://openzeka.com/wp-content/uploads/2023/12/h100-datasheet-1.pdf); [Glenn Klockwood H100 notes](https://glennklockwood.com/garden/processors/H100)
- HGX B200: 1.8 TB/s NVLink 5 per GPU and 14.4 TB/s aggregate per 8-GPU node — [Nebius B200 page (cloud listing, 2025)](https://nebius.com/b200); [Vultr B200 (marked preliminary)](https://www.vultr.com/products/cloud-gpu/nvidia-b200/)
- MI300X: 7 Infinity Fabric links per GPU, fully connecting 8 GPUs; peak link bandwidth 128 GB/s (reseller figure) — [AMD MI300X datasheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf); [Uvation listing](https://marketplace.uvation.com/amd-instincttm-mi300x-platform-2.html)
- ConnectX-7: 400 Gb/s NDR InfiniBand / 400GbE, PCIe Gen5 x16 — [NVIDIA ConnectX-7 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf)
- H100/H200 clusters use NDR 400G InfiniBand with ConnectX-7 (about 96 GB/s effective, as stated by the source). B200/GB200 clusters use XDR 800G with ConnectX-8 (about 192 GB/s effective, as stated). These are unofficial; the "effective" figures look like bidirectional totals. Sources also disagree on whether DGX B200 ships CX-7 or CX-8 — [AI infra index (unofficial)](https://alpha-one-index.github.io/ai-infra-index/specs/networking-interconnects.html); [DEV community B200/B300 interconnect analysis](https://dev.to/aicplight/nvidia-b200b300gb200gb300-cluster-interconnect-architecture-analysis-4hka). NVIDIA's B200 SuperPOD reference architecture lists the components but I did not fetch it — [DGX SuperPOD B200 components](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/dgx-superpod-components.html)
- Quantum-X800 Q3400 switch: 144 × 800 Gb/s ports with SHARP v4. ConnectX-8 uses PCIe Gen6 x16 (about 384 GB/s), so it can feed 800 Gb/s, which CX-7 on Gen5 cannot — [FiberMall CX-7 vs CX-8 (vendor blog)](https://www.fibermall.com/es/blog/connectx-7-vs-connectx-8.htm)
- InfiniBand latency: about 1 µs end to end (wiki-level source; I found no vendor number for CX-8/X800) — [NVIDIA ConnectX/InfiniBand wiki (unofficial)](https://brent-newsom-nvidia.github.io/AIPS-Boom/wiki/NVIDIA-ConnectX-InfiniBand)
- Ultra Ethernet Specification 1.0 was released 2025-06-11, followed by 1.0.1 (Sep 2025), 1.0.2 (Jan 2026) and 1.0.3 (Jul 2026) — [UEC 1.0.3 release notes](https://ultraethernet.org/wp-content/uploads/sites/20/2026/07/UE-Specification-1.0.3-release-notes-.pdf)
- TPU per chip (Google Cloud docs):

  | Chip | HBM | HBM BW | ICI (bidir) | DCN per chip | BF16 | Pod |
  |---|---|---|---|---|---|---|
  | v5p | 95 GiB | 2765 GB/s | 1200 GB/s | 50 Gb/s | 459 TF | 8960 |
  | v6e Trillium | 32 GiB | 1638 GB/s | 800 GB/s | 100 Gb/s | 918 TF | 256 |
  | TPU7x Ironwood | 192 GiB | 7380 GB/s | 1200 GB/s (6 links × 200) | 100 Gb/s | 2307 TF (FP8 4614) | 9216 |

  — [Google Cloud TPU7x docs (accessed 2026-11)](https://docs.cloud.google.com/tpu/docs/tpu7x)
- Fiber propagation is about 5 µs per km one way. Amplifiers and FEC add more (FEC can be over 10 µs). Metro DCI is typically under 80 km — [ADTRAN blog](https://www.blog.adtran.com/en/ultra-low-latency-for-linking-data-centers); [IEEE 802.3 BWA thread](https://www.ieee802.org/3/ad_hoc/bwa/email/msg00036.html); [DIMI fiber DCI guide](https://www.dimifiber.com/info/data-center-interconnect-dci-options-guide-103517394.html). NVIDIA also publishes cable latency guidance for SuperPOD — [NVIDIA cable latency](https://docs.nvidia.com/dgx-superpod/design-guide-cabling-data-centers/latest/cable-latency.html)
- Real fiber routes run at least about 40% longer than the straight line (practitioner rule of thumb) — [time-nuts list](https://www.febo.com/pipermail/time-nuts/2017-January/103040.html)

### Inferences
- **Cross-party bandwidth per accelerator (the B_x of the model below):**
  - H100/H200 nodes: 50 GB/s per GPU, or 400 GB/s per 8-GPU node if all 8 compute-fabric NICs are pointed at the peer party.
  - B200/B300 with CX-8: 100 GB/s per GPU.
  - TPU v6e/7x: 12.5 GB/s per chip.
  - TPU v5p: 6.25 GB/s per chip.

  TPUs are therefore poor MPC parties when the peer sits outside the ICI domain. Putting both parties in one ICI pod would remove the admin-domain separation that justifies non-collusion.
- **RTTs:**
  - Same rack: about 2 to 5 µs.
  - Same DC through a few switch hops: about 5 to 20 µs, plus software stack (TCP is typically tens of µs).
  - Metro at 10 / 50 / 100 km of fiber: about 0.1 / 0.5 / 1 ms round trip, before the 1.4x route factor and equipment.
  - Cross-continent: tens of ms.

  These are derived from the 5 µs/km figure, not measured.
- A cross-org deployment will normally reach the other party over Ethernet/IP (RoCEv2 or TCP over DCI wavelengths), not over a shared InfiniBand subnet. That is the case for UEC-style transports with built-in security.

### Gaps
- No official NVIDIA latency figures for CX-8/Quantum-X800 were found, and no confirmation from NVIDIA's own pages of whether DGX B200 ships 8× CX-7 or CX-8.
- I did not verify TPU v5e numbers, or DCN per host (rather than per chip).
- No measured metro RTT datasets were collected.

## 2. Compute: integer/float throughput, 64-bit ring matmul emulation, HBM

### Takeaway
No accelerator has a native 64-bit integer GEMM, so the Z_2^64 ring matmul is emulated with limbs. PriX uses float64 limbs (6 DGEMMs for K ≤ 512, 10 for larger K) on datacenter GPUs with full-rate FP64, and int8 digit GEMMs on TPU and FP64-crippled GPUs. The int8 path costs 36 int8 digit-pair products, i.e. 8 K-concatenated GEMMs with 36 units of work. Effective exact 64-bit ring throughput is therefore only about 1/10 of FP64-tensor peak or 1/36 of dense INT8 peak:

| Accelerator | Path | Effective 64-bit ring TOPS |
|---|---|---|
| H100 | f64 | about 6.7 |
| H100 | int8 | about 55 |
| MI300X | f64 | about 16 |
| MI300X | int8 | about 73 |
| B200 | int8 | about 125 |

Blackwell Ultra (B300) cut FP64 to about 1.2 TF, which makes the int8 path mandatory there.

### Cited Findings
- H100 SXM: FP64 34 TF, FP64 Tensor 67 TF. INT8 Tensor 3958 TOPS **with sparsity** (1979 dense). 80 GB HBM3 at 3.35 TB/s — [H100 datasheet copy](https://openzeka.com/wp-content/uploads/2023/12/h100-datasheet-1.pdf); [GPU Smith H100 datasheet](https://gpusmith.com/datasheets/nvidia-h100-sxm-datasheet.pdf); [Uni Tübingen spec page](https://portal.mlcloud.uni-tuebingen.de/user-guide/_specs/gpu/h100/)
- B200: FP64 about 37 TF per GPU. INT8 4.5 dense / 9 sparse POPS. HBM3e is 180 GB (Lenovo, Together) or 192 GB (Cudo), at 7.7 to 8 TB/s; sources conflict — [Lenovo Press LP2226](https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu); [Together HGX B200](https://www.together.ai/gpu/nvidia-hgx-b200); [Cudo B200](https://www.cudocompute.com/products/nvidia-b200)
- B300 (Blackwell Ultra): FP64 about 1.2 to 1.3 TF, against 37 TF on B200. INT8 dense figures conflict across sources: 4.5 POPS (a technical-brief citation in an Aug 2026 audit), 187.5 TOPS (Flopper), and 0.15 POPS (DataCrunch, looks like an outlier) — [DataCrunch B300 vs B200](https://datacrunch.io/blog/nvidia-b300-vs-b200-complete-gpu-comparison-to-date); [Flopper HGX B300](https://flopper.io/system/nvidia-hgx-b300-8-gpu); [alphaXiv Aug 2026 audit](https://www.alphaxiv.org/abs/2608.11693.md); [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-shares-blackwell-ultras-secrets-nvfp4-boost-detailed-and-pcie-6-0-support)
- MI300X: FP64 vector 81.7 TF, FP64 matrix 163.4 TF, INT8 matrix 2614.9 TOPS dense (5229 sparse), 192 GB HBM3 at 5.3 TB/s — [AMD MI300X datasheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf); [AMD ROCm MI300 docs](https://rocm.docs.amd.com/en/latest/_sources/reference/gpu-arch/mi300.md); [Lenovo LP1943](https://lenovopress.lenovo.com/LP1943)
- TPU HBM and BF16/FP8 figures are in the section 1 table. Google's TPU7x page does not list INT8 TOPS for v5p, v6e or 7x — [Google Cloud TPU7x docs](https://docs.cloud.google.com/tpu/docs/tpu7x)
- CryptGPU embeds Z_2^64 ring ops in float64 kernels by splitting inputs into 4 blocks of 16 bits, which keeps pairwise products exact below 2^52 — [CryptGPU, arXiv 2104.10949](https://arxiv.org/pdf/2104.10949). Piranha instead writes custom integer GPU kernels in its "device layer" — [Piranha, USENIX Sec 2022](https://usenix.org/conference/usenixsecurity22/presentation/watson)
- Most GPUs lack 64-bit integer hardware and emulate it with several 32-bit instructions — [GME, arXiv 2309.11001](https://arxiv.org/pdf/2309.11001)
- PriX code (read-only, `prix/provider/ring.py`):
  - f64 path: 3 × 22-bit limbs, 6 DGEMMs, for K ≤ 512; 4 × 16-bit limbs, 10 DGEMMs, for K ≤ 2^21; larger K is chunked. The comment notes CrypTen needs 9 and 16 DGEMMs for the same cases.
  - int8 path: 8 balanced radix-256 digits, with digit pairs i+j<8 (36 pairs) concatenated along K into 8 GEMMs; K ≤ 2^13 per chunk. Used on TPU, and on GPUs not in the fast-FP64 allowlist (V100/A100/H100/H200/GH200/B100/B200/MI2xx/MI3xx).

### Inferences
- Effective exact 64-bit ring GEMM rates per device (peak ÷ limb work, so real rates are lower):

  | Device | f64 path (÷10) | int8 path (÷36) |
  |---|---|---|
  | H100 | 6.7 | 55 |
  | MI300X | 16.3 | 73 |
  | B200 | 3.7 | 125 |
  | B300 | 0.13 | depends on the INT8 figure, which is unresolved |

  So the int8 path is about 8x better than f64 even on H100. Whether the auto heuristic should prefer int8 on H100/B200 is worth a microbenchmark, since int8 needs digit split/recombine passes that are HBM-bound.
- B300/GB300 is not in PriX's fast-FP64 allowlist, so it correctly falls back to int8. Keep it that way.
- Memory per party for full training with Adam in Z_2^64 shares: weight + grad + m + v at 8 B each is 32 B per parameter.
  - 7B model: about 224 GB per party, which fits on one 8×H100 node (640 GB) before activations.
  - 70B model: about 2.24 TB per party, so 2 or more B200 nodes (about 1.44 to 1.5 TB each) or 4 or more H100 nodes, plus activations, plus any buffered correlated randomness (which, see section 5, can dwarf everything).

### Gaps
- No authoritative TPU INT8 TOPS were found (Google's page omits them).
- The B300 INT8 dense figure is unresolved.
- No measured end-to-end ring-GEMM TOPS for any MPC library on H100/B200 was found.

## 3. Crypto throughput: GPU AES, CPU AES-NI/VAES, NIC inline crypto, MACsec/UEC

### Takeaway
Encrypting the channel is affordable at 400G only with NIC inline crypto (ConnectX-7 crypto SKUs: IPsec/TLS AES-GCM offload, IPsec over RoCE) or link-layer MACsec. Software AES-GCM is about 14 GB/s per modern core, so 50 GB/s per 400G link costs about 4 cores and 400 GB/s per node costs about 30 cores. PriX's current Python `ssl` socket is effectively one core per stream, i.e. a few GB/s, which is 10 to 100x below the NIC. GPU AES for PRG/DPF expansion runs at roughly 1.4 to 4 Tb/s per GPU, which is comparable to or larger than the FSS key-expansion demand.

### Cited Findings
- ConnectX-7 offers inline hardware IPsec and TLS (AES-GCM 128/256) and IPsec over RoCE. Many SKUs are "crypto disabled", and the common 400G single-port OSFP card MCX75310AAS-NEAT is crypto-disabled. NVIDIA markets crypto offload "up to 400Gb/s", but I found no independent line-rate benchmark — [ConnectX-7 datasheet](https://nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf); [NVIDIA Ethernet adapters page](https://www.nvidia.com/en-us/networking/ethernet-adapters/); [Scan listing, crypto-disabled SKU](https://www.scan.co.uk/products/nvidia-connectx-7-adapter-card-400gb-s-ndr-ib-single-port-osfp-pcie-50-x16-secure-boot-no-crypto-tal)
- UEC's Transport Security Sub-layer (UET-TSS) draws on IPsec and PSP and uses AES-GCM, KDFs and replay protection. HPE contributed scalable key management from Slingshot — [SemiEngineering UET-TSS](https://semiengineering.com/ultra-ethernet-security-uet-tss-tailored-for-ai-and-hpc/); [Rambus](https://www.rambus.com/?p=66066); [UEC blog](https://ultraethernet.org/?p=800); [HPE community](https://community.hpe.com/t5/high-performance-computing/ultra-ethernet-consortium-uec-1-0-specification-launch/td-p/7244476). For an overview of MACsec/IPsec for AI fabrics see [SemiEngineering: MACsec/IPsec towards UE](https://semiengineering.com/network-security-for-ai-hpc-from-macsec-ipsec-towards-ultra-ethernet/)
- CPU AES-GCM:
  - The Linux VAES/AVX-512 AES-GCM patch (2024) roughly doubles to triples single-thread throughput over AES-NI/AVX2 on Sapphire/Emerald Rapids, and gives 45 to 65% on Ice Lake.
  - OpenSSL's AVX-512 AES-256-GCM reaches about 14,022 MB/s on 16 KB messages (CPU unspecified) and about 5.9 GB/s on 512 B messages.

  — [LKML: x86/aes-gcm VAES patch](https://lkml.iu.edu/hypermail/linux/kernel/2405.1/00132.html)
- GPU AES-128:
  - Bitsliced CTR on V100 (2019): 1.47 Tb/s.
  - Table-based on RTX 2070 Super: 878.6 Gb/s.
  - Lee et al. (IEEE ESL, Dec 2024): bitsliced CTR 9% faster than table-based on RTX 3080, and 60 Gb/s on Jetson Orin Nano.
  - Lecture-deck claims (unverified): 1623 Gb/s on RTX 3080 and 4215 Gb/s on RTX 4090.

  — [Bohrium summary of Lee et al. 2024](https://www.bohrium.com/paper-details/fast-aes-implementation-a-high-throughput-bitsliced-approach/812780983743938561-2517); [lecture deck (ulakbim)](https://acikders.ulakbim.gov.tr/mod/resource/view.php?id=463)
- PriX TCP transport: mandatory multi-host mutual TLS (`8f95eaa`, Python `ssl`, TLS ≥ 1.2, `tls=False` is an explicit recorded opt-in) with rank-bound certificates, HMAC authentication, and strict loopback validation (`PRIX_BIND_HOST`) — [`prix/communicator/tcp_communicator.py`](../../prix/communicator/tcp_communicator.py).

### Inferences
- **Per-link crypto budgets:**
  - 400G = 50 GB/s needs about 4 VAES cores (more like 8 to 10 with TCP copy overhead).
  - A node with 8 × 400G toward the peer needs about 30 to 60 cores, i.e. most of a dual-socket host. NIC/link-layer offload (IPsec over RoCE on crypto-enabled CX-7, MACsec on switch ports at the DC boundary, or UET-TSS) is the realistic path.
  - Note that in-fabric encryption with MACsec is hop-by-hop. Cross-org MPC needs end-to-end authentication bound to the party, which IPsec/TLS/PSP-style offload provides and MACsec alone does not.
- **PriX gap at scale:** the current transport is host-memory TCP+TLS through Python. Scaling to cluster parties needs:
  - GPU-direct transfers (NCCL/UCX over RoCE/IB) between paired GPUs of the two parties;
  - encryption offloaded to the NIC;
  - one stream per GPU pair, so that bandwidth scales with the GPU count.

  Without these, the per-party link is capped near one core's AES-GCM rate (a few GB/s).
- **GPU AES budget:** a 64-bit-input DCF evaluation walks about 64 levels with about 2 AES blocks each, i.e. about 2 KB of AES output per element. At about 1.5 to 4 Tb/s (about 190 to 500 GB/s) per GPU, that is about 0.1 to 0.25 G comparisons/s per GPU. Section 4 needs about 1e11 softmax-type elements per 7B step, so naive 64-bit DCF evaluation would cost minutes per step per GPU. That is why reduced-bit-width DPF/LUT protocols (SIGMA-style truncate-then-LUT) matter at training scale, and why "crypto compute" belongs in the model next to ring GEMMs.
- HMAC-SHA256 throughput was not measured. In practice AES-GCM's GMAC replaces HMAC on the data path.

### Gaps
- No datasheet number for ConnectX-7/8 IPsec sustained throughput, and no MACsec 400G/800G port specs (e.g., Spectrum-4 or Broadcom) were fetched.
- No GPU ChaCha numbers, no HMAC-SHA256 GB/s per core, and no A100/H100 AES benchmark were found.

## 4. MPC cost model (online) and per-step estimates for 125M–70B

### Takeaway
For Beaver-triple linear layers, the communication per FLOP falls as 1/d. Linear layers alone are cheap: about 5% of the bytes for a 7B model at L=2048. Per-step traffic is dominated by **nonlinearities and truncations on activation-sized and attention-sized (B·h·L²) tensors**. With FSS-style costs (about 8 B per truncation and about 24 B per nonlinear element online), a 7B step on 16k tokens moves about 6 TB per party, i.e. about 0.009 B/FLOP. That is network-bound on H100 with the int8 GEMM path at one 400G NIC per GPU (about 4x short), and about balanced at 800G per GPU. Attention-free or linear-attention variants and smaller L change the picture more than link upgrades do.

### Cited Findings
- Piranha (USENIX Security 2022) runs 2PC SecureML, 3PC Falcon and 4PC FantasticFour on GPUs. It is 16 to 48x faster than CPU versions and trains VGG16/CIFAR-10 end to end in a little over a day (about 30 h per run according to the repo) — [Piranha paper](https://usenix.org/system/files/usenixsecurity22-watson.pdf); [ePrint 2022/892](https://eprint.iacr.org/2022/892); [eScholarship](https://escholarship.org/uc/item/6pn8591j)
- Orca (IEEE S&P 2024, FSS training on GPU) reports:
  - against Piranha: 4% higher accuracy, 98x less communication and 26x faster on CIFAR-10; ranges across settings of 4 to 26x time and 39 to 98x communication;
  - 7.3x faster approximate training of large models;
  - storage of correlated randomness is the main bottleneck of FSS-on-GPU, and its protocols cut it by up to 5x.

  — [Orca ePrint 2023/206](https://eprint.iacr.org/2023/206); [MSR Orca page](https://www.microsoft.com/en-us/research/publication/orca-fss-based-secure-training-and-inference-with-gpus/)
- SIGMA (PETS 2024, FSS inference on GPU) runs Llama2-13B in 44 s and GPT-2 in 1.6 s per inference. An earlier ePrint version reported GPT-Neo-1.3B in 7.4 s — [PETS 2024 page](https://petsymposium.org/popets/2024/popets-2024-0107.php); [ePrint 2023/1269](https://eprint.iacr.org/2023/1269)
- Orca's artifact README asks for at least 500 GB of free disk for FSS keys and says end-to-end training takes "a couple of days". SIGMA's README keeps keys in CPU RAM because disk I/O for large keys is too slow — [Orca experiments README](https://github.com/mpc-msri/EzPC/blob/master/GPU-MPC/experiments/orca/README.md); [SIGMA experiments README](https://github.com/mpc-msri/EzPC/blob/master/GPU-MPC/experiments/sigma/README.md)

### Inferences

**Model, all mine, parametric.** Two parties plus a dealer, Z_2^64, 8 B per ring element (reproduced in full below).

*Matmul X(m×k)·W(k×n):*
- Each party sends E=X−A and F=W−B: 8(mk+kn) bytes per party in 1 round. The result has m·n elements.
- Compute is 2mkn FLOPs. Bytes per FLOP is 4(1/m + 1/n), about 4/d when the token count m ≫ d.
- With mask reuse across forward and backward, per linear layer per step: open X (T·k), dY (T·n) and W (k·n). In training, W changes every step, so the masked weight must be re-opened each step (8·12d² B per block). The dealer-only masked-weight trick for static inference weights does not carry over directly.

*Per transformer block per step*, with T = B·L tokens, d hidden, h heads, 4d MLP:

| Component | Bytes |
|---|---|
| Linear opens | 8·(16·T·d + 12·d²) |
| Attention matmuls (QKᵀ and AV, forward and backward) | about 8·B·(4·L·d + 2·h·L²) |
| Truncations | c_tr·(18·T·d + 12·d² + 3·B·h·L²) |
| Nonlinearities | c_nl·(10·T·d + 4·B·h·L²) — GeLU forward and backward 8Td, LayerNorm 2Td, softmax about 4 ops per score |

- I used c_tr = 8 B (one masked ring opening, FSS-style) and c_nl = 24 B (about 3 ring openings, FSS LUT/DCF-style).
- For secret-sharing (GMW/Beaver-bit) comparisons, c_nl is roughly 100 to 300 B per element (several hundred bits per comparison). That number is not sourced here.

*Compute per party:* about 2.5 ring GEMMs per secret GEMM (E·B_i + A_i·F, plus E·F at one party). That gives ring-FLOPs ≈ 2.5 × (6·N·T + 12·l·B·L²·d).

*Inputs:* L = 2048. Model shapes:

| Model | d | layers | heads |
|---|---|---|---|
| 125M | 768 | 12 | 12 |
| 1B | 2048 | 16 | 16 |
| 7B | 4096 | 32 | 32 |
| 70B | 8192 | 80 | 64 |

*Results.* Network time is per party: 400G = one NIC at 50 GB/s; 8×400G = one node at 400 GB/s. Compute time is for ONE accelerator at peak; divide by the number of GPUs per party.

| Model | Tokens per step | Online bytes per party | B/FLOP | Net @ 1×400G | Net @ 8×400G | Compute, H100 f64 | Compute, H100 int8 | Compute, B200 int8 |
|---|---|---|---|---|---|---|---|---|
| 125M | 16k | 0.74 TB | 0.061 | 15 s | 1.9 s | 4.5 s | 0.5 s | 0.2 s |
| 1B | 16k | 1.47 TB | 0.016 | 29 s | 3.7 s | 35 s | 4.2 s | 1.8 s |
| 1B | 262k | 23.4 TB | 0.016 | 468 s | 58 s | 551 s | 67 s | 30 s |
| 7B | 16k | 5.9 TB | 0.0087 | 119 s | 15 s | 256 s | 31 s | 14 s |
| 7B | 262k | 94 TB | 0.0085 | 1871 s | 234 s | 4096 s | 499 s | 220 s |
| 70B | 16k | 30 TB | 0.0046 | 605 s | 76 s | 2462 s | 300 s | 132 s |
| 70B | 262k | 468 TB | 0.0044 | 9366 s | 1171 s | 39386 s | 4800 s | 2111 s |

*Breakdown for 7B at 16k tokens:*
- nonlinearities 64% (3.8 TB);
- truncations 20%;
- attention-matmul opens 10%;
- linear-layer opens 5%, of which the W re-open is 52 GB;
- about 34 G softmax-score elements per step.

*Where the bottleneck sits.* The balance point is roughly B/FLOP × effective ring rate ÷ 2.5.
- 7B on H100 with the int8 path needs about 190 GB/s of cross-party bandwidth per GPU to keep up. That is 4x one 400G NIC (network-bound) and about 2x one 800G NIC.
- With the f64 path, it needs about 23 GB/s per GPU, so the run is compute-bound at 400G.
- 125M is strongly network-bound (B/FLOP 0.06).
- 70B is closest to balance (B/FLOP 0.0045).
- Cutting L² terms (FlashAttention-style fusion does not help MPC bytes; shorter L or ReLU/linear attention does) or c_nl moves the bottleneck the most.

*Latency (rounds).* About 40 dependent rounds per block forward and about 80 per block per step (matmul 1, truncation 1–2, GeLU 3–5, softmax 10–20 including max/exp/reciprocal, LayerNorm about 10). For 7B (32 layers), that is about 2,500 rounds per step:
- about 0.05 s in the same DC (20 µs);
- 0.25 s at 10 km metro (0.1 ms);
- 2.5 s at 100 km (1 ms);
- about 125 s across a WAN (50 ms).

Microbatch pipelining (PriX has `prix/pipeline.py`) hides latency as long as enough independent microbatches are in flight. Latency matters at WAN distances or small batches; bandwidth matters in-DC and metro.

*Within-party collectives* (tensor/data-parallel all-reduce of shares over NVLink/ICI) are plaintext-like ring additions and are 10 to 40x cheaper per byte than cross-party traffic. Use tensor parallelism inside a party and pair GPU i of party 0 with GPU i of party 1 for the MPC exchange.

### Gaps
- Not obtained: SIGMA's per-model online communication and key sizes (Table 9) and Orca's per-iteration communication and key sizes. The PDFs could not be text-extracted. The report writer should treat c_nl and c_tr as assumptions, and calibrate them from PriX's own regenerated benchmarks (committed PriX results are pre-audit and must not be cited) or from the SIGMA/Orca tables.
- No published end-to-end MPC training numbers for Transformers of 1B or more were found in this pass.

## 5. Dealer/offline bandwidth, key storage and seed compression

### Takeaway
In the dealer model, offline material is at least as large as online traffic for Beaver triples (the C correction is output-sized), and FSS keys are 1 to 2 orders of magnitude larger per element than their online cost. At training scale this means **tens to hundreds of TB per step for 7B–70B, PB per epoch**. The dealer→party link and the host-RAM/PCIe path that feeds keys to the GPU, not the party↔party link, become the binding constraint. Seed compression (one party gets only a PRG seed) roughly halves this. Generating correlations on or near the party's GPUs (a dealer co-located per party, or PCG/silent OT) is needed for this to scale.

### Cited Findings
- Orca: storing correlated randomness is the main bottleneck of GPU FSS, and its protocols cut storage by up to 5x — [Orca ePrint 2023/206](https://eprint.iacr.org/2023/206)
- Orca's artifact needs at least 500 GB for keys even for its CNN experiments. SIGMA keeps keys in CPU RAM to avoid disk I/O — [Orca README](https://github.com/mpc-msri/EzPC/blob/master/GPU-MPC/experiments/orca/README.md); [SIGMA README](https://github.com/mpc-msri/EzPC/blob/master/GPU-MPC/experiments/sigma/README.md)
- Host↔GPU path: H100 PCIe Gen5 is 128 GB/s bidirectional (about 64 GB/s each way); CX-8 hosts are PCIe Gen6 (about 384 GB/s per x16 as cited) — [H100 datasheet copy](https://openzeka.com/wp-content/uploads/2023/12/h100-datasheet-1.pdf); [FiberMall](https://www.fibermall.com/es/blog/connectx-7-vs-connectx-8.htm)
- PriX TTP derives masks and per-party root seeds from dealer PRGs (`prix/provider/ttp.py`: `_seed`, `fresh_seed`, `seed_to_key`), and offline bundles are single-use (AGENTS.md security invariants).

### Inferences
- **Beaver triples with seed compression:**
  - P0 receives a 16 B seed and expands A_0, B_0, C_0.
  - P1 receives A_1 and B_1 as a seed too, plus an explicit correction C_1 = AB − C_0 of size 8·m·n.
  - Dealer→P1 bytes per step are therefore about 8 × (sum of GEMM output sizes) ≈ 8·l·(18·T·d + 12·d² + 3·B·h·L²). For 7B at 16k tokens that is about 1 to 1.5 TB per step, the same order as the linear and truncation online bytes.
- **FSS keys:** a standard 64-bit DCF key is roughly n·(λ+n) bits ≈ 64·192 ≈ 1.5 KB per comparison (my estimate, λ=128). SIGMA-style reduced-bitwidth LUT/DPF keys are smaller, about 0.1 to 0.5 KB. With an assumed 512 B of key per nonlinear element, the dealer output per step is:

  | Model | 16k tokens | 262k tokens |
  |---|---|---|
  | 125M | 11 TB | 173 TB |
  | 1B | 21 TB | 330 TB |
  | 7B | 83 TB | 1.3 PB |
  | 70B | 0.41 PB | 6.6 PB |

  At 400 GB/s (8×400G into a node), the 7B/16k case is 200 s of key transfer per step, against 15 s of online network and 14–31 s of compute per GPU. So **offline key delivery is the dominant cost by about 10x** unless keys are (a) much smaller (Orca/SIGMA-style protocol design, small-bitwidth LUTs), (b) generated by a dealer co-located with each party, accelerated on GPU (AES at about 0.2 to 0.5 TB/s per GPU), and streamed over NVLink/PCIe rather than the WAN, or (c) replaced by PCG-based silent preprocessing.
- **Storage per epoch:** with 1e9 tokens per epoch and 16k tokens per step (61k steps), 7B would need about 5 EB of keys under these assumptions. That cannot be stored, so preprocessing has to be streamed just-in-time, with the offline phase pipelined one or a few steps ahead. Dealer RAM buffers then need about 1 to 2 steps × 83 TB, which also exceeds host RAM (1 to 4 TB per node).

  Conclusion: at 7B and above, either the key size per nonlinear element must fall to about 10 to 50 B, or the nonlinearity count must fall (shorter L, cheaper attention). This is the key open design question for "PriX at scale".
- PriX's single-use bundle and record/replay design maps onto this as a streaming producer/consumer per step. Seeds keep P0's stream near zero, so the dealer→P1 link carries essentially all of it.

### Gaps
- No published measurements of DCF/DPF key sizes per element from SIGMA/Orca were extracted, and PriX's own key-size accounting was not checked.
- No sources on PCG/silent-OT throughput on GPU were gathered (outside this pass).
- The 512 B per element and 24 B per element assumptions dominate the conclusions and should be replaced with measured PriX numbers per method.
