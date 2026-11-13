// CPU benchmark harness for unmodified SIGMA (EzPC GPU-MPC/ext/sytorch + ext/llama).
// Runs one party per process (1=DEALER, 2=SERVER, 3=CLIENT) over TCP loopback
// using SIGMA's exact C++/OpenMP/AES-NI/Eigen protocols (LlamaTransformer<u64>).

#include <sytorch/backend/llama_extended.h>
#include <sytorch/backend/llama_transformer.h>
#include <sytorch/layers/layers.h>
#include <sytorch/module.h>
#include <llama/api.h>
#include <llama/comms.h>
#include <llama/input_prng.h>
#include <llama/stats.h>
#include <llama/utils.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

u64 mask_bw(int bw) {
    return (bw >= 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
}

u64 float_to_ring(double v, int scale, int bw) {
    const double scaled = std::ldexp(v, scale);
    const i64 s = static_cast<i64>(std::llround(scaled));
    return static_cast<u64>(s) & mask_bw(bw);
}

i64 ring_to_i64(u64 x, int bw) {
    x &= mask_bw(bw);
    if (bw < 64) {
        const u64 sign_bit = 1ULL << (bw - 1);
        if (x & sign_bit) {
            return static_cast<i64>(x - (1ULL << bw));
        }
    }
    return static_cast<i64>(x);
}

std::vector<float> read_f32_file(const std::string& path, std::size_t expected) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("failed to open float32 file: " + path);
    }
    f.seekg(0, std::ios::end);
    const std::size_t bytes = static_cast<std::size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    const std::size_t count = bytes / sizeof(float);
    if (expected != 0 && count != expected) {
        std::ostringstream oss;
        oss << path << ": expected " << expected << " float32s, got " << count;
        throw std::runtime_error(oss.str());
    }
    std::vector<float> buf(count);
    if (count > 0) {
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(float)));
    }
    return buf;
}

void write_i64_file(const std::string& path, const u64* data, std::size_t count, int bw) {
    std::vector<i64> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = ring_to_i64(data[i], bw);
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("failed to write output file: " + path);
    }
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(count * sizeof(i64)));
}

class SigmaCpuBackend : public LlamaTransformer<u64> {
public:
    char* key_buf_base = nullptr;

    void init_custom(int party, const std::string& ip, int port, const std::string& key_dir) {
        this->initPrngs();
        const std::string srv_path = key_dir + "/server.dat";
        const std::string cli_path = key_dir + "/client.dat";
        if (party == DEALER) {
            LlamaConfig::server = new Peer(srv_path);
            LlamaConfig::client = new Peer(cli_path);
        } else if (party == SERVER) {
            this->_kBuf = readFile(srv_path);
            this->key_buf_base = this->_kBuf;
            LlamaConfig::dealer = new Dealer(&this->_kBuf);
            LlamaConfig::client = waitForPeer(port);
            LlamaConfig::peer = LlamaConfig::client;
        } else if (party == CLIENT) {
            this->_kBuf = readFile(cli_path);
            this->key_buf_base = this->_kBuf;
            LlamaConfig::dealer = new Dealer(&this->_kBuf);
            LlamaConfig::server = new Peer(ip, port);
            LlamaConfig::peer = LlamaConfig::server;
        } else {
            throw std::runtime_error("invalid party (must be 1=DEALER, 2=SERVER, 3=CLIENT)");
        }
        input_prng_init();
    }
};

template <typename T>
class BertFFN : public SytorchModule<T> {
public:
    using SytorchModule<T>::gelu;
    FC<T>* up;
    FC<T>* down;

    BertFFN(u64 in, u64 hidden) {
        up = new FC<T>(in, hidden, true);
        down = new FC<T>(hidden, in, true);
    }

    Tensor<T>& _forward(Tensor<T>& input) override {
        return down->forward(gelu(up->forward(input)));
    }
};

template <typename T>
class BertMHA : public SytorchModule<T> {
public:
    using SytorchModule<T>::split;
    using SytorchModule<T>::view;
    using SytorchModule<T>::transpose;
    using SytorchModule<T>::matmul;
    using SytorchModule<T>::scalarmul;
    using SytorchModule<T>::softmax;
    using SytorchModule<T>::concat;

    FC<T>* c_attn;
    FC<T>* c_proj;
    u64 n_heads;
    u64 n_embd;

    BertMHA(u64 n_heads, u64 n_embd) : n_heads(n_heads), n_embd(n_embd) {
        always_assert(n_embd % n_heads == 0);
        c_attn = new FC<T>(n_embd, 3 * n_embd, true);
        c_proj = new FC<T>(n_embd, n_embd, true);
    }

    Tensor<T>& _forward(Tensor<T>& input) override {
        auto& x = c_attn->forward(input);
        auto& qkv_heads = split(x, 3);
        auto& q_heads = view(qkv_heads, 0);
        auto& k_heads = view(qkv_heads, 1);
        auto& v_heads = view(qkv_heads, 2);
        auto& qs = split(q_heads, n_heads);
        auto& ks = split(k_heads, n_heads);
        auto& vs = split(v_heads, n_heads);

        const double divisor = 1.0 / std::sqrt(double(n_embd) / double(n_heads));
        std::vector<Tensor<T>*> qks_sm_vs;
        for (u64 i = 0; i < n_heads; ++i) {
            auto& q = view(qs, i);
            auto& k = view(ks, i);
            auto& v = view(vs, i);
            auto& kt = transpose(k);
            auto& qk = matmul(q, kt);
            auto& qks = scalarmul(qk, divisor);
            auto& qks_sm = softmax(qks);
            auto& qks_sm_v = matmul(qks_sm, v);
            qks_sm_vs.push_back(&qks_sm_v);
        }
        auto& qks_sm_vs_cat = concat(qks_sm_vs);
        return c_proj->forward(qks_sm_vs_cat);
    }
};

template <typename T>
class BertBlock : public SytorchModule<T> {
public:
    using SytorchModule<T>::add;
    BertMHA<T>* attn;
    BertFFN<T>* ffn;
    LayerNorm<T>* ln0;
    LayerNorm<T>* ln1;

    BertBlock(u64 n_heads, u64 n_embd) {
        attn = new BertMHA<T>(n_heads, n_embd);
        ffn = new BertFFN<T>(n_embd, 4 * n_embd);
        ln0 = new LayerNorm<T>(n_embd);
        ln1 = new LayerNorm<T>(n_embd);
    }

    Tensor<T>& _forward(Tensor<T>& input) override {
        auto& attn_out = attn->forward(input);
        auto& add0_out = add(attn_out, input);
        auto& ln0_out = ln0->forward(add0_out);
        auto& ffn_out = ffn->forward(ln0_out);
        auto& add1_out = add(ffn_out, ln0_out);
        return ln1->forward(add1_out);
    }
};

template <typename T>
class BertEncoder : public SytorchModule<T> {
public:
    std::vector<BertBlock<T>*> blocks;

    BertEncoder(u64 n_layers, u64 n_heads, u64 n_embd) {
        for (u64 i = 0; i < n_layers; ++i) {
            blocks.push_back(new BertBlock<T>(n_heads, n_embd));
        }
    }

    Tensor<T>& _forward(Tensor<T>& input) override {
        Tensor<T>* x = &input;
        for (auto* b : blocks) {
            x = &b->forward(*x);
        }
        return *x;
    }
};

template <typename T>
class Gpt2MHA : public SytorchModule<T> {
public:
    using SytorchModule<T>::split;
    using SytorchModule<T>::view;
    using SytorchModule<T>::transpose;
    using SytorchModule<T>::matmul;
    using SytorchModule<T>::matmul_triangular;
    using SytorchModule<T>::scalardiv;
    using SytorchModule<T>::softmax_triangular;
    using SytorchModule<T>::concat;

    FC<T>* c_attn;
    FC<T>* c_proj;
    u64 n_heads;
    u64 n_embd;

    Gpt2MHA(u64 n_heads, u64 n_embd) : n_heads(n_heads), n_embd(n_embd) {
        always_assert(n_embd % n_heads == 0);
        c_attn = new FC<T>(n_embd, 3 * n_embd, true);
        c_proj = new FC<T>(n_embd, n_embd, true);
    }

    Tensor<T>& _forward(Tensor<T>& input) override {
        auto& x = c_attn->forward(input);
        auto& qkv_heads = split(x, 3);
        auto& q_heads = view(qkv_heads, 0);
        auto& k_heads = view(qkv_heads, 1);
        auto& v_heads = view(qkv_heads, 2);
        auto& qs = split(q_heads, n_heads);
        auto& ks = split(k_heads, n_heads);
        auto& vs = split(v_heads, n_heads);

        const double divisor = std::sqrt(double(n_embd) / double(n_heads));
        std::vector<Tensor<T>*> qks_sm_vs;
        for (u64 i = 0; i < n_heads; ++i) {
            auto& q = view(qs, i);
            auto& k = view(ks, i);
            auto& v = view(vs, i);
            auto& kt = transpose(k);
            auto& qk = matmul_triangular(q, kt);
            auto& qks = scalardiv(qk, divisor);
            auto& qks_sm = softmax_triangular(qks);
            auto& qks_sm_v = matmul(qks_sm, v);
            qks_sm_vs.push_back(&qks_sm_v);
        }
        auto& qks_sm_vs_cat = concat(qks_sm_vs);
        return c_proj->forward(qks_sm_vs_cat);
    }
};

template <typename T>
class Gpt2Block : public SytorchModule<T> {
public:
    using SytorchModule<T>::add;
    Gpt2MHA<T>* attn;
    BertFFN<T>* ffn;
    LayerNorm<T>* ln0;
    LayerNorm<T>* ln1;

    Gpt2Block(u64 n_heads, u64 n_embd) {
        attn = new Gpt2MHA<T>(n_heads, n_embd);
        ffn = new BertFFN<T>(n_embd, 4 * n_embd);
        ln0 = new LayerNorm<T>(n_embd);
        ln1 = new LayerNorm<T>(n_embd);
    }

    Tensor<T>& _forward(Tensor<T>& input) override {
        auto& ln0_out = ln0->forward(input);
        auto& attn_out = attn->forward(ln0_out);
        auto& attn_add = add(attn_out, input);
        auto& ln1_out = ln1->forward(attn_add);
        auto& ffn_out = ffn->forward(ln1_out);
        return add(ffn_out, attn_add);
    }
};

template <typename T>
class Gpt2Decoder : public SytorchModule<T> {
public:
    std::vector<Gpt2Block<T>*> blocks;

    Gpt2Decoder(u64 n_layers, u64 n_heads, u64 n_embd) {
        for (u64 i = 0; i < n_layers; ++i) {
            blocks.push_back(new Gpt2Block<T>(n_heads, n_embd));
        }
    }

    Tensor<T>& _forward(Tensor<T>& input) override {
        Tensor<T>* x = &input;
        for (auto* b : blocks) {
            x = &b->forward(*x);
        }
        return *x;
    }
};

template <typename T>
void load_weights_safe(SytorchModule<T>& net, const std::string& path, int scale, int bw) {
    const auto floats = read_f32_file(path, 0);
    std::size_t idx = 0;
    for (auto* node : net.allNodesInExecutionOrder) {
        auto* layer = node->layer;
        auto weights = layer->getweights();
        for (u64 j = 0; j < weights.size; ++j) {
            always_assert(idx < floats.size());
            weights.data[j] = float_to_ring(floats[idx++], scale, bw);
        }
        auto bias = layer->getbias();
        if (layer->useBias) {
            for (u64 j = 0; j < bias.size; ++j) {
                always_assert(idx < floats.size());
                bias.data[j] = float_to_ring(floats[idx++], 2 * scale, bw);
            }
        } else {
            bias.zero();
        }
    }
    always_assert(idx == floats.size());
}

struct Options {
    std::string op;
    int party = 0;
    std::string ip = "127.0.0.1";
    int port = 43100;
    int threads = 4;
    u64 n = 65536;
    u64 seq = 128;
    u64 layers = 1;
    int bw = -1;
    int scale = 12;
    std::string key_dir;
    std::string in_file;
    std::string w_file;
    std::string out_file;
};

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--op") && i + 1 < argc) opt.op = argv[++i];
        else if (!std::strcmp(argv[i], "--party") && i + 1 < argc) opt.party = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ip") && i + 1 < argc) opt.ip = argv[++i];
        else if (!std::strcmp(argv[i], "--port") && i + 1 < argc) opt.port = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) opt.threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) opt.n = std::stoull(argv[++i]);
        else if (!std::strcmp(argv[i], "--seq") && i + 1 < argc) opt.seq = std::stoull(argv[++i]);
        else if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) opt.layers = std::stoull(argv[++i]);
        else if (!std::strcmp(argv[i], "--bw") && i + 1 < argc) opt.bw = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--scale") && i + 1 < argc) opt.scale = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--key-dir") && i + 1 < argc) opt.key_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--in-file") && i + 1 < argc) opt.in_file = argv[++i];
        else if (!std::strcmp(argv[i], "--w-file") && i + 1 < argc) opt.w_file = argv[++i];
        else if (!std::strcmp(argv[i], "--out-file") && i + 1 < argc) opt.out_file = argv[++i];
        else {
            std::cerr << "unknown argument: " << argv[i] << "\n";
            std::exit(2);
        }
    }
    if (opt.op.empty() || opt.party < 1 || opt.party > 3 || opt.key_dir.empty()) {
        std::cerr << "usage: bench_sigma_cpu --op OP --party 1|2|3 --key-dir DIR ...\n";
        std::exit(2);
    }
    if (opt.bw < 0) {
        opt.bw = (opt.op == "bert_tiny") ? 37 : 50;
    }
    return opt;
}

template <typename ModuleT>
void run_model(
    ModuleT& net,
    SigmaCpuBackend* llama,
    const Options& opt,
    u64 n_seq,
    u64 n_embd,
    double& eval_ms,
    u64& rounds,
    u64& bytes_sent_1p,
    u64& bytes_recv_1p,
    u64& input_online_bytes
) {
    Tensor<u64> input({n_seq, n_embd});
    input.zero();
    net.init(opt.scale, input);
    net.setBackend(llama);
    net.optimize();
    net.zero();

    if (opt.party == SERVER && !opt.w_file.empty()) {
        load_weights_safe(net, opt.w_file, opt.scale, opt.bw);
    }
    if (opt.party == CLIENT && !opt.in_file.empty()) {
        const auto xs = read_f32_file(opt.in_file, n_seq * n_embd);
        for (std::size_t i = 0; i < xs.size(); ++i) {
            input.data[i] = float_to_ring(xs[i], opt.scale, opt.bw);
        }
    }

    llama->initializeInferencePartyA(net.root);
    llama->initializeInferencePartyB(input);

    llama::start();
    const auto t0 = std::chrono::steady_clock::now();
    auto& out = net.forward(input);
    const auto t1 = std::chrono::steady_clock::now();
    eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (opt.party != DEALER) {
        rounds = static_cast<u64>(numRounds);
        bytes_sent_1p = LlamaConfig::peer->bytesSent();
        bytes_recv_1p = LlamaConfig::peer->bytesReceived();
        input_online_bytes = inputOnlineComm;
    }
    llama::end();
    llama->outputA(out);
    if (opt.party == CLIENT && !opt.out_file.empty()) {
        write_i64_file(opt.out_file, out.data, out.size(), opt.bw);
    }
}

}  // namespace

int main(int argc, char** argv) {
    sytorch_init();
    const Options opt = parse_args(argc, argv);

    omp_set_num_threads(opt.threads);
    LlamaConfig::bitlength = opt.bw;
    LlamaConfig::party = opt.party;
    LlamaConfig::num_threads = opt.threads;
    LlamaConfig::stochasticT = false;
    LlamaConfig::stochasticRT = false;

    std::filesystem::create_directories(opt.key_dir);

    auto* llama = new SigmaCpuBackend();
    std::srand(1);
    llama->init_custom(opt.party, opt.ip, opt.port, opt.key_dir);

    double eval_ms = 0.0;
    u64 rounds = 0;
    u64 bytes_sent_1p = 0;
    u64 bytes_recv_1p = 0;
    u64 input_online_bytes = 0;

    if (opt.op == "gelu" || opt.op == "silu" || opt.op == "relu" || opt.op == "ars" || opt.op == "gelu_128x3072") {
        const u64 n = (opt.op == "gelu_128x3072") ? (128ULL * 3072ULL) : opt.n;
        Tensor<u64> input({n});
        Tensor<u64> output({n});
        input.zero();
        output.zero();
        if (opt.party == CLIENT && !opt.in_file.empty()) {
            const int in_scale = (opt.op == "ars") ? (2 * opt.scale) : opt.scale;
            const auto xs = read_f32_file(opt.in_file, n);
            for (u64 i = 0; i < n; ++i) {
                input.data[i] = float_to_ring(xs[i], in_scale, opt.bw);
            }
        }
        llama->initializeInferencePartyB(input);

        llama::start();
        const auto t0 = std::chrono::steady_clock::now();
        if (opt.op == "gelu" || opt.op == "gelu_128x3072") {
            llama->gelu(input, output, opt.scale, 0);
        } else if (opt.op == "silu") {
            llama->silu(input, output, opt.scale, 0);
        } else if (opt.op == "relu") {
            SlothRelu(static_cast<int>(n), opt.bw, input.data, output.data, "ReLU::");
        } else {
            llama->truncate(input.data, output.data, opt.scale, n, 0);
        }
        const auto t1 = std::chrono::steady_clock::now();
        eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (opt.party != DEALER) {
            rounds = static_cast<u64>(numRounds);
            bytes_sent_1p = LlamaConfig::peer->bytesSent();
            bytes_recv_1p = LlamaConfig::peer->bytesReceived();
            input_online_bytes = inputOnlineComm;
        }
        llama::end();
        llama->outputA(output);
        if (opt.party == CLIENT && !opt.out_file.empty()) {
            write_i64_file(opt.out_file, output.data, n, opt.bw);
        }
    } else if (opt.op == "mul") {
        const u64 n = opt.n;
        Tensor<u64> a({n}), b({n}), out({n});
        a.zero();
        b.zero();
        out.zero();
        if (opt.party == CLIENT && !opt.in_file.empty()) {
            const auto xs = read_f32_file(opt.in_file, 2 * n);
            for (u64 i = 0; i < n; ++i) {
                a.data[i] = float_to_ring(xs[i], opt.scale, opt.bw);
                b.data[i] = float_to_ring(xs[n + i], opt.scale, opt.bw);
            }
        }
        llama->initializeInferencePartyB(a);
        llama->initializeInferencePartyB(b);

        llama::start();
        const auto t0 = std::chrono::steady_clock::now();
        llama->mul(a, b, out);
        llama->truncate(out.data, out.data, opt.scale, n, 0);
        const auto t1 = std::chrono::steady_clock::now();
        eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (opt.party != DEALER) {
            rounds = static_cast<u64>(numRounds);
            bytes_sent_1p = LlamaConfig::peer->bytesSent();
            bytes_recv_1p = LlamaConfig::peer->bytesReceived();
            input_online_bytes = inputOnlineComm;
        }
        llama::end();
        llama->outputA(out);
        if (opt.party == CLIENT && !opt.out_file.empty()) {
            write_i64_file(opt.out_file, out.data, n, opt.bw);
        }
    } else if (opt.op == "matmul") {
        const u64 m = opt.n;
        Tensor<u64> a({m, m}), b({m, m}), c({m, m});
        a.zero();
        b.zero();
        c.zero();
        if (opt.party == CLIENT && !opt.in_file.empty()) {
            const auto xs = read_f32_file(opt.in_file, 2 * m * m);
            for (u64 i = 0; i < m * m; ++i) {
                a.data[i] = float_to_ring(xs[i], opt.scale, opt.bw);
                b.data[i] = float_to_ring(xs[m * m + i], opt.scale, opt.bw);
            }
        }
        llama->initializeInferencePartyB(a);
        llama->initializeInferencePartyB(b);

        auto a_2d = a.as_2d();
        auto b_2d = b.as_2d();
        auto c_2d = c.as_2d();
        llama::start();
        const auto t0 = std::chrono::steady_clock::now();
        llama->matmul(a_2d, b_2d, c_2d);
        llama->truncate(c.data, c.data, opt.scale, m * m, 0);
        const auto t1 = std::chrono::steady_clock::now();
        eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (opt.party != DEALER) {
            rounds = static_cast<u64>(numRounds);
            bytes_sent_1p = LlamaConfig::peer->bytesSent();
            bytes_recv_1p = LlamaConfig::peer->bytesReceived();
            input_online_bytes = inputOnlineComm;
        }
        llama::end();
        llama->outputA(c);
        if (opt.party == CLIENT && !opt.out_file.empty()) {
            write_i64_file(opt.out_file, c.data, m * m, opt.bw);
        }
    } else if (opt.op == "softmax_12x128x128") {
        const u64 s1 = 12 * 128;
        const u64 s2 = 128;
        Tensor<u64> input({s1, s2});
        Tensor<u64> output({s1, s2});
        input.zero();
        output.zero();
        if (opt.party == CLIENT && !opt.in_file.empty()) {
            const auto xs = read_f32_file(opt.in_file, s1 * s2);
            for (u64 i = 0; i < s1 * s2; ++i) {
                input.data[i] = float_to_ring(xs[i], opt.scale, opt.bw);
            }
        }
        llama->initializeInferencePartyB(input);

        llama::start();
        const auto t0 = std::chrono::steady_clock::now();
        llama->softmax(input, output, opt.scale, 0);
        const auto t1 = std::chrono::steady_clock::now();
        eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (opt.party != DEALER) {
            rounds = static_cast<u64>(numRounds);
            bytes_sent_1p = LlamaConfig::peer->bytesSent();
            bytes_recv_1p = LlamaConfig::peer->bytesReceived();
            input_online_bytes = inputOnlineComm;
        }
        llama::end();
        llama->outputA(output);
        if (opt.party == CLIENT && !opt.out_file.empty()) {
            write_i64_file(opt.out_file, output.data, s1 * s2, opt.bw);
        }
    } else if (opt.op == "layernorm_128x768") {
        const u64 s1 = 128;
        const u64 s2 = 768;
        Tensor<u64> input({s1, s2});
        Tensor<u64> output({s1, s2});
        Tensor1D<u64> A(s2);
        Tensor1D<u64> B(s2);
        input.zero();
        output.zero();
        A.fill(0);
        B.fill(0);
        if (opt.party == SERVER) {
            if (!opt.w_file.empty()) {
                const auto wb = read_f32_file(opt.w_file, 2 * s2);
                for (u64 i = 0; i < s2; ++i) {
                    A.data[i] = float_to_ring(wb[i], opt.scale, opt.bw);
                    B.data[i] = float_to_ring(wb[s2 + i], 2 * opt.scale, opt.bw);
                }
            } else {
                A.fill(1ULL << opt.scale);
            }
        }
        if (opt.party == CLIENT && !opt.in_file.empty()) {
            const auto xs = read_f32_file(opt.in_file, s1 * s2);
            for (u64 i = 0; i < s1 * s2; ++i) {
                input.data[i] = float_to_ring(xs[i], opt.scale, opt.bw);
            }
        }
        auto A_nd = A.as_nd();
        auto B_nd = B.as_nd();
        llama->inputA(A_nd);
        llama->inputA(B_nd);
        llama->initializeInferencePartyB(input);

        llama::start();
        const auto t0 = std::chrono::steady_clock::now();
        llama->layernorm(A, B, input, output, opt.scale);
        const auto t1 = std::chrono::steady_clock::now();
        eval_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (opt.party != DEALER) {
            rounds = static_cast<u64>(numRounds);
            bytes_sent_1p = LlamaConfig::peer->bytesSent();
            bytes_recv_1p = LlamaConfig::peer->bytesReceived();
            input_online_bytes = inputOnlineComm;
        }
        llama::end();
        llama->outputA(output);
        if (opt.party == CLIENT && !opt.out_file.empty()) {
            write_i64_file(opt.out_file, output.data, s1 * s2, opt.bw);
        }
    } else if (opt.op == "bert_tiny") {
        BertEncoder<u64> net(opt.layers, 2, 128);
        run_model(net, llama, opt, opt.seq, 128, eval_ms, rounds, bytes_sent_1p, bytes_recv_1p, input_online_bytes);
    } else if (opt.op == "bert_base") {
        BertEncoder<u64> net(opt.layers, 12, 768);
        run_model(net, llama, opt, opt.seq, 768, eval_ms, rounds, bytes_sent_1p, bytes_recv_1p, input_online_bytes);
    } else if (opt.op == "bert_large") {
        BertEncoder<u64> net(opt.layers, 16, 1024);
        run_model(net, llama, opt, opt.seq, 1024, eval_ms, rounds, bytes_sent_1p, bytes_recv_1p, input_online_bytes);
    } else if (opt.op == "gpt2") {
        Gpt2Decoder<u64> net(opt.layers, 12, 768);
        run_model(net, llama, opt, opt.seq, 768, eval_ms, rounds, bytes_sent_1p, bytes_recv_1p, input_online_bytes);
    } else {
        std::cerr << "unknown --op: " << opt.op << "\n";
        return 2;
    }

    llama->finalize();

    u64 server_key_bytes = 0;
    u64 client_key_bytes = 0;
    std::error_code ec;
    const auto srv_sz = std::filesystem::file_size(opt.key_dir + "/server.dat", ec);
    if (!ec) server_key_bytes = static_cast<u64>(srv_sz);
    const auto cli_sz = std::filesystem::file_size(opt.key_dir + "/client.dat", ec);
    if (!ec) client_key_bytes = static_cast<u64>(cli_sz);

    std::cout << "{\"sigma_cpu_result\":{"
              << "\"op\":\"" << opt.op << "\","
              << "\"party\":" << opt.party << ","
              << "\"bw\":" << opt.bw << ","
              << "\"scale\":" << opt.scale << ","
              << "\"threads\":" << opt.threads << ","
              << "\"eval_ms\":" << eval_ms << ","
              << "\"rounds\":" << rounds << ","
              << "\"bytes_sent_1p\":" << bytes_sent_1p << ","
              << "\"bytes_recv_1p\":" << bytes_recv_1p << ","
              << "\"bytes_bidir\":" << (bytes_sent_1p + bytes_recv_1p) << ","
              << "\"input_online_bytes\":" << input_online_bytes << ","
              << "\"server_key_bytes\":" << server_key_bytes << ","
              << "\"client_key_bytes\":" << client_key_bytes << ","
              << "\"key_bytes_1p\":" << std::max(server_key_bytes, client_key_bytes)
              << "}}\n";
    return 0;
}
