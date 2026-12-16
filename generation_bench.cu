// Generation benchmark (Milestone 3): the KV-cached generation speed of the
// kernels in kernels/, which the final implementation is graded on
// (M3_README.md), for each pair of prompt and generation lengths.
//
// Every run is a greedy generation of a batch of one sequence, without EOS,
// timed on the host after each new token is chosen. Choosing a token copies
// it to the host, which waits for all work queued before it, so the times
// include all of it:
// - prefill: prompt tokens per second until the first new token is chosen,
//   which includes the prompt's forward pass, the LM head and the choice;
// - decode: the new tokens after the first, per second from the first to the
//   last.
// Each configuration runs once untimed, then --repeats times, each run on
// another prompt of the same length, so that no run can reuse another's
// results. The prompts are random tokens. The table reports the median, the
// fastest and the slowest run. A check run then repeats the first timed
// generation, records its logits and compares them with an uncached forward
// pass over the same tokens: every step's KL divergence must stay within
// kKlLimit, and a configuration that fails the check earns no performance
// points. --uncached adds one uncached generation per configuration and its
// decode speed, for comparison.
//
// The KV-cache state is that of kernels/attention_kv_cache_template.cuh, as
// in verify_kv_cache.cu: the benchmark frees g_kv_cache before each
// configuration and keeps it between the configuration's runs. Uncached
// forward passes run on the sequence padded with zeros to a multiple of
// kPadTokens, which leaves the logits of the real tokens unchanged.
//
// Usage: ./generation_bench [--prompt-lengths N...] [--generation-lengths N...]
//                           [--repeats N] [--uncached] [--csv]

#include "gpt2.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

const char* kCheckpoint = "/work/hdd/bche/Project_GPT/gpt2_124M.bin";

const char* kUsage = R"(usage: ./generation_bench [options]

Times KV-cached generation of one sequence: prefill and decode tokens per second.

  --prompt-lengths N...      prompt tokens (256 768)
  --generation-lengths N...  new tokens, at least 2 (64)
  --repeats N                timed runs per configuration (5)
  --uncached                 also time one uncached generation per configuration
  --csv                      print comma-separated values instead of a table
Lists take values separated by spaces. A prompt and its new tokens must fit in
the model's 1024 positions. The exit status is 1 if a configuration fails its
check against an uncached forward pass.
)";

// Uncached forward passes run on this many tokens or a multiple of it.
constexpr int kPadTokens = 64;
// The check: at every step, KL(P_uncached || P_cached) of the two paths'
// next-token distributions must stay within this. A KL ignores the noise in
// the logits of improbable tokens.
constexpr double kKlLimit = 0.1;

struct Options {
    std::vector<int> prompt_lengths{256, 768};
    std::vector<int> generation_lengths{64};
    int repeats = 5;
    bool uncached = false;
    bool csv = false;
};

[[noreturn]] void fail(const std::string& message) {
    fprintf(stderr, "generation_bench: %s\n", message.c_str());
    exit(EXIT_FAILURE);
}

int parse_integer(const char* text, const char* option) {
    char* end = nullptr;
    const long value = strtol(text, &end, 10);
    if (end == text || *end != '\0') fail(std::string(option) + " takes integers, not " + text);
    return static_cast<int>(value);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        const auto list = [&](std::vector<int>& values) {
            values.clear();
            while (i + 1 < argc && strncmp(argv[i + 1], "--", 2) != 0)
                values.push_back(parse_integer(argv[++i], option.c_str()));
            if (values.empty()) fail(option + " needs at least one value");
        };
        if (option == "--prompt-lengths") list(options.prompt_lengths);
        else if (option == "--generation-lengths") list(options.generation_lengths);
        else if (option == "--repeats") {
            if (i + 1 >= argc) fail("--repeats needs a value");
            options.repeats = parse_integer(argv[++i], "--repeats");
        } else if (option == "--uncached") options.uncached = true;
        else if (option == "--csv") options.csv = true;
        else if (option == "--help") {
            printf("%s", kUsage);
            exit(EXIT_SUCCESS);
        } else {
            fprintf(stderr, "%s", kUsage);
            fail("unknown option " + option);
        }
    }
    for (const int tokens : options.prompt_lengths)
        if (tokens < 1) fail("--prompt-lengths must be positive");
    for (const int tokens : options.generation_lengths)
        if (tokens < 2) fail("--generation-lengths must be at least 2, to time decode steps");
    if (options.repeats < 1) fail("--repeats must be positive");
    return options;
}

int padded(int tokens) { return (tokens + kPadTokens - 1) / kPadTokens * kPadTokens; }

// The activations of a forward pass over one sequence of T tokens, laid out
// by gpt2.cuh.
struct Activations {
    ActivationTensors acts;
    size_t sizes[NUM_ACTIVATION_TENSORS];
    float* memory;
    Activations(const GPT2Config& config, int T) {
        fill_in_activation_sizes(sizes, 1, T, config);
        memory = malloc_and_point_activations(&acts, sizes);
    }
    ~Activations() { cudaFree(memory); }
    Activations(const Activations&) = delete;
    Activations& operator=(const Activations&) = delete;
};

// The forward pass of gpt2_forward (gpt2.cuh) over T tokens already on the
// device, at positions start to start + T - 1, as in verify_kv_cache.cu.
void forward(GPT2& model, ActivationTensors& acts, const int* tokens, int T, int start) {
    const int B = 1;
    const int Vp = model.config.padded_vocab_size;
    const int L = model.config.num_layers;
    const int NH = model.config.num_heads;
    const int C = model.config.channels;
    ParameterTensors params = model.params;
    float* residual;
    encoder_forward(acts.encoded, tokens, params.wte, params.wpe + (size_t)start * C, B, T, C);

    for (int l = 0; l < L; l++) {
        residual = l == 0 ? acts.encoded : acts.residual3 + (l-1) * B * T * C;

        float* l_ln1w = params.ln1w + l * C;
        float* l_ln1b = params.ln1b + l * C;
        float* l_qkvw = params.qkvw + l * 3*C * C;
        float* l_qkvb = params.qkvb + l * 3*C;
        float* l_attprojw = params.attprojw + l * C * C;
        float* l_attprojb = params.attprojb + l * C;
        float* l_ln2w = params.ln2w + l * C;
        float* l_ln2b = params.ln2b + l * C;
        float* l_fcw = params.fcw + l * 4*C * C;
        float* l_fcb = params.fcb + l * 4*C;
        float* l_fcprojw = params.fcprojw + l * C * 4*C;
        float* l_fcprojb = params.fcprojb + l * C;

        float* l_ln1 = acts.ln1 + l * B * T * C;
        float* l_ln1_mean = acts.ln1_mean;
        float* l_ln1_rstd = acts.ln1_rstd;
        float* l_qkvr = acts.qkvr + l * B * T * 3*C;
        float* l_atty = acts.atty + l * B * T * C;
        float* l_att = acts.att + l * B * NH * T * T;
        float* l_attproj = acts.attproj + l * B * T * C;
        float* l_residual2 = acts.residual2 + l * B * T * C;
        float* l_ln2 = acts.ln2 + l * B * T * C;
        float* l_ln2_mean = acts.ln2_mean;
        float* l_ln2_rstd = acts.ln2_rstd;
        float* l_fch = acts.fch + l * B * T * 4*C;
        float* l_fch_gelu = acts.fch_gelu + l * B * T * 4*C;
        float* l_fcproj = acts.fcproj + l * B * T * C;
        float* l_residual3 = acts.residual3 + l * B * T * C;
        float* scratch = acts.output;

        layernorm_forward(l_ln1, l_ln1_mean, l_ln1_rstd, residual, l_ln1w, l_ln1b, B, T, C);
        matmul_forward(scratch, l_ln1, l_qkvw, l_qkvb, B, T, C, 3*C);
        attention_forward(l_atty, l_qkvr, l_att, scratch, B, T, C, NH);
        matmul_forward(l_attproj, l_atty, l_attprojw, l_attprojb, B, T, C, C);
        residual_forward(l_residual2, residual, l_attproj, B*T*C);
        layernorm_forward(l_ln2, l_ln2_mean, l_ln2_rstd, l_residual2, l_ln2w, l_ln2b, B, T, C);
        matmul_forward(l_fch, l_ln2, l_fcw, l_fcb, B, T, C, 4*C);
        gelu_forward(l_fch_gelu, l_fch, B*T*4*C);
        matmul_forward(l_fcproj, l_fch_gelu, l_fcprojw, l_fcprojb, B, T, 4*C, C);
        residual_forward(l_residual3, l_residual2, l_fcproj, B*T*C);
    }

    residual = acts.residual3 + (L-1) * B * T * C;
    layernorm_forward(acts.lnf, acts.lnf_mean, acts.lnf_rstd, residual, params.lnfw, params.lnfb, B, T, C);
    matmul_forward(acts.output, acts.lnf, params.wte, NULL, B, T, C, Vp);
}

// The greedy choice: the first token with the largest logit, written to
// *token. One block of 1024 threads.
__global__ void argmax_kernel(int* token, const float* logits, int V) {
    __shared__ float best_logit[1024];
    __shared__ int best_token[1024];
    float logit = -INFINITY;
    int choice = V;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        if (logits[i] > logit) {
            logit = logits[i];
            choice = i;
        }
    }
    best_logit[threadIdx.x] = logit;
    best_token[threadIdx.x] = choice;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            const float other = best_logit[threadIdx.x + stride];
            const int other_token = best_token[threadIdx.x + stride];
            if (other > best_logit[threadIdx.x] ||
                (other == best_logit[threadIdx.x] && other_token < best_token[threadIdx.x])) {
                best_logit[threadIdx.x] = other;
                best_token[threadIdx.x] = other_token;
            }
        }
        __syncthreads();
    }
    // NaN logits leave no choice; token 0 keeps the generation going.
    if (threadIdx.x == 0) *token = best_token[0] < V ? best_token[0] : 0;
}

// Chooses the next token from one row of logits into the device sequence and
// returns it, which waits for all queued work.
int choose(const float* logits, int* token, int V) {
    argmax_kernel<<<1, 1024>>>(token, logits, V);
    cudaCheck(cudaGetLastError());
    int chosen;
    cudaCheck(cudaMemcpy(&chosen, token, sizeof(int), cudaMemcpyDeviceToHost));
    return chosen;
}

struct Speed {
    double prefill;  // prompt tokens per second, until the first new token is chosen
    double decode;   // new tokens per second after the first
};

double seconds(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

// One KV-cached generation of N tokens after the prompt in sequence[0, P),
// writing them to sequence[P, P + N). With step_logits, also copies each
// step's logits there, N rows of V, which the timing then includes.
Speed generate_cached(GPT2& model, Activations& prefill, Activations& decode, int* sequence,
                      int P, int N, std::vector<float>* step_logits = nullptr) {
    using Clock = std::chrono::steady_clock;
    const int V = model.config.vocab_size;
    const int Vp = model.config.padded_vocab_size;
    std::vector<Clock::time_point> chosen;
    chosen.reserve(N);
    const auto record = [&](const float* logits, int step) {
        if (step_logits)
            cudaCheck(cudaMemcpy(step_logits->data() + (size_t)step * V, logits, V * sizeof(float),
                                 cudaMemcpyDeviceToHost));
    };

    g_enable_kv_cache = true;
    g_is_prefill = true;
    g_layer_idx = 0;
    g_current_pos = 0;
    const auto started = Clock::now();
    forward(model, prefill.acts, sequence, P, 0);
    const float* logits = prefill.acts.output + (size_t)(P - 1) * Vp;
    choose(logits, sequence + P, V);
    chosen.push_back(Clock::now());
    record(logits, 0);
    for (int step = 1; step < N; ++step) {
        // Feed the token chosen last, at position P + step - 1.
        const int position = P + step - 1;
        g_is_prefill = false;
        g_current_pos = position;
        forward(model, decode.acts, sequence + position, 1, position);
        choose(decode.acts.output, sequence + position + 1, V);
        chosen.push_back(Clock::now());
        record(decode.acts.output, step);
    }
    return {P / seconds(started, chosen.front()), (N - 1) / seconds(chosen.front(), chosen.back())};
}

// The decode speed of one uncached generation of N tokens after the prompt in
// sequence[0, P), each step a forward pass over the whole padded sequence.
double generate_uncached(GPT2& model, Activations& acts, int* sequence, int P, int N) {
    using Clock = std::chrono::steady_clock;
    const int V = model.config.vocab_size;
    const int Vp = model.config.padded_vocab_size;
    g_enable_kv_cache = false;
    Clock::time_point first;
    for (int step = 0; step < N; ++step) {
        const int length = P + step;
        forward(model, acts.acts, sequence, padded(length), 0);
        choose(acts.acts.output + (size_t)(length - 1) * Vp, sequence + length, V);
        if (step == 0) first = Clock::now();
    }
    return (N - 1) / seconds(first, Clock::now());
}

struct Comparison {
    bool finite = true;    // every logit of both paths is finite
    double worst_kl = 0;   // the largest KL(P_uncached || P_cached) of a step, NaN if not finite
    double worst_error = 0;  // the largest |difference| of a logit
    int agree = 0;         // steps whose argmax agrees
};

// KL(P || Q) of the softmax distributions of two rows of logits.
double kl_divergence(const float* p_logits, const float* q_logits, int V) {
    const double p_max = *std::max_element(p_logits, p_logits + V);
    const double q_max = *std::max_element(q_logits, q_logits + V);
    double p_sum = 0, q_sum = 0;
    for (int i = 0; i < V; ++i) {
        p_sum += exp(p_logits[i] - p_max);
        q_sum += exp(q_logits[i] - q_max);
    }
    const double p_log_sum = log(p_sum), q_log_sum = log(q_sum);
    double kl = 0;
    for (int i = 0; i < V; ++i) {
        const double log_p = p_logits[i] - p_max - p_log_sum;
        const double log_q = q_logits[i] - q_max - q_log_sum;
        kl += exp(log_p) * (log_p - log_q);
    }
    return kl;
}

// Repeats a KV-cached generation of N tokens after the prompt in
// sequence[0, P), recording its logits, and compares each step with the
// logits of an uncached forward pass over the same tokens.
Comparison compare_with_uncached(GPT2& model, Activations& prefill, Activations& decode,
                                 Activations& uncached, int* sequence, int P, int N) {
    const int V = model.config.vocab_size;
    const int Vp = model.config.padded_vocab_size;
    std::vector<float> cached((size_t)N * V);
    generate_cached(model, prefill, decode, sequence, P, N, &cached);

    // Step s's logits are those after position P - 1 + s.
    g_enable_kv_cache = false;
    forward(model, uncached.acts, sequence, padded(P + N - 1), 0);
    std::vector<float> reference((size_t)N * V);
    cudaCheck(cudaMemcpy2D(reference.data(), V * sizeof(float),
                           uncached.acts.output + (size_t)(P - 1) * Vp, Vp * sizeof(float),
                           V * sizeof(float), N, cudaMemcpyDeviceToHost));

    Comparison result;
    for (int step = 0; step < N; ++step) {
        const float* expected = reference.data() + (size_t)step * V;
        const float* actual = cached.data() + (size_t)step * V;
        bool finite = true;
        for (int i = 0; i < V; ++i) {
            if (!std::isfinite(expected[i]) || !std::isfinite(actual[i])) {
                finite = false;
                break;
            }
            result.worst_error = std::max(result.worst_error, (double)fabsf(expected[i] - actual[i]));
        }
        if (!finite) {
            result.finite = false;
            result.worst_kl = NAN;
            continue;
        }
        const double kl = kl_divergence(expected, actual, V);
        if (!std::isnan(result.worst_kl) && !(kl <= result.worst_kl)) result.worst_kl = kl;
        const int expected_argmax = std::max_element(expected, expected + V) - expected;
        const int actual_argmax = std::max_element(actual, actual + V) - actual;
        result.agree += expected_argmax == actual_argmax;
    }
    return result;
}

struct Summary {
    double median, fastest, slowest;
};

Summary summarize(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    const double median =
        values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
    return {median, values.back(), values.front()};
}

// A prompt of P random tokens for run `run`, the same on every machine.
std::vector<int> random_prompt(int P, int run, int V) {
    std::mt19937 generator(1000003u * P + run);
    std::vector<int> prompt(P);
    for (int& token : prompt) token = static_cast<int>(generator() % V);
    return prompt;
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);

    int device = 0;
    cudaCheck(cudaSetDevice(device));
    cudaDeviceProp properties;
    cudaCheck(cudaGetDeviceProperties(&properties, device));
    cublasCheck(cublasCreate(&cublas_handle));
    cublas_compute_type = CUBLAS_COMPUTE_32F;

    GPT2 model;
    gpt2_build_from_checkpoint(&model, kCheckpoint);
    const int V = model.config.vocab_size;
    const int maxT = model.config.max_seq_len;
    for (const int P : options.prompt_lengths)
        for (const int N : options.generation_lengths)
            if (P + N > maxT)
                fail("a prompt of " + std::to_string(P) + " tokens and " + std::to_string(N) +
                     " new tokens exceed the " + std::to_string(maxT) + " positions");

    const char* prefix = options.csv ? "# " : "";
    printf("%sGPT-2 generation benchmark on %s (%d SMs), one sequence\n"
           "%sPrefill in prompt tokens/s, decode in new tokens/s: the median, fastest and"
           " slowest of %d runs, after one untimed run\n",
           prefix, properties.name, properties.multiProcessorCount, prefix, options.repeats);
    if (options.csv)
        printf("prompt,generated,runs,prefill_median,prefill_fastest,prefill_slowest,"
               "decode_median,decode_fastest,decode_slowest,uncached_decode,decode_speedup,"
               "check,largest_kl,agree,largest_logit_difference\n");
    else
        printf("\n%-17s  %-26s  %-26s%s\n%6s  %9s  %8s %8s %8s  %8s %8s %8s%s  %s\n", "", "prefill",
               "decode", options.uncached ? "  uncached" : "", "prompt", "generated", "median",
               "fastest", "slowest", "median", "fastest", "slowest",
               options.uncached ? "    decode  speedup" : "", "check");
    fflush(stdout);

    int* sequence;
    cudaCheck(cudaMalloc(&sequence, maxT * sizeof(int)));
    bool passed = true;
    for (const int P : options.prompt_lengths) {
        for (const int N : options.generation_lengths) {
            // A new cache for each configuration, as in verify_kv_cache.cu.
            if (g_kv_cache) cudaCheck(cudaFree(g_kv_cache));
            g_kv_cache = nullptr;
            Activations prefill(model.config, P), decode(model.config, 1),
                uncached(model.config, padded(P + N));
            // The padding of uncached passes: valid tokens after the sequence.
            cudaCheck(cudaMemset(sequence, 0, maxT * sizeof(int)));
            const auto load = [&](int run) {
                const std::vector<int> prompt = random_prompt(P, run, V);
                cudaCheck(cudaMemcpy(sequence, prompt.data(), P * sizeof(int), cudaMemcpyHostToDevice));
            };

            // Run r's prompt is random_prompt(P, r); the untimed run's follows them.
            load(options.repeats);
            generate_cached(model, prefill, decode, sequence, P, N);
            std::vector<double> prefill_speeds, decode_speeds;
            for (int run = 0; run < options.repeats; ++run) {
                load(run);
                const Speed speed = generate_cached(model, prefill, decode, sequence, P, N);
                prefill_speeds.push_back(speed.prefill);
                decode_speeds.push_back(speed.decode);
            }
            load(0);
            const Comparison check =
                compare_with_uncached(model, prefill, decode, uncached, sequence, P, N);
            const bool ok = check.finite && check.worst_kl <= kKlLimit;
            passed &= ok;
            double uncached_decode = NAN;
            if (options.uncached) {
                load(0);
                uncached_decode = generate_uncached(model, uncached, sequence, P, N);
            }

            const Summary p = summarize(prefill_speeds);
            const Summary d = summarize(decode_speeds);
            if (options.csv) {
                printf("%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,", P, N, options.repeats, p.median,
                       p.fastest, p.slowest, d.median, d.fastest, d.slowest);
                if (options.uncached) printf("%.1f,%.1f", uncached_decode, d.median / uncached_decode);
                else printf(",");
                printf(",%s,%.3g,%d,%.3f\n", ok ? "PASS" : "FAIL", check.worst_kl, check.agree,
                       check.worst_error);
            } else {
                printf("%6d  %9d  %8.1f %8.1f %8.1f  %8.1f %8.1f %8.1f", P, N, p.median, p.fastest,
                       p.slowest, d.median, d.fastest, d.slowest);
                if (options.uncached) printf("  %8.1f %7.1fx", uncached_decode, d.median / uncached_decode);
                printf("  %s: largest KL %.3g; argmax agrees on %d of %d, largest logit"
                       " difference %.3f\n",
                       ok ? "PASS" : "FAIL", check.worst_kl, check.agree, N, check.worst_error);
            }
            fflush(stdout);
        }
    }

    if (!passed)
        fprintf(stderr, "A configuration's KV-cached logits differ from uncached ones: a step's KL"
                        " exceeds %g.\n", kKlLimit);
    cudaCheck(cudaFree(sequence));
    if (g_kv_cache) cudaFree(g_kv_cache);
    gpt2_free(&model);
    cublasCheck(cublasDestroy(cublas_handle));
    return passed ? 0 : 1;
}
