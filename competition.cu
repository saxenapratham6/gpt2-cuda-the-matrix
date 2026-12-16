//-----------------------------------------------------------------------------------------------
// Copyright (c) 2024 Andrej Karpathy
// Licensed under the MIT License. See the LICENSE file for details.
//
// Modifications Copyright (c) 2025 Hanwen Liu, Hrishi Shah, Kelin Zeng, Charles Pei, and Vijay Daita, ALL RIGHTS RESERVED.
//-----------------------------------------------------------------------------------------------
// Competition benchmark. One program for students and staff:
//
//   make competition_metrics
//   ./competition_metrics [results.csv]                      the 17 public shapes, what you can run yourself
//   ./competition_metrics results.csv --shapes FILE...       also shapes from benchmark files (staff: hidden ones)
//   ./competition_metrics results.csv --check REF.bin        compare against reference logits instead (staff data)
//   ./competition_metrics results.csv --write-reference REF.bin   staff: produce REF.bin with the reference kernels
//   options: --uncached (no KV cache: whole-sequence forward passes), --no-self-check, --sample SEED (temperature
//            sampling instead of greedy), --temperature T, --no-embedded, --tolerance X
//
// What is timed. A shape is B sequences of P prompt tokens generating G new tokens with your KV cache, driven as
// Milestone 3's generation_bench drives it. Before the shape, g_kv_cache is freed. The prefill is one call of your
// gpt2_forward over the P prompt tokens of every sequence (B, T = P) with g_enable_kv_cache = true,
// g_is_prefill = true, g_layer_idx = 0 and g_current_pos = 0. Each of the G-1 decode steps is a call over one
// token per sequence (B, T = 1) with g_is_prefill = false and g_current_pos = that token's position; for it,
// model->params.wpe points at that position's embedding, which is what generation_bench's wpe + position*C gives
// your encoder (so do not offset wpe yourself). The two kinds of call go to two copies of the model struct that
// share the weights, so gpt2_forward keeps activations for (B, P) and for (B, 1) and reallocates only when the
// shape changes. P is a multiple of 4; B goes up to 32, and the first prefill after the free is how your cache
// learns B. Every shape first runs untimed up to its first decode step, so allocating the cache and the
// activations is not timed. Only the forward passes are timed, each between a clock read before gpt2_forward and
// one after cudaDeviceSynchronize; copying logits back and choosing the next token are outside the timer. The
// prefill is run five times (the cache is simply written again from position 0) and its time is the median of the
// five, as generation_bench takes the median of five runs: a single prefill is one sample against the 15 to 499
// decode steps of a shape, whose times are summed.
// tokens/second = B*G / timed seconds, end to end. The two stages are also reported separately, as inference
// systems usually are: prefill as prompt tokens/second and as the time to first token (TTFT, the median prefill),
// decode as new tokens/second and as the time per output token (TPOT). prefill and decode below are the geometric
// means of those two rates over the shapes (warmup excluded). The score is a speedup over a fixed reference
// implementation, combined with a weighted geometric mean that favors prefill (see score_of): 1.0 is the reference.
//
// Decoding is greedy, so a correct implementation produces the same text every run. Every sequence in a batch
// has its own prompt, cut to the shape's token count.
//
// Correctness. The self-check (default): the logits of the cached generation at steps 0, G/2 and G-1 of the first
// sequence and G/2 of the last are compared with uncached forward passes of your own kernels over the tokens it
// generated (gpt2_forward with g_enable_kv_cache = false over the prompt and the tokens before the step, zero-padded
// to a multiple of 4, read at the last token, as --uncached generates), as generation_bench's check does. With
// --check REF the comparison is against the reference kernels' logits instead: for each shape the
// file holds their greedy tokens and logits at those checkpoints plus one where a prompt token was changed, and
// the cached generation is re-run with the reference tokens forced in (untimed). Either way a shape fails if
// exp(mean KL(reference || submission)) - 1, the implied perplexity increase, exceeds the tolerance (default 1%),
// and the results file then contains "Accuracy check failed". The staff run uses --check, with hidden shapes too.
//
// --uncached is the previous protocol: every step a forward pass over the whole sequence through gpt2_forward,
// the cache never enabled, after one untimed pass over the prompt so that prefill is measured as in the cached
// protocol (the pass over the prompt is also run five times, the median taken). It is for kernels without a cache;
// --write-reference always uses it.
//
// Output: results.csv (default competition_results.txt) and generation_outputs.txt, both truncated first.
// Model files are read from $GPT_MODEL_DIR, default /work/hdd/bche/Project_GPT.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "utils/utils.h"
#include "utils/tokenizer.h"
#include "utils/cuda_utils.cuh"
#include "gpt2.cuh"

// Everything lives in a named namespace: a submission may say `using namespace cute;` or
// `using namespace cutlass;` at global scope in gpt2.cuh or kernels/, and those namespaces define names
// such as Shape. Inside this namespace our own names win; a plain `namespace {}` would not help, because
// main() is global and unnamed-namespace names compete there with the using-directives.
namespace competition_harness {

// ------------------------------------------------------------------------------------- files
std::string model_dir() {
    const char* d = getenv("GPT_MODEL_DIR");
    return d && *d ? std::string(d) : std::string("/work/hdd/bche/Project_GPT");
}
std::string model_path(const char* file) { return model_dir() + "/" + file; }
void write_file(const std::string& filename, const std::string& text) {   // truncates
    FILE* f = fopenCheck(filename.c_str(), "w"); fprintf(f, "%s", text.c_str()); fcloseCheck(f);
}
void append_file(const std::string& filename, const std::string& text) {
    FILE* f = fopenCheck(filename.c_str(), "a"); fprintf(f, "%s", text.c_str()); fcloseCheck(f);
}

// ----------------------------------------------------------------------------------- options
struct Options {
    bool greedy = true;
    unsigned seed = 42;
    float temperature = 0.7f;
    bool embedded = true;
    bool cached = true;        // --uncached: the previous protocol, no KV cache
    bool self_check = true;    // --no-self-check (cached protocol without --check)
    std::vector<std::string> shape_files;
    std::string check_file, write_reference_file;
    double tolerance = 0.01;
    std::string results_file = "competition_results.txt";
    std::string outputs_file = "generation_outputs.txt";
};

bool parse_options(int argc, char** argv, Options& o) {
    bool results_set = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", what); exit(EXIT_FAILURE); }
            return argv[++i];
        };
        if (a == "--greedy") o.greedy = true;
        else if (a == "--sample") { o.greedy = false; o.seed = (unsigned)strtoul(next("--sample"), nullptr, 10); }
        else if (a == "--temperature") o.temperature = strtof(next("--temperature"), nullptr);
        else if (a == "--no-embedded") o.embedded = false;
        else if (a == "--uncached") o.cached = false;
        else if (a == "--no-self-check") o.self_check = false;
        else if (a == "--shapes") { while (i + 1 < argc && argv[i + 1][0] != '-') o.shape_files.push_back(argv[++i]); }
        else if (a == "--check") o.check_file = next("--check");
        else if (a == "--write-reference") o.write_reference_file = next("--write-reference");
        else if (a == "--tolerance") o.tolerance = strtod(next("--tolerance"), nullptr);
        else if (a[0] == '-') { fprintf(stderr, "unknown option %s\n", a.c_str()); return false; }
        else if (!results_set) { o.results_file = a; results_set = true; }
        else { fprintf(stderr, "unexpected argument %s\n", a.c_str()); return false; }
    }
    return true;
}

// --------------------------------------------------------------------------------- tokenizer
// Longest-match encoder over the vocabulary's byte strings: no fixed-size buffers, every byte sequence
// in the vocabulary is found. Not byte-pair merge order, but the same for every submission.
struct Encoder {
    std::unordered_map<std::string, int> ids;
    size_t longest = 1;
    explicit Encoder(const Tokenizer* t) {
        for (uint32_t i = 0; i < t->vocab_size; i++) {
            std::string s(t->token_table[i]);
            if (s.empty()) continue;
            ids.emplace(s, (int)i);
            longest = std::max(longest, s.size());
        }
    }
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        for (size_t pos = 0; pos < text.size();) {
            size_t len = std::min(longest, text.size() - pos);
            int id = -1;
            for (; len > 0; len--) { auto it = ids.find(text.substr(pos, len)); if (it != ids.end()) { id = it->second; break; } }
            if (id < 0) { pos++; continue; }
            out.push_back(id); pos += len;
        }
        return out;
    }
};

std::string detokenize(Tokenizer* tok, const std::vector<int>& tokens) {
    std::string s;
    for (int t : tokens) { const char* p = tokenizer_decode(tok, (uint32_t)t); if (p) s += p; }
    return s;
}

// ------------------------------------------------------------------------------------ shapes
struct Shape {
    std::string name;
    int batches, gen_len;
    std::vector<std::vector<int>> prompts;   // B sequences, equal token count, a multiple of 4
};

// The 17 scored shapes plus a warmup. Prompt classes are token counts: 8 / 64 / 124 are the lengths of the
// original short, medium and long prompts (6 / 64 / 123), rounded up to a multiple of 4 for the prefill. The
// p256 / p768 shapes are prompt-heavy: the prompt lengths of Milestone 3's generation_bench with 16 new tokens,
// so that the prompt pass (attention and matmuls over hundreds of tokens) is measured as real work and not only
// on the short prompts of the generation-heavy shapes. The score weighs the two stages by fixed exponents
// whatever the mix of shapes; the mix decides which prompt lengths and batches count. (With a cache the generation
// length hardly changes a shape's two rates, so of the batch-1 124-token shapes with 50 / 100 / 200 / 500 new tokens
// only 50 and 500 are kept, and 1b_100g_short / _medium went with them.)
struct EmbeddedShape { const char* name; int batches; int gen_len; int prompt_tokens; };
const EmbeddedShape EMBEDDED[] = {
    {"warmup",          1,   50,   8},
    {"1b_50g_short",    1,   50,   8},
    {"1b_50g_medium",   1,   50,  64},
    {"1b_50g_long",     1,   50, 124},
    {"1b_500g_long",    1,  500, 124},
    {"4b_50g_short",    4,   50,   8},
    {"4b_50g_medium",   4,   50,  64},
    {"4b_50g_long",     4,   50, 124},
    {"4b_200g_long",    4,  200, 124},
    {"8b_200g_long",    8,  200, 124},
    {"16b_200g_long",  16,  200, 124},
    {"32b_200g_long",  32,  200, 124},
    {"1b_16g_p256",     1,   16, 256},
    {"1b_16g_p768",     1,   16, 768},
    {"4b_16g_p256",     4,   16, 256},
    {"4b_16g_p768",     4,   16, 768},
    {"16b_16g_p256",   16,   16, 256},
    {"8b_16g_p768",     8,   16, 768},
};

// Distinct prompt texts. Sequence b of a batch starts at text b and continues into the following texts
// until it has the shape's token count.
const char* PROMPT_POOL[] = {
    "In the quiet hours before sunrise, the city felt like a sleeping organism, its lights dimmed to a low pulse and its streets emptied of everything but delivery vans and the occasional runner. From the bridge you could watch the river carry the night away, dark water folding over itself under the first grey light.",
    "The lighthouse keeper kept a ledger of every ship that passed, noting the hour, the weather and the color of the hull. Over forty years the ledgers filled a shelf, and when his granddaughter finally read them she found not a record of ships but a record of a man learning to be alone with the sea.",
    "Bread rises because yeast eats sugar and breathes out carbon dioxide, which the gluten network traps as thousands of small bubbles. A baker learns to read the dough by touch, feeling for the moment when it is full of air but still strong enough to hold its shape in the heat of the oven.",
    "On the morning of the expedition the glacier was loud, cracking and groaning as meltwater found new channels beneath the ice. The team roped up in silence, each person checking the knots of the person ahead, and set out across a surface that had looked flat from camp and now revealed itself as a maze of ridges.",
    "The library's reading room was built so that the afternoon sun would fall across the long oak tables without ever reaching the shelves. Generations of students had carved their initials into the undersides of those tables, a hidden archive that the librarians pretended not to know about.",
    "A good map lies a little in order to tell the truth. Roads are drawn wider than they are, towns are moved a few millimeters so their names do not collide, and the coastline is smoothed until it can be followed with a finger. The cartographer's art is deciding which lies help.",
    "When the orchestra tuned, the oboe gave the note and two hundred instruments drifted toward it like boats turning into the wind. The conductor waited with her hands at her sides until the last violin settled, then raised the baton and held it there a moment longer than anyone expected.",
    "The old farmhouse had been added to so many times that no two floors were level, and walking from the kitchen to the back parlor meant stepping up, then down, then up again. Visitors found it disorienting; the family found it impossible to imagine any other way of moving through a house.",
    "Honeybees navigate by the angle of the sun, and when a scout returns to the hive she dances the direction and distance of the flowers she found. The other workers read the dance in the dark, by touch, and fly out to a place they have never seen along a line they have never flown.",
    "The night train crossed the plain at a steady speed, and in the dining car a man in a grey suit explained to no one in particular that he had taken this route every month for eleven years and had never once seen the mountains that the brochure promised would appear at dawn.",
    "To fold a paper crane you begin with a square and a crease along both diagonals, and from there every step depends on the one before. Children learn it in an afternoon; the master folders spend years on the precision of the first crease, because a small error at the start becomes a large one at the wings.",
    "The harbor town made its living from fish until the fish moved north, and then it made its living from the people who came to look at the empty harbor. The boats were painted every spring for the visitors, and the nets were hung to dry from boats that had not been to sea in a decade.",
    "Volcanic soil is dark and crumbly and holds water the way a sponge does, which is why vineyards climb the slopes of mountains that could destroy them. The growers speak of the risk the way sailors speak of weather, as a fact of the place rather than a reason to leave it.",
    "In the museum's basement a conservator worked on a tapestry one thread at a time, matching wool dyed with the same plants the original weavers had used six hundred years earlier. She estimated the work would take another nine years and said she hoped to be the one to finish it.",
    "The chess club met in the back room of a bakery, and the games were played to the smell of cinnamon and the sound of the ovens being loaded. Nobody kept a ranking; the strongest player was simply the one everyone wanted to lose to, because losing to him taught you something.",
    "A desert does not lack water so much as it hides it. Below the dunes there are aquifers older than the dunes themselves, and the plants that survive send roots thirty meters down to find them while showing the sun only a few grey leaves rolled tight against the heat.",
    "The clockmaker's shop had no clocks on display that agreed with each other, and when customers pointed this out he explained that a clock set to the right time tells you nothing about the clock, only about the time. His own watch, which he never showed, ran four minutes fast.",
    "Migrating geese fly in a shifting V because each bird rides the upwash from the wingtip of the bird ahead, saving energy that would otherwise be spent holding altitude. The leader works hardest and changes often, dropping back into the formation without any signal that human observers have found.",
    "The ferry ran twice a day between the island and the mainland, and the islanders arranged their lives around it: appointments were made for the morning boat, arguments were postponed until after the evening one, and anyone who missed the last crossing was simply expected to stay for dinner.",
    "Glass is made by melting sand with soda and lime until it flows like honey, then shaping it in the few seconds before it stiffens. The glassblower turns the pipe constantly, because gravity never stops pulling and a moment's stillness leaves a sag that no later skill can remove.",
    "The village school had one teacher and nine pupils ranging from six to fourteen, and she taught them all at once by giving the oldest the job of explaining things to the youngest. Years later several of them said it was the explaining, not the lessons, that they remembered learning from.",
    "A thunderstorm is a heat engine. Warm, wet air rises, cools, and drops its water, and the energy released by that condensation drives the air higher still, until the top of the cloud flattens against the cold ceiling of the stratosphere and spreads into the anvil shape visible from a hundred kilometers away.",
    "The printing press in the corner of the workshop was older than the building, and the apprentice's first task each morning was to oil its joints and check the alignment of the bed. Only after a month was he allowed to set type, and only after a year to pull a proof without supervision.",
    "Coral reefs grow a few millimeters a year, each generation of animals building on the skeletons of the last, and the great reefs are therefore both alive and ancient at once. A diver swimming over one is passing over thousands of years of patient construction in a few strokes.",
    "The night market opened as the heat went out of the day, and within an hour the lane was a corridor of lamps, steam and shouted prices. Regulars knew which stalls to visit in which order, and a newcomer could follow the crowd and eat well without understanding a word that was said.",
    "A canal lock is a staircase for boats. Water fills the chamber until the boat floats level with the upper reach, the gates swing open, and a journey that would have needed a waterfall of effort is made in a few quiet minutes of waiting while gravity does the work.",
    "The observatory sat on a ridge above the clouds, and on most nights the astronomers could look down on a sea of white lit by the moon while the stars above them burned with a steadiness no city dweller has ever seen. They spoke quietly in the dome, as if the sky could be disturbed.",
    "The first snow of the year fell overnight, and by morning every sound in the valley had been softened: the river under its new banks, the distant road, the dog that barked at the end of the lane. Children were out before breakfast, leaving the first tracks across fields that would stay white for months.",
    "Tea leaves are bruised to start them oxidizing, and the maker decides when to stop by smell: green teas are heated almost at once, black teas are left until the leaf turns copper and the air in the shed smells of fruit. Everything in the cup follows from that single decision about time.",
    "The bridge had been designed to sway, and on windy days pedestrians could feel it move beneath them, a slow rolling motion that frightened visitors and reassured engineers. A rigid span would have cracked in the first winter storm; this one had stood for a century by giving way.",
    "At the edge of the marsh the birdwatchers set up before dawn and waited without speaking, and when the light came the reeds were suddenly full of movement that had been there all along. The oldest of them said the trick was not to look for birds but to let the birds decide to be seen.",
    "The cathedral took two hundred years to build, and the masons who laid its foundations knew they would never see the spire. They carved their marks into stones that would be buried in the walls, a signature meant for no one but the building itself and whoever might one day take it apart.",
};
const int POOL_SIZE = sizeof(PROMPT_POOL) / sizeof(PROMPT_POOL[0]);

std::vector<std::vector<int>> pool_prompts(const Encoder& enc, int batches, int tokens) {
    std::vector<std::vector<int>> prompts;
    for (int b = 0; b < batches; b++) {
        std::vector<int> seq;
        for (int k = 0; (int)seq.size() < tokens && k < POOL_SIZE; k++) {
            std::vector<int> t = enc.encode(PROMPT_POOL[(b + k) % POOL_SIZE]);
            seq.insert(seq.end(), t.begin(), t.end());
        }
        if ((int)seq.size() < tokens) { fprintf(stderr, "not enough prompt text for %d tokens\n", tokens); exit(EXIT_FAILURE); }
        seq.resize(tokens);
        prompts.push_back(seq);
    }
    return prompts;
}

// Benchmark file: line 1 batches, line 2 generated tokens, then one prompt per sequence (all cut to the
// token count of the shortest, rounded down to a multiple of 4).
Shape shape_from_file(const Encoder& enc, const std::string& path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "No benchmark file with name: %s\n", path.c_str()); exit(EXIT_FAILURE); }
    Shape s;
    size_t slash = path.find_last_of('/');
    s.name = slash == std::string::npos ? path : path.substr(slash + 1);
    std::string line;
    std::getline(f, line); s.batches = std::stoi(line);
    std::getline(f, line); s.gen_len = std::stoi(line);
    size_t shortest = SIZE_MAX;
    for (int b = 0; b < s.batches && std::getline(f, line); b++) { s.prompts.push_back(enc.encode(line)); shortest = std::min(shortest, s.prompts.back().size()); }
    if ((int)s.prompts.size() != s.batches || shortest < 4) { fprintf(stderr, "%s: expected %d prompt lines of at least 4 tokens\n", path.c_str(), s.batches); exit(EXIT_FAILURE); }
    shortest = shortest / 4 * 4;
    for (auto& p : s.prompts) p.resize(shortest);
    return s;
}

// ------------------------------------------------------------------------------------ result
struct Result {
    std::string name;
    int batches = 0, prompt_tokens = 0, gen_len = 0;
    double prefill_s = 0.0, decode_s = 0.0, wall_s = 0.0;
    std::vector<std::vector<int>> outputs;   // G generated tokens per sequence
    std::map<int, std::vector<float>> recorded;   // step -> the B rows of V logits of that step, for the steps asked for
    std::string check = "-";                 // "ok", "FAIL" or "-" (not checked)
    double perplexity_increase = 0.0;

    double forward_s() const { return prefill_s + decode_s; }
    double tokens_per_second() const { return forward_s() > 0 ? (double)batches * gen_len / forward_s() : 0.0; }
    double prefill_tokens_per_second() const { return prefill_s > 0 ? (double)batches * prompt_tokens / prefill_s : 0.0; }
    double decode_tokens_per_second() const { return (decode_s > 0 && gen_len > 1) ? (double)batches * (gen_len - 1) / decode_s : 0.0; }
    double ttft_ms() const { return prefill_s * 1000.0; }                                            // time to first token: the prefill
    double tpot_ms() const { return gen_len > 1 ? decode_s / (gen_len - 1) * 1000.0 : 0.0; }          // time per output token: one decode step
    // The leaderboard reads the first five columns (name, runtime, tokens/second, prefill, decode); the rest is reporting.
    static std::string csv_header() { return "name,runtime(s),tokens/second,prefill_tokens/second,decode_tokens/second,wall(s),check,ttft(ms),tpot(ms)\n"; }
    std::string csv() const {
        char buf[512];
        snprintf(buf, sizeof buf, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%s,%.3f,%.3f\n", name.c_str(), forward_s(), tokens_per_second(),
                 prefill_tokens_per_second(), decode_tokens_per_second(), wall_s, check.c_str(), ttft_ms(), tpot_ms());
        return buf;
    }
};

double geomean(const std::vector<Result>& rs, double (Result::*f)() const) {
    double log_sum = 0.0; int n = 0;
    for (const Result& r : rs) { if (r.name == "warmup") continue; double v = (r.*f)(); if (v > 0) { log_sum += log(v); n++; } }
    return n ? exp(log_sum / n) : 0.0;
}
// The score, as inference systems are compared: speedups over a fixed reference implementation, combined by a
// weighted geometric mean. S_prefill = prefill / REF_PREFILL (the reference's time to first token over yours, per
// prompt token), S_decode = decode / REF_DECODE, score = S_prefill^0.7 * S_decode^0.3, so 1.0 is the reference. The
// reference is reference_kernels/final, the Milestone 3 performance target, measured on these 17 shapes on an A40
// (2026-12-05; the median of three runs). Prefill carries the larger weight because attention over the whole prompt,
// FlashAttention's work and the harder part, shows there. scripts/construct_leaderboard.py has the same constants.
const double SCORE_PREFILL_WEIGHT = 0.7;
const double REF_PREFILL_TPS = 34416.90;   // reference_kernels/final, these 17 shapes, A40, 2026-12-05, median of three runs (job 25016918)
const double REF_DECODE_TPS = 799.93;      // same
double score_of(double prefill, double decode) {
    if (prefill <= 0 || decode <= 0) return 0.0;
    return pow(prefill / REF_PREFILL_TPS, SCORE_PREFILL_WEIGHT) * pow(decode / REF_DECODE_TPS, 1.0 - SCORE_PREFILL_WEIGHT);
}

int choose_token(const float* logits, int V, const Options& o, std::mt19937& rng) {
    if (o.greedy) return (int)(std::max_element(logits, logits + V) - logits);
    std::vector<double> p(V);
    double mx = *std::max_element(logits, logits + V), norm = 0.0;
    for (int i = 0; i < V; i++) { p[i] = exp(((double)logits[i] - mx) / o.temperature); norm += p[i]; }
    double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * norm, c = 0.0;
    for (int i = 0; i < V; i++) { c += p[i]; if (r < c) return i; }
    return V - 1;
}

// Seconds between a clock read before f and one after cudaDeviceSynchronize.
const int PREFILL_REPEATS = 5;   // the prefill is timed this many times per shape and the median taken
double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n == 0 ? 0.0 : n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}
template <class F> double timed(F&& f) {
    cudaCheck(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    f();
    cudaCheck(cudaDeviceSynchronize());
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// ------------------------------------------------------------------------- cached protocol
void free_kv_cache() {
    if (g_kv_cache) cudaCheck(cudaFree(g_kv_cache));
    g_kv_cache = nullptr;
}

// The cached protocol's two forward-pass contexts: shallow copies of the model that share its weights, so that
// gpt2_forward keeps its lazily allocated activations for the prefill shape (B, P) and for the decode shape (B, 1)
// apart and never reallocates between steps. Before a decode step the decode copy's wpe pointer is moved to the
// step's position: the encoder then reads the position embeddings generation_bench's `wpe + position*C` gives it.
struct CachedForward {
    GPT2* model;
    GPT2 prefill, decode;
    int V, Vp, C;
    explicit CachedForward(GPT2* m) : model(m), prefill(*m), decode(*m), V(m->config.vocab_size), Vp(m->config.padded_vocab_size), C(m->config.channels) {
        detach(prefill);
        detach(decode);
    }
    ~CachedForward() { release(prefill); release(decode); }
    CachedForward(const CachedForward&) = delete;
    CachedForward& operator=(const CachedForward&) = delete;
    // A copy starts without activations: gpt2_forward allocates its own at the first call and frees only those.
    static void detach(GPT2& copy) { copy.acts_memory = nullptr; copy.inputs = nullptr; copy.cpu_losses = nullptr; copy.batch_size = 0; copy.seq_len = 0; }
    static void release(GPT2& copy) {
        if (copy.acts_memory) cudaFree(copy.acts_memory);
        if (copy.inputs) cudaFree(copy.inputs);
        if (copy.cpu_losses) cudaFreeHost(copy.cpu_losses);
        detach(copy);
    }

    // The prefill over the prompts (B rows of P tokens), timed; the logits of each sequence's last prompt token
    // are copied into `logits` (B rows of V) afterwards, untimed.
    double prefill_step(std::vector<int>& prompts, int B, int P, std::vector<float>& logits) {
        g_enable_kv_cache = true;
        g_is_prefill = true;
        g_layer_idx = 0;
        g_current_pos = 0;
        prefill.params.wpe = model->params.wpe;
        double t = timed([&] { gpt2_forward(&prefill, prompts.data(), B, P); });
        for (int b = 0; b < B; b++)
            cudaCheck(cudaMemcpy(logits.data() + (size_t)b * V, prefill.acts.output + ((size_t)b * P + P - 1) * Vp, V * sizeof(float), cudaMemcpyDeviceToHost));
        return t;
    }
    // One decode step over the B tokens at `position` (one per sequence), timed; their logits go to `logits`.
    double decode_step(std::vector<int>& tokens, int B, int position, std::vector<float>& logits) {
        g_is_prefill = false;
        g_current_pos = position;
        decode.params.wpe = model->params.wpe + (size_t)position * C;
        double t = timed([&] { gpt2_forward(&decode, tokens.data(), B, 1); });
        for (int b = 0; b < B; b++)
            cudaCheck(cudaMemcpy(logits.data() + (size_t)b * V, decode.acts.output + (size_t)b * Vp, V * sizeof(float), cudaMemcpyDeviceToHost));
        return t;
    }
};

// A KV-cached generation of gen_len tokens after `prompts` (B sequences of P tokens). `forced`, if given, supplies
// the tokens fed instead of the chosen ones (teacher forcing, for the checks); the logits of the steps in `record`
// are kept in the result. The prefill is run `prefill_repeats` times and its time is the median (the timed run
// passes PREFILL_REPEATS; the untimed and checking runs 1).
Result generate_cached(CachedForward& fwd, const Shape& s, int gen_len, const std::vector<std::vector<int>>& prompts, const Options& o,
                       const std::vector<std::vector<int>>* forced, const std::vector<int>& record, int prefill_repeats = 1) {
    Result r; r.name = s.name; r.batches = s.batches; r.gen_len = gen_len; r.prompt_tokens = (int)prompts[0].size();
    const int B = s.batches, P = r.prompt_tokens, V = fwd.V;
    std::vector<int> input((size_t)B * P), last(B, 0);
    for (int b = 0; b < B; b++) std::copy(prompts[b].begin(), prompts[b].end(), input.begin() + (size_t)b * P);
    std::vector<float> logits((size_t)B * V);
    std::mt19937 rng(o.seed);
    r.outputs.assign(B, {});
    auto wall0 = std::chrono::steady_clock::now();
    for (int step = 0; step < gen_len; step++) {
        if (step == 0) {
            std::vector<double> times;
            for (int i = 0; i < prefill_repeats; i++) times.push_back(fwd.prefill_step(input, B, P, logits));
            r.prefill_s = median_of(times);
        } else {
            r.decode_s += fwd.decode_step(last, B, P + step - 1, logits);
        }
        if (std::find(record.begin(), record.end(), step) != record.end()) r.recorded[step] = logits;
        for (int b = 0; b < B; b++) {
            int tok = forced ? (*forced)[b][step] : choose_token(logits.data() + (size_t)b * V, V, o, rng);
            r.outputs[b].push_back(tok);
            last[b] = tok;
        }
    }
    r.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    return r;
}

// ----------------------------------------------------------------------- uncached protocol
// One forward pass over B sequences of `len` tokens through gpt2_forward (zero-padded to a multiple of 4, as the
// project's other programs do), the cache disabled; returns the seconds between the clock reads around it. Logits
// of the last token of each sequence are copied into `logits` (B x V) afterwards, untimed.
double forward_uncached(GPT2* model, const std::vector<int>& seq, int max_len, int B, int len, std::vector<int>& gpt_input, std::vector<float>& logits) {
    const int V = model->config.vocab_size, Vp = model->config.padded_vocab_size;
    const int padded = (len + 3) / 4 * 4;
    for (int b = 0; b < B; b++) {
        std::copy(seq.begin() + (size_t)b * max_len, seq.begin() + (size_t)b * max_len + len, gpt_input.begin() + (size_t)b * padded);
        std::fill(gpt_input.begin() + (size_t)b * padded + len, gpt_input.begin() + (size_t)(b + 1) * padded, 0);
    }
    g_enable_kv_cache = false;
    double t = timed([&] { gpt2_forward(model, gpt_input.data(), B, padded); });
    for (int b = 0; b < B; b++) {
        const float* row = model->acts.output + ((size_t)b * padded + (len - 1)) * Vp;
        cudaCheck(cudaMemcpy(logits.data() + (size_t)b * V, row, V * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return t;
}

Result generate_uncached(GPT2* model, const Shape& s, const Options& o, int prefill_repeats = 1) {
    Result r; r.name = s.name; r.batches = s.batches; r.gen_len = s.gen_len; r.prompt_tokens = (int)s.prompts[0].size();
    const int B = s.batches, P = r.prompt_tokens, V = model->config.vocab_size, max_len = P + s.gen_len;
    std::vector<int> seq((size_t)B * max_len, 0), gpt_input((size_t)B * ((max_len + 3) / 4 * 4), 0);
    std::vector<float> logits((size_t)B * V);
    for (int b = 0; b < B; b++) std::copy(s.prompts[b].begin(), s.prompts[b].end(), seq.begin() + (size_t)b * max_len);
    forward_uncached(model, seq, max_len, B, P, gpt_input, logits);   // untimed: activations allocated, kernels warm, as before a cached shape
    std::mt19937 rng(o.seed);
    r.outputs.assign(B, {});
    auto wall0 = std::chrono::steady_clock::now();
    for (int step = 0; step < s.gen_len; step++) {
        const int len = P + step;
        if (step == 0) {
            std::vector<double> times;
            for (int i = 0; i < prefill_repeats; i++) times.push_back(forward_uncached(model, seq, max_len, B, len, gpt_input, logits));
            r.prefill_s = median_of(times);
        } else {
            r.decode_s += forward_uncached(model, seq, max_len, B, len, gpt_input, logits);
        }
        for (int b = 0; b < B; b++) {
            int tok = choose_token(logits.data() + (size_t)b * V, V, o, rng);
            seq[(size_t)b * max_len + len] = tok;
            r.outputs[b].push_back(tok);
        }
    }
    r.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    return r;
}

// --------------------------------------------------------------------------------- reference
// Reference file: a header, then per shape its greedy tokens and the logit rows of its checkpoints.
// A checkpoint is (step, sequence, perturbed): the forward pass at `step` with the reference tokens
// forced in; `perturbed` replaces the prompt token at position P/2 of that sequence with another token.
const uint32_t REF_MAGIC = 0x47505452;  // "GPTR"
const uint32_t REF_VERSION = 3;         // 2: prompt token counts are multiples of 4; 3: the six p256/p768 shapes (a file may hold more shapes than the program runs)
const int PERTURB_TOKEN = 262;          // " the"

struct Checkpoint { int step, batch, perturbed; };

std::vector<Checkpoint> checkpoints_for(const Shape& s) {
    std::vector<Checkpoint> c;
    int last = std::max(0, s.gen_len - 1), mid = s.gen_len / 2;
    c.push_back({0, 0, 0});
    if (mid != 0 && mid != last) c.push_back({mid, 0, 0});
    c.push_back({last, 0, 0});
    if (s.batches > 1) c.push_back({mid, s.batches - 1, 0});
    c.push_back({0, 0, 1});
    return c;
}

// The steps whose logits the cached generation keeps for the self-check: those of the unperturbed checkpoints.
std::vector<int> recorded_steps(const Shape& s) {
    std::vector<int> steps;
    for (const Checkpoint& cp : checkpoints_for(s)) if (!cp.perturbed) steps.push_back(cp.step);
    return steps;
}

// Uncached forward pass at a checkpoint with the given generated tokens forced in; returns the logits row of `cp.batch`.
std::vector<float> checkpoint_logits_uncached(GPT2* model, const Shape& s, const std::vector<std::vector<int>>& forced, const Checkpoint& cp) {
    const int B = s.batches, P = (int)s.prompts[0].size(), V = model->config.vocab_size, max_len = P + s.gen_len;
    std::vector<int> seq((size_t)B * max_len, 0), gpt_input((size_t)B * ((max_len + 3) / 4 * 4), 0);
    std::vector<float> logits((size_t)B * V);
    for (int b = 0; b < B; b++) {
        std::copy(s.prompts[b].begin(), s.prompts[b].end(), seq.begin() + (size_t)b * max_len);
        std::copy(forced[b].begin(), forced[b].begin() + cp.step, seq.begin() + (size_t)b * max_len + P);
    }
    if (cp.perturbed) seq[(size_t)cp.batch * max_len + P / 2] = PERTURB_TOKEN;
    forward_uncached(model, seq, max_len, B, P + cp.step, gpt_input, logits);
    return std::vector<float>(logits.begin() + (size_t)cp.batch * V, logits.begin() + (size_t)(cp.batch + 1) * V);
}

void write_u32(FILE* f, uint32_t v) { fwrite(&v, 4, 1, f); }
uint32_t read_u32(FILE* f) { uint32_t v = 0; freadCheck(&v, 4, 1, f); return v; }

// Writes tokens and checkpoint logits for `shapes`, generating greedily with the current kernels, uncached.
void write_reference(GPT2* model, const std::vector<Shape>& shapes, const Options& o, const std::string& path) {
    FILE* f = fopenCheck(path.c_str(), "wb");
    write_u32(f, REF_MAGIC); write_u32(f, REF_VERSION); write_u32(f, (uint32_t)shapes.size()); write_u32(f, (uint32_t)model->config.vocab_size);
    Options greedy = o; greedy.greedy = true;
    for (const Shape& s : shapes) {
        Result r = generate_uncached(model, s, greedy);
        char name[64] = {0}; strncpy(name, s.name.c_str(), 63); fwrite(name, 1, 64, f);
        write_u32(f, s.batches); write_u32(f, (uint32_t)s.prompts[0].size()); write_u32(f, s.gen_len);
        for (int b = 0; b < s.batches; b++) fwrite(r.outputs[b].data(), 4, s.gen_len, f);
        std::vector<Checkpoint> cps = checkpoints_for(s);
        write_u32(f, (uint32_t)cps.size());
        for (const Checkpoint& cp : cps) {
            std::vector<float> row = checkpoint_logits_uncached(model, s, r.outputs, cp);
            write_u32(f, cp.step); write_u32(f, cp.batch); write_u32(f, cp.perturbed);
            fwrite(row.data(), 4, row.size(), f);
        }
        printf("reference: %-16s %d checkpoints\n", s.name.c_str(), (int)cps.size());
    }
    fcloseCheck(f);
}

struct ReferenceShape { std::vector<std::vector<int>> tokens; std::vector<Checkpoint> cps; std::vector<std::vector<float>> rows; int batches, prompt_tokens, gen_len; };

std::unordered_map<std::string, ReferenceShape> read_reference(const std::string& path, int V) {
    std::unordered_map<std::string, ReferenceShape> ref;
    FILE* f = fopenCheck(path.c_str(), "rb");
    if (read_u32(f) != REF_MAGIC || read_u32(f) != REF_VERSION) { fprintf(stderr, "%s: not a reference file for this version of the program\n", path.c_str()); exit(EXIT_FAILURE); }
    uint32_t n = read_u32(f), v = read_u32(f);
    if ((int)v != V) { fprintf(stderr, "%s: vocabulary %u, model has %d\n", path.c_str(), v, V); exit(EXIT_FAILURE); }
    for (uint32_t i = 0; i < n; i++) {
        char name[64]; freadCheck(name, 1, 64, f); name[63] = 0;
        ReferenceShape r; r.batches = read_u32(f); r.prompt_tokens = read_u32(f); r.gen_len = read_u32(f);
        r.tokens.assign(r.batches, std::vector<int>(r.gen_len));
        for (int b = 0; b < r.batches; b++) freadCheck(r.tokens[b].data(), 4, r.gen_len, f);
        uint32_t ncp = read_u32(f);
        for (uint32_t c = 0; c < ncp; c++) {
            Checkpoint cp; cp.step = read_u32(f); cp.batch = read_u32(f); cp.perturbed = read_u32(f);
            std::vector<float> row(V); freadCheck(row.data(), 4, V, f);
            r.cps.push_back(cp); r.rows.push_back(row);
        }
        ref[name] = r;
    }
    fcloseCheck(f);
    return ref;
}

// KL(reference || submission) over the vocabulary, from logits.
double kl_divergence(const std::vector<float>& ref, const std::vector<float>& sub) {
    auto logsumexp = [](const std::vector<float>& x) { double m = *std::max_element(x.begin(), x.end()), s = 0; for (float v : x) s += exp((double)v - m); return m + log(s); };
    double lr = logsumexp(ref), ls = logsumexp(sub), kl = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        double pr = exp((double)ref[i] - lr);
        if (pr > 0) kl += pr * (((double)ref[i] - lr) - ((double)sub[i] - ls));
    }
    return std::isfinite(kl) ? std::max(kl, 0.0) : 1e9;
}

std::vector<float> row_of(const std::vector<float>& rows, int b, int V) {
    return std::vector<float>(rows.begin() + (size_t)b * V, rows.begin() + (size_t)(b + 1) * V);
}

bool reference_matches(const Shape& s, const ReferenceShape& ref, Result& r) {
    if (ref.batches == s.batches && ref.prompt_tokens == (int)s.prompts[0].size() && ref.gen_len == s.gen_len) return true;
    fprintf(stderr, "%s: reference shape differs (B %d P %d G %d)\n", s.name.c_str(), ref.batches, ref.prompt_tokens, ref.gen_len);
    r.check = "FAIL"; r.perplexity_increase = 1e9;
    return false;
}

void conclude(const Options& o, double kl_mean, Result& r) {
    r.perplexity_increase = exp(kl_mean) - 1.0;
    r.check = r.perplexity_increase <= o.tolerance ? "ok" : "FAIL";
}

// Untimed: the cached generation re-run with the reference tokens forced in, its logits at the checkpoints against
// the reference's. The perturbed checkpoint is a prefill of the perturbed prompts.
void check_shape_cached(CachedForward& fwd, const Shape& s, const ReferenceShape& ref, const Options& o, Result& r) {
    if (!reference_matches(s, ref, r)) return;
    const int P = (int)s.prompts[0].size(), V = fwd.V;
    std::vector<int> steps;
    for (const Checkpoint& cp : ref.cps) if (!cp.perturbed) steps.push_back(cp.step);
    Result forced = generate_cached(fwd, s, s.gen_len, s.prompts, o, &ref.tokens, steps);
    double kl_sum = 0.0;
    for (size_t c = 0; c < ref.cps.size(); c++) {
        const Checkpoint& cp = ref.cps[c];
        std::vector<float> row;
        if (cp.perturbed) {
            std::vector<std::vector<int>> prompts = s.prompts;
            prompts[cp.batch][P / 2] = PERTURB_TOKEN;
            Result p = generate_cached(fwd, s, cp.step + 1, prompts, o, &ref.tokens, {cp.step});
            row = row_of(p.recorded.at(cp.step), cp.batch, V);
        } else {
            row = row_of(forced.recorded.at(cp.step), cp.batch, V);
        }
        kl_sum += kl_divergence(ref.rows[c], row);
    }
    conclude(o, kl_sum / ref.cps.size(), r);
}

// Untimed: uncached forward passes at the checkpoints with the reference tokens forced in, against the reference's.
void check_shape_uncached(GPT2* model, const Shape& s, const ReferenceShape& ref, const Options& o, Result& r) {
    if (!reference_matches(s, ref, r)) return;
    double kl_sum = 0.0;
    for (size_t c = 0; c < ref.cps.size(); c++) kl_sum += kl_divergence(ref.rows[c], checkpoint_logits_uncached(model, s, ref.tokens, ref.cps[c]));
    conclude(o, kl_sum / ref.cps.size(), r);
}

// The self-check: the logits the cached generation recorded at its checkpoints against uncached forward passes of
// the same kernels over the tokens it generated (gpt2_forward, g_enable_kv_cache = false, the prompt and the tokens
// before the step, zero-padded to a multiple of 4), each read at its last token, as --uncached generates them: kernels
// that compute logits only for the last positions pass.
void self_check(GPT2* model, const Shape& s, const Options& o, Result& r) {
    const int V = model->config.vocab_size;
    double kl_sum = 0.0; int n = 0;
    for (const Checkpoint& cp : checkpoints_for(s)) {
        auto it = r.recorded.find(cp.step);
        if (cp.perturbed || it == r.recorded.end()) continue;
        kl_sum += kl_divergence(checkpoint_logits_uncached(model, s, r.outputs, cp), row_of(it->second, cp.batch, V));
        n++;
    }
    conclude(o, n ? kl_sum / n : 0.0, r);
}

std::string perplexity_note(double increase) {
    char buf[64];
    if (increase > 10.0) snprintf(buf, sizeof buf, " (perplexity more than 1000%% higher)");
    else snprintf(buf, sizeof buf, " (perplexity +%.3f%%)", 100.0 * increase);
    return buf;
}

void log_generation(const Options& o, Tokenizer* tok, const Shape& s, const Result& r) {
    std::string text = "==== " + s.name + " ====\n";
    for (int b = 0; b < s.batches; b++) text += "INPUT [" + std::to_string(b) + "]: " + detokenize(tok, s.prompts[b]) + "\nGENERATED: " + detokenize(tok, r.outputs[b]) + "\n\n";
    append_file(o.outputs_file, text);
}

int run(int argc, char** argv) {
    Options opt;
    if (!parse_options(argc, argv, opt)) return EXIT_FAILURE;

    cublasCheck(cublasCreate(&cublas_handle));
    cublas_compute_type = CUBLAS_COMPUTE_32F;
    cublasCheck(cublasSetMathMode(cublas_handle, CUBLAS_DEFAULT_MATH));

    GPT2 model;
    gpt2_build_from_checkpoint(&model, model_path("gpt2_124M.bin").c_str());
    Tokenizer tokenizer;
    tokenizer_init(&tokenizer, model_path("gpt2_tokenizer.bin").c_str());
    Encoder encoder(&tokenizer);

    std::vector<Shape> shapes;
    if (opt.embedded)
        for (const EmbeddedShape& e : EMBEDDED) shapes.push_back({e.name, e.batches, e.gen_len, pool_prompts(encoder, e.batches, e.prompt_tokens)});
    for (const std::string& f : opt.shape_files) shapes.push_back(shape_from_file(encoder, f));
    if (shapes.empty()) { fprintf(stderr, "nothing to run\n"); return EXIT_FAILURE; }
    for (const Shape& s : shapes)
        if ((int)s.prompts[0].size() + s.gen_len > model.config.max_seq_len) { fprintf(stderr, "%s needs %d tokens, the model allows %d\n", s.name.c_str(), (int)s.prompts[0].size() + s.gen_len, model.config.max_seq_len); return EXIT_FAILURE; }

    if (!opt.write_reference_file.empty()) {
        write_reference(&model, shapes, opt, opt.write_reference_file);
        printf("wrote %s (uncached forward passes of these kernels)\n", opt.write_reference_file.c_str());
        return EXIT_SUCCESS;
    }
    std::unordered_map<std::string, ReferenceShape> reference;
    if (!opt.check_file.empty()) reference = read_reference(opt.check_file, model.config.vocab_size);
    const bool self_checking = opt.cached && opt.self_check && reference.empty();
    const bool checked = !reference.empty() || self_checking;

    write_file(opt.results_file, Result::csv_header());
    write_file(opt.outputs_file, "");
    printf("protocol: %s\n", opt.cached ? "KV cache, driven as Milestone 3's generation_bench drives it" : "uncached, every step a forward pass over the whole sequence");
    printf("decoding: %s   correctness: %s\n", opt.greedy ? "greedy" : "sampled",
           !reference.empty() ? "checked against the reference logits" : self_checking ? "cached generation checked against your own uncached forward pass" : "not checked");
    printf("%-16s %5s %5s %9s %11s %11s %11s %9s %9s  %s\n", "benchmark", "batch", "gen", "fwd(s)", "tok/s", "prefill/s", "decode/s", "ttft(ms)", "tpot(ms)", "check");

    std::vector<Result> results;
    bool failed = false;
    CachedForward fwd(&model);
    for (const Shape& s : shapes) {
        Result r;
        auto ref = reference.find(s.name);
        if (opt.cached) {
            free_kv_cache();   // before each shape, as generation_bench frees it before each configuration
            generate_cached(fwd, s, std::min(2, s.gen_len), s.prompts, opt, nullptr, {});   // untimed: cache and activations allocated, kernels warm
            r = generate_cached(fwd, s, s.gen_len, s.prompts, opt, nullptr, self_checking ? recorded_steps(s) : std::vector<int>(), PREFILL_REPEATS);
            if (ref != reference.end()) check_shape_cached(fwd, s, ref->second, opt, r);
            else if (self_checking) self_check(&model, s, opt, r);
        } else {
            r = generate_uncached(&model, s, opt, PREFILL_REPEATS);
            if (ref != reference.end()) check_shape_uncached(&model, s, ref->second, opt, r);
        }
        if (r.check == "FAIL") failed = true;
        printf("%-16s %5d %5d %9.3f %11.2f %11.2f %11.2f %9.2f %9.3f  %s%s\n", r.name.c_str(), r.batches, r.gen_len, r.forward_s(), r.tokens_per_second(),
               r.prefill_tokens_per_second(), r.decode_tokens_per_second(), r.ttft_ms(), r.tpot_ms(), r.check.c_str(),
               r.check == "-" ? "" : perplexity_note(r.perplexity_increase).c_str());
        fflush(stdout);
        append_file(opt.results_file, r.csv());
        log_generation(opt, &tokenizer, s, r);
        r.recorded.clear();
        results.push_back(r);
    }
    free_kv_cache();

    double prefill = geomean(results, &Result::prefill_tokens_per_second);
    double decode = geomean(results, &Result::decode_tokens_per_second);
    double score = score_of(prefill, decode);
    printf("\n====================================================================\n");
    printf("  COMPETITION SCORE (speedup over the reference, prefill^0.7 * decode^0.3): %.3f\n", score);
    printf("  prefill (geomean prompt tok/s, time to first token):   %.2f  (reference %.2f)\n", prefill, REF_PREFILL_TPS);
    printf("  decode  (geomean new tok/s after the first):           %.2f  (reference %.2f)\n", decode, REF_DECODE_TPS);
    if (checked) printf("  correctness: %s\n", failed ? "FAILED" : "ok");
    printf("====================================================================\n");
    if (failed && self_checking)
        printf("The cached generation differs from your own uncached forward pass. Kernels without a KV cache can be timed with\n"
               "--uncached, but the competition drives the cache.\n");
    if (failed) {
        write_file(opt.results_file, "Accuracy check failed\n");   // the marker the leaderboard runner looks for
    } else {
        char line[256];
        snprintf(line, sizeof line, "GEOMEAN,0.000000,%.6f,%.6f,%.6f,0.000000,%s\n", score, prefill, decode, checked ? "ok" : "-");
        append_file(opt.results_file, line);
    }

    tokenizer_free(&tokenizer);
    gpt2_free(&model);
    cublasCheck(cublasDestroy(cublas_handle));
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}

} // namespace competition_harness

int main(int argc, char** argv) { return competition_harness::run(argc, argv); }
