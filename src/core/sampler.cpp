#include "fusionrt/sampler.h"
#include "batch_sampling.h"
#include "cpu_moe.h"
#include "fusionrt/json.h"
#include "fusionrt/tokenizer.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace fusionrt {

void SamplingParams::validate() const {
    if (!std::isfinite(temperature) || temperature < 0)
        throw std::invalid_argument("temperature must be finite and nonnegative");
    if (!std::isfinite(presence_penalty) || presence_penalty < -2 || presence_penalty > 2)
        throw std::invalid_argument("presence_penalty must be between -2 and 2");
    if (!std::isfinite(repeat_penalty) || repeat_penalty < 1)
        throw std::invalid_argument("repeat_penalty must be at least 1");
    if (top_k < 0 || repeat_last_n < 0 ||
        !std::isfinite(top_p) || top_p <= 0 || top_p > 1 ||
        !std::isfinite(min_p) || min_p < 0 || min_p > 1) {
        throw std::invalid_argument("Invalid sampling parameters");
    }
}

static constexpr auto better = [](const Sampler::Distribution::value_type& a, const Sampler::Distribution::value_type& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
};

static double relative_weight(double score, double best, double temperature) {
    return score == best ? 1.0 : std::exp((score - best) / temperature);
}

// Return true for a certified nucleus, false for fully sorted scores that
// still need the ordered softmax below.
static bool prepare_full_vocabulary(Sampler::Distribution& candidates, const SamplingParams& params) {
    const size_t n = candidates.size();
    // Aim for log2(n) entries per bucket, using O(n / log n) offsets.
    const size_t buckets = n / std::bit_width(n);
    const auto [first, last] = std::minmax_element(candidates.begin(), candidates.end(), better);
    const double high = first->first, low = last->first;
    if (buckets < 2 || high == low || !std::isfinite(high)) {
        std::sort(candidates.begin(), candidates.end(), better);
        return false;
    }
    const double scale = static_cast<double>(buckets - 1) / (high - low);
    const auto bucket = [&](double score) { return static_cast<size_t>((high - score) * scale); };
    std::vector<size_t> ends(buckets);
    for (const auto& entry : candidates) ++ends[bucket(entry.first)];
    std::exclusive_scan(ends.begin(), ends.end(), ends.begin(), size_t{0});
    Sampler::Distribution sorted(n);
    for (const auto& entry : candidates) sorted[ends[bucket(entry.first)]++] = entry;
    // For n nonnegative weights each summation has relative error at most
    // gamma_n = n*u/(1-n*u), u = epsilon/2. Allow both orders and the
    // cutoff multiplication. The maximum contributes 1, so subnormal
    // rounding cannot exhaust this margin. Keep raw scores for fallback.
    double lower = 0, upper = 0;
    bool certify = params.top_p < 1;
    if (certify) {
        double mass = 0;
        for (const auto& entry : sorted)
            mass += relative_weight(entry.first, high, params.temperature);
        const double cutoff = mass * params.top_p;
        const double margin = mass * (4 * std::numeric_limits<double>::epsilon() * n);
        lower = cutoff - margin;
        upper = cutoff + margin;
    }
    size_t start = 0;
    double retained = 0;
    for (size_t end : ends) {
        std::sort(sorted.begin() + start, sorted.begin() + end, better);
        for (size_t i = start; certify && i < end; ++i) {
            const auto [score, id] = sorted[i];
            const double weight = relative_weight(score, high, params.temperature);
            if (weight < params.min_p) {
                candidates.resize(i);
                return true;
            }
            candidates[i] = {weight, id};
            retained += weight;
            if (retained >= upper) {
                candidates.resize(i + 1);
                return true;
            }
            // An ambiguous comparison requires the original ordered sum.
            if (retained >= lower) certify = false;
        }
        start = end;
    }
    candidates.swap(sorted);
    return false;
}

static Sampler::Distribution finalize_candidates(Sampler::Distribution candidates,
                                                 const SamplingParams& params, bool& draw_required) {
    if (candidates.empty()) throw std::invalid_argument("Sampling found no selectable logits");
    size_t k = params.temperature <= 0 ? 1 : candidates.size();
    if (params.top_k > 0) k = std::min(k, static_cast<size_t>(params.top_k));
    if (params.top_k == 0 && k > 1) {
        if (prepare_full_vocabulary(candidates, params)) {
            draw_required = true;
            return candidates;
        }
    } else if (k == candidates.size()) std::sort(candidates.begin(), candidates.end(), better);
    else std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(), better);
    if (k == 1) return {{1.0, candidates.front().second}};
    draw_required = true;
    const double best = candidates.front().first;
    double mass = 0.0;
    for (size_t i = 0; i < k; ++i) {
        auto& score = candidates[i].first;
        score = relative_weight(score, best, params.temperature);
        mass += score;
    }

    // Keep the shortest nucleus reaching top_p, then discard weights below min_p * max_weight.
    const double cutoff = mass * params.top_p;
    size_t kept = 0;
    double retained = 0.0;
    do {
        retained += candidates[kept++].first;
    } while (kept < k && retained < cutoff && candidates[kept].first >= params.min_p);

    candidates.resize(kept);
    return candidates;
}

static Sampler::Distribution sampling_weights(const float* logits, int vocab_size,
                                               std::span<const int32_t> recent_tokens,
                                               const SamplingParams& params, bool& draw_required,
                                               std::span<const int32_t> row_ids = {}) {
    if (!logits || vocab_size <= 0) throw std::invalid_argument("Sampling requires logits");
    std::unordered_set<int32_t> repeats;
    if (params.repeat_penalty > 1.0f && params.repeat_last_n > 0) {
        size_t count = std::min(recent_tokens.size(), static_cast<size_t>(params.repeat_last_n));
        repeats.insert(recent_tokens.end() - count, recent_tokens.end());
    }

    std::vector<unsigned char> seen;
    if (params.presence_penalty != 0 && recent_tokens.size() > params.prompt_tokens) {
        seen.resize(vocab_size);
        for (size_t i = params.prompt_tokens; i < recent_tokens.size(); ++i) {
            const int id = recent_tokens[i];
            if (id >= 0 && id < vocab_size) seen[id] = 1;
        }
    }
    Sampler::Distribution candidates;
    const int rows = row_ids.empty() ? vocab_size : static_cast<int>(row_ids.size());
    const int k = params.temperature <= 0 ? 1 : params.top_k > 0 ? std::min(params.top_k, rows) : rows;
    candidates.reserve(k);
    const auto adjusted = [&](double score, int32_t id) {
        if (!seen.empty() && seen[id]) score -= params.presence_penalty;
        if (repeats.contains(id))
            score = score < 0 ? score * params.repeat_penalty : score / params.repeat_penalty;
        return score;
    };
    const auto token_id = [&](int row) { return row_ids.empty() ? row : row_ids[row]; };
    int row = 0;
    for (; row < rows && candidates.size() < static_cast<size_t>(k); ++row) {
        const int32_t id = token_id(row);
        if (id < 0 || id >= vocab_size) continue;
        const double score = logits[row];
        if (score > -std::numeric_limits<double>::infinity())
            candidates.emplace_back(adjusted(score, id), id);
    }
    if (row < rows) {
        // Repeat penalties only decrease scores. Negative presence can increase
        // them, so use the largest possible boost before looking up history.
        const double boost = std::max(0.0, -static_cast<double>(params.presence_penalty));
        std::make_heap(candidates.begin(), candidates.end(), better);
        for (; row < rows; ++row) {
            const double score = logits[row];
            if (!(score + boost >= candidates.front().first)) continue; // also skips NaNs
            const int32_t id = token_id(row);
            if (id < 0 || id >= vocab_size) continue;
            const Sampler::Distribution::value_type entry{adjusted(score, id), id};
            if (!better(entry, candidates.front())) continue;
            std::pop_heap(candidates.begin(), candidates.end(), better);
            candidates.back() = entry;
            std::push_heap(candidates.begin(), candidates.end(), better);
        }
    }
    return finalize_candidates(std::move(candidates), params, draw_required);
}

std::vector<int32_t> sample_independent_rows(CpuWorkers& workers, std::span<const float* const> rows,
                                              int vocab, const SamplingParams& params, std::mt19937_64& rng) {
    struct Prepared {
        Sampler::Distribution weights;
        bool draw;
    };
    std::vector<int32_t> ids(rows.size());
    // Bound temporary distributions by worker count, not block width.
    const size_t batch = std::min<size_t>(rows.size(), workers.count());
    for (size_t first = 0; first < rows.size(); first += batch) {
        const size_t count = std::min(batch, rows.size() - first);
        std::vector<Prepared> ready(count);
        workers.run(count, [&](int64_t begin, int64_t end) {
            for (auto i = begin; i < end; ++i)
                ready[i].weights = sampling_weights(rows[first + i], vocab, {}, params, ready[i].draw);
        });
        // A singleton before nucleus filtering consumes no random number.
        for (size_t i = 0; i < count; ++i) {
            const auto& row = ready[i];
            ids[first + i] = row.draw ? Sampler::draw(row.weights, rng) : row.weights.front().second;
        }
    }
    return ids;
}

static Sampler::Distribution normalized_distribution(const float* logits, int vocab, std::span<const int32_t> row_ids,
                                                       std::span<const int32_t> history, const SamplingParams& params) {
    bool draw_required = false;
    auto weights = sampling_weights(logits, vocab, history, params, draw_required, row_ids);
    const double mass = std::accumulate(weights.begin(), weights.end(), 0.0,
        [](double sum, const auto& candidate) { return sum + candidate.first; });
    for (auto& candidate : weights) candidate.first /= mass;
    return weights;
}

Sampler::Distribution Sampler::distribution(const float* logits, int vocab_size,
                                            const std::vector<int32_t>& recent_tokens,
                                            const SamplingParams& params) {
    return distribution_for_rows(logits, vocab_size, {}, recent_tokens, {}, params);
}

Sampler::Distribution distribution_for_rows(const float* logits, int vocab, std::span<const int32_t> row_ids,
                                          const std::vector<int32_t>& history, std::span<const int32_t> proposed,
                                          const SamplingParams& params) {
    // Apply the repeat window to the combined prefix, including this round's drafts.
    std::vector<int32_t> merged;
    if (!proposed.empty() && (params.repeat_penalty > 1 || params.presence_penalty != 0)) {
        merged.reserve(history.size() + proposed.size());
        merged.insert(merged.end(), history.begin(), history.end());
        merged.insert(merged.end(), proposed.begin(), proposed.end());
    }
    return normalized_distribution(logits, vocab, row_ids, merged.empty() ? history : merged, params);
}

std::vector<Sampler::Distribution> verification_distributions(
    CpuWorkers& workers, std::span<const float> logits, int vocab, const std::vector<int32_t>& history,
    std::span<const int32_t> proposed, const SamplingParams& params, int32_t forced_bonus) {
    const auto rows = proposed.size() + (forced_bonus < 0);
    if (vocab <= 0 || logits.size() / vocab < rows)
        throw std::invalid_argument("Missing speculative verification logits");
    std::vector<int32_t> prefix;
    if (params.repeat_penalty > 1 || params.presence_penalty != 0) {
        prefix.reserve(history.size() + proposed.size());
        prefix.insert(prefix.end(), history.begin(), history.end());
        prefix.insert(prefix.end(), proposed.begin(), proposed.end());
    }
    std::vector<Sampler::Distribution> result(proposed.size() + 1);
    workers.run(rows, [&](int64_t begin, int64_t end) {
        for (auto i = begin; i < end; ++i) {
            const auto seen = std::span<const int32_t>(prefix).first(prefix.empty() ? 0 : history.size() + i);
            result[i] = normalized_distribution(logits.data() + i * vocab, vocab, {}, seen, params);
        }
    });
    if (forced_bonus >= 0) result.back() = {{1.0, forced_bonus}};
    return result;
}

int32_t Sampler::draw(const Distribution& distribution, std::mt19937_64& rng) {
    if (distribution.empty()) throw std::invalid_argument("Sampling requires a nonempty distribution");
    // Rejection sampling can pass unnormalized residual weights.
    double mass = 0.0;
    for (const auto& [weight, id] : distribution) mass += weight;
    double draw = std::generate_canonical<double, 53>(rng) * mass;
    for (const auto& [weight, id] : distribution) {
        draw -= weight;
        if (draw < 0) return id;
    }
    return distribution.back().second;
}

int32_t Sampler::argmax(const float* logits, int vocab_size) {
    if (!logits || vocab_size <= 0) throw std::invalid_argument("Sampling requires logits");
    float max = -std::numeric_limits<float>::infinity();
    int32_t best = -1;
    for (int32_t i = 0; i < vocab_size; ++i) {
        if (logits[i] > max) {
            max = logits[i];
            best = i;
        }
    }
    if (best < 0) throw std::invalid_argument("Sampling found no selectable logits");
    return best;
}

int32_t Sampler::sample(const float* logits, int vocab_size, const std::vector<int32_t>& recent_tokens,
                        const SamplingParams& params, std::mt19937_64& rng) {
    bool draw_required = false;
    const auto weights = sampling_weights(logits, vocab_size, recent_tokens, params, draw_required);
    return draw_required ? draw(weights, rng) : weights.front().second;
}

Sampler::Distribution Sampler::distribution_topk(std::span<const float> scores, std::span<const int32_t> ids,
                                                 const SamplingParams& params) {
    if (scores.size() != ids.size() || scores.empty()) {
        throw std::invalid_argument("Sampling requires matching nonempty candidate scores and ids");
    }
    Distribution candidates;
    candidates.reserve(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        if (ids[i] < 0) continue;
        double score = scores[i];
        if (std::isnan(score) || score == -std::numeric_limits<double>::infinity()) continue;
        candidates.emplace_back(score, ids[i]);
    }
    bool draw_required = false;
    auto weights = finalize_candidates(std::move(candidates), params, draw_required);
    const double mass = std::accumulate(weights.begin(), weights.end(), 0.0,
        [](double sum, const auto& candidate) { return sum + candidate.first; });
    for (auto& candidate : weights) candidate.first /= mass;
    return weights;
}

int32_t Sampler::sample_topk(std::span<const float> scores, std::span<const int32_t> ids,
                             const SamplingParams& params, std::mt19937_64& rng) {
    if (scores.size() != ids.size() || scores.empty()) {
        throw std::invalid_argument("Sampling requires matching nonempty candidate scores and ids");
    }
    Distribution candidates;
    candidates.reserve(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        if (ids[i] < 0) continue;
        double score = scores[i];
        if (std::isnan(score) || score == -std::numeric_limits<double>::infinity()) continue;
        candidates.emplace_back(score, ids[i]);
    }
    bool draw_required = false;
    const auto weights = finalize_candidates(std::move(candidates), params, draw_required);
    return draw_required ? draw(weights, rng) : weights.front().second;
}

JsonGrammarState::JsonGrammarState(bool object_only)
    : JsonGrammarState(object_only ? JsonRoot::object : JsonRoot::value) {}

JsonGrammarState::JsonGrammarState(JsonRoot root) : stack_{Expect::value}, root_(root) {}

bool JsonGrammarState::number_complete() const {
    return lex_ == Lex::zero || lex_ == Lex::integer || lex_ == Lex::fraction || lex_ == Lex::exponent_digits;
}

bool JsonGrammarState::sealed() const {
    return stack_.back() == Expect::done && lex_ == Lex::syntax;
}

bool JsonGrammarState::complete() const {
    return stack_.back() == Expect::done && (lex_ == Lex::syntax || number_complete());
}

void JsonGrammarState::value_done() {
    switch (stack_.back()) {
        case Expect::value: stack_.back() = Expect::done; break;
        case Expect::item_or_end: stack_.back() = Expect::array_end; break;
        default: break;
    }
}

bool JsonGrammarState::advance(unsigned char c) {
    const bool digit = c >= '0' && c <= '9';
    switch (lex_) {
        case Lex::string:
            if (utf8_left_) {
                if (c < utf8_min_ || c > utf8_max_) return false;
                --utf8_left_;
                utf8_min_ = 0x80;
                utf8_max_ = 0xbf;
            } else if (c == '"') {
                lex_ = Lex::syntax;
                if (key_) stack_.back() = Expect::colon;
                key_ = false;
            } else if (c == '\\') {
                lex_ = Lex::escape;
            } else if (c >= 0xc2 && c <= 0xf4) {
                utf8_left_ = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
                utf8_min_ = c == 0xe0 ? 0xa0 : c == 0xf0 ? 0x90 : 0x80;
                utf8_max_ = c == 0xed ? 0x9f : c == 0xf4 ? 0x8f : 0xbf;
            } else if (c < 0x20 || c >= 0x80) {
                return false;
            }
            return true;
        case Lex::escape:
            if (c == 'u') lex_ = Lex::hex;
            else if (std::string_view("\"\\/bfnrt").find(static_cast<char>(c)) != std::string_view::npos)
                lex_ = Lex::string;
            else return false;
            return true;
        case Lex::low_slash:
            if (c != '\\') return false;
            lex_ = Lex::low_u;
            return true;
        case Lex::low_u:
            if (c != 'u') return false;
            lex_ = Lex::low_hex;
            return true;
        case Lex::hex:
        case Lex::low_hex: {
            const int nibble = digit ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                               c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (nibble < 0) return false;
            const bool low = lex_ == Lex::low_hex;
            hex_ = static_cast<uint16_t>((hex_ << 4) | nibble);
            ++hex_digits_;
            const int shift = 4 * (4 - hex_digits_);
            const int first = hex_ << shift;
            const int last = first + (1 << shift) - 1;
            if (low ? first > 0xdfff || last < 0xdc00 : first >= 0xdc00 && last <= 0xdfff) return false;
            if (hex_digits_ == 4) {
                lex_ = !low && hex_ >= 0xd800 && hex_ <= 0xdbff ? Lex::low_slash : Lex::string;
                hex_digits_ = 0;
                hex_ = 0;
            }
            return true;
        }
        case Lex::literal:
            if (c != static_cast<unsigned char>(literal_.front())) return false;
            literal_.remove_prefix(1);
            if (literal_.empty()) lex_ = Lex::syntax;
            return true;
        case Lex::minus:
            if (!digit) return false;
            lex_ = c == '0' ? Lex::zero : Lex::integer;
            return true;
        case Lex::zero:
        case Lex::integer:
            if (digit) return lex_ == Lex::integer;
            if (root_ == JsonRoot::integer && (c == '.' || c == 'e' || c == 'E')) return false;
            if (c == '.') { lex_ = Lex::dot; return true; }
            if (c == 'e' || c == 'E') { lex_ = Lex::exponent; return true; }
            break;
        case Lex::dot:
            if (!digit) return false;
            lex_ = Lex::fraction;
            return true;
        case Lex::fraction:
            if (digit) return true;
            if (c == 'e' || c == 'E') { lex_ = Lex::exponent; return true; }
            break;
        case Lex::exponent:
            if (c == '-' || c == '+') { lex_ = Lex::exponent_sign; return true; }
            [[fallthrough]];
        case Lex::exponent_sign:
            if (!digit) return false;
            lex_ = Lex::exponent_digits;
            return true;
        case Lex::exponent_digits:
            if (digit) return true;
            break;
        case Lex::syntax: break;
    }

    lex_ = Lex::syntax;
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return true;
    switch (stack_.back()) {
        case Expect::done: return false;
        case Expect::key_or_end:
            if (c == '}') { stack_.pop_back(); return true; }
            [[fallthrough]];
        case Expect::key:
            if (c != '"') return false;
            key_ = true;
            lex_ = Lex::string;
            return true;
        case Expect::colon:
            if (c != ':') return false;
            stack_.back() = Expect::object_end;
            stack_.push_back(Expect::value);
            return true;
        case Expect::object_end:
            if (c == '}') { stack_.pop_back(); return true; }
            if (c != ',') return false;
            stack_.back() = Expect::key;
            return true;
        case Expect::array_end:
            if (c == ']') { stack_.pop_back(); return true; }
            if (c != ',') return false;
            stack_.push_back(Expect::value);
            return true;
        case Expect::item_or_end:
            if (c == ']') { stack_.pop_back(); return true; }
            break;
        case Expect::value:
            if (stack_.size() == 1) {
                switch (root_) {
                    case JsonRoot::value: break;
                    case JsonRoot::object: if (c != '{') return false; break;
                    case JsonRoot::array: if (c != '[') return false; break;
                    case JsonRoot::string: if (c != '"') return false; break;
                    case JsonRoot::number:
                    case JsonRoot::integer: if (!digit && c != '-') return false; break;
                    case JsonRoot::boolean: if (c != 't' && c != 'f') return false; break;
                    case JsonRoot::null: if (c != 'n') return false; break;
                }
            }
            break;
    }
    if (stack_.size() > 1 && stack_.back() == Expect::value) stack_.pop_back();
    else value_done();
    if ((c == '{' || c == '[') && stack_.size() > kMaxJsonNesting) return false;
    if (c == '{') stack_.push_back(Expect::key_or_end);
    else if (c == '[') stack_.push_back(Expect::item_or_end);
    else if (c == '"') lex_ = Lex::string;
    else if (c == '-') lex_ = Lex::minus;
    else if (digit) lex_ = c == '0' ? Lex::zero : Lex::integer;
    else {
        if (c == 't') literal_ = "rue";
        else if (c == 'f') literal_ = "alse";
        else if (c == 'n') literal_ = "ull";
        else return false;
        lex_ = Lex::literal;
    }
    return true;
}

bool JsonGrammarState::advance(std::string_view bytes) {
    for (unsigned char c : bytes) {
        if (!advance(c)) return false;
    }
    return true;
}

bool JsonGrammarState::consume(std::string_view bytes) {
    auto next = *this;
    if (!next.advance(bytes)) return false;
    *this = std::move(next);
    return true;
}

std::string JsonGrammarState::closing_suffix() const {
    auto state = *this;
    std::string suffix;
    while (!state.complete()) {
        unsigned char c;
        switch (state.lex_) {
            case Lex::string: c = state.utf8_left_ ? state.utf8_min_ : '"'; break;
            case Lex::escape: c = '"'; break;
            case Lex::hex: c = '0'; break;
            case Lex::low_slash: c = '\\'; break;
            case Lex::low_u: c = 'u'; break;
            case Lex::low_hex: c = state.hex_digits_ == 0 ? 'd' : state.hex_digits_ == 1 ? 'c' : '0'; break;
            case Lex::literal: c = static_cast<unsigned char>(state.literal_.front()); break;
            case Lex::minus:
            case Lex::dot:
            case Lex::exponent:
            case Lex::exponent_sign: c = '0'; break;
            default:
                switch (state.stack_.back()) {
                    case Expect::value:
                        if (state.stack_.size() > 1) c = '0';
                        else {
                            switch (state.root_) {
                                case JsonRoot::object: c = '{'; break;
                                case JsonRoot::array: c = '['; break;
                                case JsonRoot::string: c = '"'; break;
                                case JsonRoot::boolean: c = 't'; break;
                                case JsonRoot::null: c = 'n'; break;
                                default: c = '0'; break;
                            }
                        }
                        break;
                    case Expect::key_or_end:
                    case Expect::object_end: c = '}'; break;
                    case Expect::item_or_end:
                    case Expect::array_end: c = ']'; break;
                    case Expect::key: c = '"'; break;
                    case Expect::colon: c = ':'; break;
                    default: c = '0'; break;
                }
                break;
        }
        if (!state.advance(c)) throw std::logic_error("Invalid JSON completion state");
        suffix.push_back(static_cast<char>(c));
    }
    return suffix;
}

JsonConstraint::JsonConstraint(const BpeTokenizer& tokenizer, int vocab_size, bool object_only)
    : JsonConstraint(tokenizer, vocab_size, object_only ? JsonRoot::object : JsonRoot::value) {}

JsonConstraint::JsonConstraint(const BpeTokenizer& tokenizer, int vocab_size, JsonRoot root)
    : pieces_(vocab_size), end_(vocab_size), root_(root) {
    for (int32_t id = 0; id < vocab_size; ++id) {
        end_[id] = tokenizer.is_end_of_generation(id);
        if (end_[id]) continue;
        auto& piece = pieces_[id] = tokenizer.decode_token(id);
        if (piece.empty()) continue;
        const auto first = static_cast<unsigned char>(piece.front());
        by_first_byte_[first].push_back(id);
        if (piece.size() == 1) single_byte_[first] = true;
    }
}

bool JsonConstraint::can_finish(std::string_view suffix, int budget) const {
    if (suffix.empty()) return true;
    if (budget == 0) return false;
    if (suffix.size() <= static_cast<size_t>(budget) &&
        std::all_of(suffix.begin(), suffix.end(), [&](unsigned char c) { return single_byte_[c]; })) return true;
    std::vector<int> steps(suffix.size() + 1, budget);
    steps[0] = 0;
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (steps[i] >= budget) continue;
        const auto tail = suffix.substr(i);
        for (int32_t id : by_first_byte_[static_cast<unsigned char>(tail.front())]) {
            const auto& piece = pieces_[id];
            if (!tail.starts_with(piece)) continue;
            if (piece.size() == tail.size()) return true;
            steps[i + piece.size()] = std::min(steps[i + piece.size()], steps[i] + 1);
        }
    }
    return false;
}

void JsonConstraint::mask(std::span<float> logits, const JsonGrammarState& state, int remaining_tokens) const {
    constexpr float masked = -std::numeric_limits<float>::infinity();
    if (logits.size() != vocab_size()) throw std::invalid_argument("JSON constraint vocabulary does not match logits");
    if (remaining_tokens <= 0) throw std::invalid_argument("JSON generation needs a positive token budget");
    auto next = state;
    const bool same_state_fits = can_finish(state.closing_suffix(), remaining_tokens - 1);
    bool any = false;
    int fallback = -1;
    for (size_t id = 0; id < pieces_.size(); ++id) {
        next = state;
        const bool valid = end_[id] ? state.complete() :
            !pieces_[id].empty() && next.advance(pieces_[id]) &&
            (next == state ? same_state_fits : can_finish(next.closing_suffix(), remaining_tokens - 1));
        if (!valid) logits[id] = masked;
        else {
            fallback = static_cast<int>(id);
            any |= logits[id] > masked;
        }
    }
    if (!any) {
        if (fallback < 0) throw std::runtime_error("The vocabulary cannot finish JSON within the token budget");
        logits[fallback] = 0;
    }
}

bool JsonConstraint::filter_topk(std::span<const float> scores, std::span<const int32_t> ids,
                                 const JsonGrammarState& state, int remaining_tokens, int needed,
                                 std::vector<float>& out_scores, std::vector<int32_t>& out_ids) const {
    if (scores.size() != ids.size() || remaining_tokens <= 0 || needed <= 0) return false;
    out_scores.clear();
    out_ids.clear();
    out_scores.reserve(static_cast<size_t>(needed));
    out_ids.reserve(static_cast<size_t>(needed));
    auto next = state;
    const bool same_state_fits = can_finish(state.closing_suffix(), remaining_tokens - 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t id = ids[i];
        if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) continue;
        const float sc = scores[i];
        if (std::isnan(sc) || sc == -std::numeric_limits<float>::infinity()) continue;
        next = state;
        const bool valid = end_[static_cast<size_t>(id)] ? state.complete() :
            !pieces_[static_cast<size_t>(id)].empty() && next.advance(pieces_[static_cast<size_t>(id)]) &&
            (next == state ? same_state_fits : can_finish(next.closing_suffix(), remaining_tokens - 1));
        if (!valid) continue;
        out_scores.push_back(sc);
        out_ids.push_back(id);
        if (static_cast<int>(out_ids.size()) >= needed) return true;
    }
    return ids.size() >= pieces_.size() && !out_ids.empty();
}

bool JsonConstraint::accept(JsonGrammarState& state, int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) return false;
    if (end_[id]) return state.complete();
    return !pieces_[id].empty() && state.consume(pieces_[id]);
}

std::string Utf8StreamDecoder::push(std::string_view bytes) {
    pending_.append(bytes);
    std::string out;
    size_t pos = 0;
    while (pos < pending_.size()) {
        const auto lead = static_cast<unsigned char>(pending_[pos]);
        int n = lead < 0x80 ? 1 : lead >= 0xc2 && lead <= 0xdf ? 2 :
                lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0;
        int valid = 1;
        for (; valid < n && pos + valid < pending_.size(); ++valid) {
            const auto next = static_cast<unsigned char>(pending_[pos + valid]);
            if (next < 0x80 || next > 0xbf) break;
            if (valid == 1 && ((lead == 0xe0 && next < 0xa0) || (lead == 0xed && next > 0x9f) ||
                               (lead == 0xf0 && next < 0x90) || (lead == 0xf4 && next > 0x8f))) break;
        }
        if (valid == n) {
            out.append(pending_, pos, n);
        } else {
            if (n > 0 && pos + valid == pending_.size()) break;
            out += "\xef\xbf\xbd";
        }
        pos += valid;
    }
    pending_.erase(0, pos);
    return out;
}

std::string Utf8StreamDecoder::finish() {
    std::string out = pending_.empty() ? "" : "\xef\xbf\xbd";
    pending_.clear();
    return out;
}

}  // namespace fusionrt
