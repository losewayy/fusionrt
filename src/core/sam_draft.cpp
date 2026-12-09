#include "sam_draft.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace fusionrt {
namespace {

constexpr size_t linear_edges = 7;
constexpr size_t max_tokens = (std::numeric_limits<int32_t>::max() - 1) / 2;

size_t edge_slot(int32_t token, size_t capacity) {
    auto hash = static_cast<uint32_t>(token) * UINT32_C(0x9e3779b1);
    hash ^= hash >> 16;
    return hash & (capacity - 1);
}

bool cancelled(const std::atomic_bool* cancel) {
    return cancel && cancel->load(std::memory_order_relaxed);
}

}  // namespace

int32_t SamDraftIndex::Transitions::get(int32_t token) const {
    if (first.token == token) return first.target;
    if (count <= linear_edges) {
        for (const auto& edge : extra)
            if (edge.token == token) return edge.target;
        return -1;
    }
    size_t slot = edge_slot(token, extra.size());
    while (extra[slot].token != -2) {
        if (extra[slot].token == token) return extra[slot].target;
        slot = (slot + 1) & (extra.size() - 1);
    }
    return -1;
}

void SamDraftIndex::Transitions::rehash(size_t capacity) {
    std::vector<Edge> table(capacity);
    for (const auto& edge : extra) {
        if (edge.token == -2) continue;
        size_t slot = edge_slot(edge.token, capacity);
        while (table[slot].token != -2) slot = (slot + 1) & (capacity - 1);
        table[slot] = edge;
    }
    extra = std::move(table);
}

void SamDraftIndex::Transitions::set(int32_t token, int32_t target) {
    if (count == 0 || first.token == token) {
        if (count == 0) ++count;
        first = {token, target};
        return;
    }
    if (count <= linear_edges) {
        for (auto& edge : extra) {
            if (edge.token != token) continue;
            edge.target = target;
            return;
        }
        if (count < linear_edges) {
            extra.push_back({token, target});
            ++count;
            return;
        }
        rehash(16);
    } else if (count * 2 >= extra.size()) {
        rehash(extra.size() * 2);
    }
    size_t slot = edge_slot(token, extra.size());
    while (extra[slot].token != -2 && extra[slot].token != token)
        slot = (slot + 1) & (extra.size() - 1);
    if (extra[slot].token == -2) ++count;
    extra[slot] = {token, target};
}

void SamDraftIndex::reset() {
    states_.clear();
    states_.emplace_back();
    tokens_.clear();
    corpus_ends_.clear();
    last_state_ = 0;
    suffix_size_ = 0;
}

void SamDraftIndex::reserve(size_t tokens) {
    if (tokens > max_tokens) throw std::length_error("SAM token limit exceeded");
    tokens_.reserve(tokens);
    states_.reserve(tokens * 2 + 1);
}

void SamDraftIndex::append(int32_t token) {
    if (token < 0) throw std::invalid_argument("SAM expects a nonnegative token ID");
    extend(token);
}

void SamDraftIndex::append(std::span<const int32_t> tokens) {
    for (auto token : tokens) append(token);
}

void SamDraftIndex::extend(int32_t token) {
    if (tokens_.size() >= max_tokens) throw std::length_error("SAM token limit exceeded");
    corpus_ends_.clear();
    const auto end = static_cast<int32_t>(tokens_.size());
    const auto current = static_cast<int32_t>(states_.size());
    tokens_.push_back(token);
    suffix_size_ = token == separator ? 0 : suffix_size_ + 1;
    states_.push_back({{}, states_[last_state_].len + 1, 0, end, end, -1});

    int32_t p = last_state_;
    for (; p >= 0 && states_[p].edges.get(token) < 0; p = states_[p].link)
        states_[p].edges.set(token, current);
    if (p >= 0) {
        const int32_t q = states_[p].edges.get(token);
        if (states_[q].len == states_[p].len + 1) {
            states_[current].link = q;
        } else {
            const auto clone = static_cast<int32_t>(states_.size());
            states_.push_back(states_[q]);
            states_[clone].len = states_[p].len + 1;
            for (; p >= 0 && states_[p].edges.get(token) == q; p = states_[p].link)
                states_[p].edges.set(token, clone);
            states_[q].link = states_[current].link = clone;
        }
    }
    last_state_ = current;
    p = states_[current].link;
    for (int hops = 0; p > 0 && hops < 16; ++hops, p = states_[p].link) {
        auto& state = states_[p];
        state.prev_end = state.last_end;
        state.last_end = end;
    }
}

void SamDraftIndex::finalize_corpus() {
    corpus_ends_.assign(states_.size(), -1);
    // Counting sort by state length; every suffix link leads to a shorter state.
    std::vector<size_t> lengths(tokens_.size() + 1, 0);
    std::vector<int32_t> order(states_.size());
    for (const auto& state : states_) ++lengths[state.len];
    for (size_t i = 1; i < lengths.size(); ++i) lengths[i] += lengths[i - 1];
    for (size_t i = 0; i < states_.size(); ++i) order[--lengths[states_[i].len]] = static_cast<int32_t>(i);
    for (auto it = order.rbegin(); it != order.rend() && *it != 0; ++it) {
        const auto state = *it;
        const auto end = states_[state].first_end;
        if (static_cast<size_t>(end + 1) < tokens_.size() && tokens_[end + 1] != separator)
            corpus_ends_[state] = end;
        const auto link = states_[state].link;
        if (corpus_ends_[state] >= 0 && corpus_ends_[link] < 0)
            corpus_ends_[link] = corpus_ends_[state];
    }
}

size_t SamDraftIndex::memory_bytes() const {
    size_t bytes = sizeof(*this) + tokens_.capacity() * sizeof(int32_t) + states_.capacity() * sizeof(State);
    bytes += corpus_ends_.capacity() * sizeof(int32_t);
    for (const auto& state : states_) bytes += state.edges.extra.capacity() * sizeof(Edge);
    return bytes;
}

int SamDraftIndex::continuation(const State& state, int32_t end, std::span<int32_t> out, int32_t corpus_end) const {
    int best = 0;
    for (const auto occurrence : {state.last_end, state.prev_end, state.first_end, corpus_end}) {
        if (occurrence < 0 || occurrence + 1 >= end) continue;
        int count = 0;
        for (auto next = occurrence + 1; next < end && static_cast<size_t>(count) < out.size(); ++next) {
            if (tokens_[next] == separator) break;
            ++count;
        }
        if (count <= best) continue;
        std::copy_n(tokens_.begin() + occurrence + 1, count, out.begin());
        best = count;
        if (static_cast<size_t>(best) == out.size()) break;
    }
    return best;
}

SamDraftMatch SamDraftIndex::lookup_self(int max_draft, int min_match, std::span<int32_t> out,
                                         const std::atomic_bool* cancel) const {
    if (min_match <= 0 || suffix_size_ < min_match || max_draft <= 0 || out.empty() || cancelled(cancel)) return {};
    out = out.first(std::min(static_cast<size_t>(max_draft), out.size()));
    for (int32_t p = states_[last_state_].link; p > 0; p = states_[p].link) {
        const auto& state = states_[p];
        const int len = std::min(state.len, suffix_size_);
        if (len < min_match || cancelled(cancel)) break;
        const auto draft = continuation(state, static_cast<int32_t>(tokens_.size()) - 1, out);
        if (draft) return {len, draft, false};
    }
    return {};
}

SamDraftMatch SamDraftIndex::lookup_query(std::span<const int32_t> tail, int max_draft, int min_match,
                                          std::span<int32_t> out, const std::atomic_bool* cancel) const {
    if (min_match <= 0 || tail.size() < static_cast<size_t>(min_match) || max_draft <= 0 || out.empty() || cancelled(cancel)) return {};
    out = out.first(std::min(static_cast<size_t>(max_draft), out.size()));
    int32_t p = 0;
    int len = 0;
    for (auto token : tail) {
        if (cancelled(cancel)) return {};
        if (token < 0) { p = len = 0; continue; }
        auto next = states_[p].edges.get(token);
        while (p && next < 0) {
            p = states_[p].link;
            len = states_[p].len;
            next = states_[p].edges.get(token);
        }
        if (next >= 0) { p = next; ++len; }
        else len = 0;
    }
    for (; p > 0 && len >= min_match; p = states_[p].link, len = states_[p].len) {
        if (cancelled(cancel)) return {};
        const auto draft = continuation(states_[p], static_cast<int32_t>(tokens_.size()), out,
                                        corpus_ends_.empty() ? -1 : corpus_ends_[p]);
        if (draft) return {len, draft, true};
    }
    return {};
}

}  // namespace fusionrt
