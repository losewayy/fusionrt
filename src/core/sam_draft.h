#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace fusionrt {

struct SamDraftMatch {
    int match_len = 0;
    int draft_len = 0;
    bool from_corpus = false;
};

class SamDraftIndex {
public:
    static constexpr int32_t separator = -1;

    void reset();
    void reserve(size_t tokens);
    void append(int32_t token);
    void append(std::span<const int32_t> tokens);
    void append_separator() { extend(separator); }
    // Populate a suffix-link occurrence with an in-file successor before sharing a corpus.
    void finalize_corpus();
    size_t size() const { return tokens_.size(); }
    size_t memory_bytes() const;

    SamDraftMatch lookup_self(int max_draft, int min_match, std::span<int32_t> out,
                              const std::atomic_bool* cancel = nullptr) const;
    SamDraftMatch lookup_query(std::span<const int32_t> tail, int max_draft, int min_match,
                               std::span<int32_t> out, const std::atomic_bool* cancel = nullptr) const;

private:
    struct Edge { int32_t token = -2; int32_t target = -1; };
    struct Transitions {
        Edge first;
        std::vector<Edge> extra;
        size_t count = 0;

        int32_t get(int32_t token) const;
        void set(int32_t token, int32_t target);
        void rehash(size_t capacity);
    };
    struct State {
        Transitions edges;
        int32_t len = 0;
        int32_t link = -1;
        int32_t first_end = -1;
        int32_t last_end = -1;
        int32_t prev_end = -1;
    };

    void extend(int32_t token);
    int continuation(const State&, int32_t end, std::span<int32_t> out,
                     int32_t corpus_end = -1) const;

    std::vector<State> states_{{}};
    std::vector<int32_t> tokens_;
    std::vector<int32_t> corpus_ends_;
    int32_t last_state_ = 0;
    int32_t suffix_size_ = 0;
};

}  // namespace fusionrt
