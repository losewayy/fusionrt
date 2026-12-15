#pragma once

#include "../core/cpu_moe.h"

#include <exception>
#include <functional>
#include <utility>
#include <vector>

namespace fusionrt::model_io {

// A worker owns an entire bank's mapping and scale validation. It cannot
// recursively enter the loader's team. Materialization on mixed checkpoints
// still runs on the loader thread, in layer order, after all workers join.
class MappedExpertBatch {
    struct Job {
        std::function<bool(CpuWorkers*)> map;
        std::function<void()> materialize;
        std::exception_ptr failure;
        bool mapped = false;
    };
    std::vector<Job> jobs_;
    CpuWorkers* workers_;

public:
    explicit MappedExpertBatch(CpuWorkers* workers) : workers_(workers) {}

    template<class Map, class Materialize>
    void load(bool defer, Map map, Materialize materialize) {
        if (defer && workers_ && workers_->count() > 1) {
            jobs_.push_back({std::move(map), std::move(materialize), {}, false});
        } else if (!map(workers_)) {
            materialize();
        }
    }

    // The caller keeps its checkpoint and layer addresses stable until here.
    void finish() {
        if (jobs_.empty()) return;
        workers_->run(static_cast<int64_t>(jobs_.size()), [&](int64_t first, int64_t end) {
            for (int64_t i = first; i < end; ++i) {
                auto& job = jobs_[static_cast<size_t>(i)];
                try {
                    job.mapped = job.map(nullptr);
                } catch (...) {
                    job.failure = std::current_exception();
                }
            }
        });
        for (auto& job : jobs_) {
            if (job.failure) std::rethrow_exception(job.failure);
            if (!job.mapped) job.materialize();
        }
        jobs_.clear();
    }
};

}  // namespace fusionrt::model_io
