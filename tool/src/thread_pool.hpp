#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

namespace stratamsa {

inline void enable_ftz_daz() {
#if defined(__x86_64__) || defined(_M_X64)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
}

template <typename Fn>
inline void parallel_for(size_t n, int num_threads, Fn&& fn, size_t chunk = 1) {
    if (n == 0) return;
    int t = std::max(1, num_threads);
    if (t == 1 || n <= chunk) {
        enable_ftz_daz();
        for (size_t i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    int workers = static_cast<int>(std::min<size_t>(static_cast<size_t>(t), (n + chunk - 1) / chunk));
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers - 1));

    auto worker_loop = [&](int tid) {
        enable_ftz_daz();
        while (true) {
            size_t start = next_idx.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= n) break;
            size_t end = std::min(n, start + chunk);
            for (size_t i = start; i < end; ++i) {
                fn(i, tid);
            }
        }
    };

    for (int tid = 1; tid < workers; ++tid) {
        threads.emplace_back(worker_loop, tid);
    }
    worker_loop(0);
    for (auto& th : threads) th.join();
}

} // namespace stratamsa
