#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "pair_hmm.hpp"
#include "thread_pool.hpp"

namespace stratamsa {

struct PairwisePosteriors {
    int N = 0;
    std::vector<int> lengths;
    std::vector<SparseMatrix> mat;

    PairwisePosteriors() = default;
    PairwisePosteriors(int n, const std::vector<int>& lens)
        : N(n), lengths(lens), mat(static_cast<size_t>(n) * static_cast<size_t>(n)) {}

    SparseMatrix& at(int i, int j) {
        return mat[static_cast<size_t>(i) * static_cast<size_t>(N) + static_cast<size_t>(j)];
    }
    const SparseMatrix& at(int i, int j) const {
        return mat[static_cast<size_t>(i) * static_cast<size_t>(N) + static_cast<size_t>(j)];
    }

    void populate_transposes(int num_threads) {
        std::vector<std::pair<int, int>> pairs;
        pairs.reserve(static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2);
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j)
                pairs.emplace_back(i, j);

        parallel_for(pairs.size(), num_threads, [&](size_t idx, int) {
            int i = pairs[idx].first;
            int j = pairs[idx].second;
            at(j, i) = at(i, j).transpose();
        }, 4);
    }
};

// Cache-blocked, similarity-modulated, sequence-weighted probabilistic consistency transformation:
//   w_eff(z | x, y) = w_z * sqrt(max(0.05, sim(x, z)) * max(0.05, sim(z, y)))
//   w_self(x, y)    = max(w_x + w_y, self_frac * sum_{z != x, y} w_eff(z | x, y))
//   P'_{xy} = ( w_self * P_{xy} + sum_{z != x, y} w_eff(z | x, y) * (P_{xz} * P_{zy}) ) / W_total
// Processes blocks of ROW_BLK rows with intermediate z on the outer loop for L1/L2 cache locality.
inline PairwisePosteriors consistency_transform(const PairwisePosteriors& cur,
                                                const std::vector<double>& weights,
                                                const std::vector<float>& sim_mat,
                                                int num_threads,
                                                float cutoff = 0.001f,
                                                int max_bridges = 0,
                                                int max_per_row = 10,
                                                double self_frac = 0.20) {
    const int N = cur.N;
    PairwisePosteriors next(N, cur.lengths);
    if (N <= 2) {
        next = cur;
        return next;
    }

    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2);
    for (int x = 0; x < N; ++x)
        for (int y = x + 1; y < N; ++y)
            pairs.emplace_back(x, y);

    int max_len = 0;
    for (int l : cur.lengths) if (l > max_len) max_len = l;

    constexpr int ROW_BLK = 16;
    int workers = std::max(1, num_threads);

    struct ThreadBuf {
        std::vector<float> acc; // [ROW_BLK * max_len]
        std::vector<uint32_t> touched[ROW_BLK];
        std::vector<std::pair<uint32_t, float>> row_out;
        std::vector<std::pair<float, int>> bridges;
    };
    std::vector<ThreadBuf> bufs(static_cast<size_t>(workers));
    for (auto& b : bufs) {
        b.acc.assign(static_cast<size_t>(ROW_BLK) * static_cast<size_t>(max_len), 0.0f);
        for (int br = 0; br < ROW_BLK; ++br) b.touched[br].reserve(64);
        b.row_out.reserve(64);
        b.bridges.reserve(static_cast<size_t>(N));
    }

    const bool has_sim = (sim_mat.size() == static_cast<size_t>(N) * static_cast<size_t>(N));

    parallel_for(pairs.size(), workers, [&](size_t pidx, int tid) {
        const int x = pairs[pidx].first;
        const int y = pairs[pidx].second;
        const int Lx = cur.lengths[x];
        const int Ly = cur.lengths[y];
        if (Lx == 0 || Ly == 0) {
            next.at(x, y) = SparseMatrix(Lx, Ly);
            return;
        }

        auto& buf = bufs[static_cast<size_t>(tid)];
        auto& bridges = buf.bridges;
        bridges.clear();

        // Score all candidate intermediate bridges z by phylogenetic weight * triangle similarity
        for (int z = 0; z < N; ++z) {
            if (z == x || z == y) continue;
            double wz = weights[static_cast<size_t>(z)];
            if (has_sim) {
                double sxz = std::max(0.05, static_cast<double>(sim_mat[static_cast<size_t>(x) * N + z]));
                double szy = std::max(0.05, static_cast<double>(sim_mat[static_cast<size_t>(z) * N + y]));
                wz *= std::sqrt(sxz * szy);
            }
            bridges.emplace_back(static_cast<float>(wz), z);
        }

        // For large N, select the top max_bridges most informative bridges for this pair (x, y)
        if (max_bridges > 0 && static_cast<int>(bridges.size()) > max_bridges) {
            std::nth_element(bridges.begin(), bridges.begin() + max_bridges, bridges.end(),
                             [](const auto& a, const auto& b) {
                                 return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                             });
            bridges.resize(static_cast<size_t>(max_bridges));
            std::sort(bridges.begin(), bridges.end(),
                      [](const auto& a, const auto& b) { return a.second < b.second; });
        }

        double w_rest = 0.0;
        for (const auto& bz : bridges) w_rest += static_cast<double>(bz.first);
        double wxy_base = weights[static_cast<size_t>(x)] + weights[static_cast<size_t>(y)];
        double wxy_eff = (self_frac > 0.0) ? std::max(wxy_base, self_frac * w_rest) : wxy_base;
        double w_sum = wxy_eff + w_rest;
        const float inv_wsum = (w_sum > 0.0) ? static_cast<float>(1.0 / w_sum) : 1.0f;
        const float wxy_f = static_cast<float>(wxy_eff);

        const SparseMatrix& Pxy = cur.at(x, y);
        SparseMatrix out(Lx, Ly);
        out.col.reserve(Pxy.nnz() * 2 + 64);
        out.val.reserve(Pxy.nnz() * 2 + 64);

        const size_t row_stride = static_cast<size_t>(Ly);

        for (int r0 = 0; r0 < Lx; r0 += ROW_BLK) {
            const int blk = std::min(ROW_BLK, Lx - r0);
            for (int b = 0; b < blk; ++b) {
                buf.touched[b].clear();
                int r = r0 + b;
                float* acc_r = buf.acc.data() + static_cast<size_t>(b) * row_stride;
                const uint32_t k0 = Pxy.row_ptr[static_cast<size_t>(r)];
                const uint32_t k1 = Pxy.row_ptr[static_cast<size_t>(r + 1)];
                for (uint32_t k = k0; k < k1; ++k) {
                    uint32_t c = Pxy.col[k];
                    if (acc_r[c] == 0.0f) buf.touched[b].push_back(c);
                    acc_r[c] += wxy_f * Pxy.val[k];
                }
            }

            // Outer loop over bridge z keeps Pxz[r0..r0+blk] and Pzy hot in L1/L2 cache!
            for (const auto& [wz, z] : bridges) {
                const SparseMatrix& Pxz = cur.at(x, z);
                const SparseMatrix& Pzy = cur.at(z, y);
                for (int b = 0; b < blk; ++b) {
                    const int r = r0 + b;
                    const uint32_t s1 = Pxz.row_ptr[static_cast<size_t>(r)];
                    const uint32_t e1 = Pxz.row_ptr[static_cast<size_t>(r + 1)];
                    if (s1 == e1) continue;
                    float* acc_r = buf.acc.data() + static_cast<size_t>(b) * row_stride;
                    auto& tch = buf.touched[b];
                    for (uint32_t k1 = s1; k1 < e1; ++k1) {
                        const uint32_t m = Pxz.col[k1];
                        const float wv1 = wz * Pxz.val[k1];
                        const uint32_t s2 = Pzy.row_ptr[m];
                        const uint32_t e2 = Pzy.row_ptr[m + 1];
                        for (uint32_t k2 = s2; k2 < e2; ++k2) {
                            const uint32_t c = Pzy.col[k2];
                            if (acc_r[c] == 0.0f) tch.push_back(c);
                            acc_r[c] += wv1 * Pzy.val[k2];
                        }
                    }
                }
            }

            // Finalize, relative-threshold prune (keeps weak orphans while trimming tiny noise off sharp rows!), and zero touched slots
            for (int b = 0; b < blk; ++b) {
                const int r = r0 + b;
                float* acc_r = buf.acc.data() + static_cast<size_t>(b) * row_stride;
                auto& row_out = buf.row_out;
                row_out.clear();
                float row_max = 0.0f;
                for (uint32_t c : buf.touched[b]) {
                    float v = acc_r[c] * inv_wsum;
                    if (v > row_max) row_max = v;
                }
                const float eff_cut = std::max(cutoff, 0.04f * row_max);
                for (uint32_t c : buf.touched[b]) {
                    float v = acc_r[c] * inv_wsum;
                    acc_r[c] = 0.0f;
                    if (v >= eff_cut) row_out.emplace_back(c, v);
                }
                if (max_per_row > 0 && static_cast<int>(row_out.size()) > max_per_row) {
                    prune_row_topk(row_out, max_per_row);
                } else {
                    std::sort(row_out.begin(), row_out.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                }
                for (const auto& kv : row_out) {
                    out.col.push_back(kv.first);
                    out.val.push_back(kv.second);
                }
                out.row_ptr[static_cast<size_t>(r + 1)] = static_cast<uint32_t>(out.col.size());
            }
        }

        next.at(x, y) = std::move(out);
    }, 2);

    next.populate_transposes(workers);
    return next;
}

} // namespace stratamsa
