#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "fasta.hpp"
#include "thread_pool.hpp"

namespace stratamsa {

// Exact 64-bit word-parallel LCS (Hyyrö / Crochemore bit-parallel recurrence).
// Computes N x N symmetric distance matrix d(i, j) = 1 - LCS(i, j) / min(|i|, |j|)
// plus an indel-length regularization term to separate length-mismatched sequences smoothly.
inline std::vector<float> compute_lcs_distance_matrix(const std::vector<Sequence>& seqs,
                                                      int num_threads) {
    const int N = static_cast<int>(seqs.size());
    std::vector<float> dist(static_cast<size_t>(N) * static_cast<size_t>(N), 0.0f);
    if (N <= 1) return dist;

    // Pre-encode Pe bitmasks for each sequence
    struct BitProfile {
        int len = 0;
        int words = 0;
        uint64_t last_mask = ~0ULL;
        std::vector<uint64_t> pe; // [NUM_ALPHA * words]
    };
    std::vector<BitProfile> profs(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        auto& bp = profs[static_cast<size_t>(i)];
        bp.len = static_cast<int>(seqs[i].enc.size());
        bp.words = (bp.len + 63) / 64;
        int rem = bp.len & 63;
        bp.last_mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1ULL);
        bp.pe.assign(static_cast<size_t>(NUM_ALPHA) * static_cast<size_t>(bp.words), 0ULL);
        for (int p = 0; p < bp.len; ++p) {
            uint8_t aa = seqs[i].enc[static_cast<size_t>(p)];
            if (aa < NUM_ALPHA) {
                bp.pe[static_cast<size_t>(aa) * static_cast<size_t>(bp.words) + static_cast<size_t>(p >> 6)]
                    |= (1ULL << (p & 63));
            }
        }
    }

    // Parallel over rows i (upper triangular j > i)
    // Dynamic chunk=1 balances row lengths cleanly
    parallel_for(static_cast<size_t>(N), num_threads, [&](size_t ii, int) {
        int i = static_cast<int>(ii);
        const auto& bpA = profs[static_cast<size_t>(i)];
        const int W = bpA.words;
        std::vector<uint64_t> S(static_cast<size_t>(std::max(1, W)));

        for (int j = i + 1; j < N; ++j) {
            const auto& seqB = seqs[static_cast<size_t>(j)].enc;
            const int lenA = bpA.len;
            const int lenB = static_cast<int>(seqB.size());
            if (lenA == 0 || lenB == 0) {
                float d = (lenA == lenB) ? 0.0f : 1.0f;
                dist[static_cast<size_t>(i) * N + j] = d;
                dist[static_cast<size_t>(j) * N + i] = d;
                continue;
            }
            for (int w = 0; w < W; ++w) S[static_cast<size_t>(w)] = ~0ULL;

            if (W == 1) {
                uint64_t s = ~0ULL;
                const uint64_t* pe = bpA.pe.data();
                for (int k = 0; k < lenB; ++k) {
                    uint64_t u = s & pe[seqB[static_cast<size_t>(k)]];
                    s = (s + u) | (s ^ u);
                }
                int ones = __builtin_popcountll(s & bpA.last_mask);
                int lcs = lenA - ones;
                int min_len = std::min(lenA, lenB);
                int max_len = std::max(lenA, lenB);
                // Combine min-len LCS similarity (robust to terminal extensions/fragments)
                // with mild length-ratio awareness
                float sim_min = static_cast<float>(lcs) / static_cast<float>(min_len);
                float sim_indel = 1.0f - static_cast<float>(lenA + lenB - 2 * lcs)
                                       / static_cast<float>(lenA + lenB);
                float d = 1.0f - (0.75f * sim_min + 0.25f * sim_indel);
                if (d < 0.0f) d = 0.0f;
                if (d > 1.0f) d = 1.0f;
                (void)max_len;
                dist[static_cast<size_t>(i) * N + j] = d;
                dist[static_cast<size_t>(j) * N + i] = d;
            } else {
                const uint64_t* pe = bpA.pe.data();
                for (int k = 0; k < lenB; ++k) {
                    const uint64_t* pe_b = pe + static_cast<size_t>(seqB[static_cast<size_t>(k)]) * static_cast<size_t>(W);
                    uint64_t carry = 0;
                    for (int w = 0; w < W; ++w) {
                        uint64_t s = S[static_cast<size_t>(w)];
                        uint64_t u = s & pe_b[w];
                        uint64_t sum1 = s + u;
                        uint64_t c1 = (sum1 < s) ? 1ULL : 0ULL;
                        uint64_t sum2 = sum1 + carry;
                        uint64_t c2 = (sum2 < sum1) ? 1ULL : 0ULL;
                        carry = c1 | c2;
                        S[static_cast<size_t>(w)] = sum2 | (s ^ u);
                    }
                }
                int ones = 0;
                for (int w = 0; w < W - 1; ++w) ones += __builtin_popcountll(S[static_cast<size_t>(w)]);
                ones += __builtin_popcountll(S[static_cast<size_t>(W - 1)] & bpA.last_mask);
                int lcs = lenA - ones;
                int min_len = std::min(lenA, lenB);
                float sim_min = static_cast<float>(lcs) / static_cast<float>(min_len);
                float sim_indel = 1.0f - static_cast<float>(lenA + lenB - 2 * lcs)
                                       / static_cast<float>(lenA + lenB);
                float d = 1.0f - (0.75f * sim_min + 0.25f * sim_indel);
                if (d < 0.0f) d = 0.0f;
                if (d > 1.0f) d = 1.0f;
                dist[static_cast<size_t>(i) * N + j] = d;
                dist[static_cast<size_t>(j) * N + i] = d;
            }
        }
    }, 1);

    return dist;
}

struct TreeNode {
    int left = -1;
    int right = -1;
    int parent = -1;
    int size = 1;
    double height = 0.0;
    double branch_len = 0.0; // length to parent
};

struct GuideTree {
    int num_leaves = 0;
    int root = 0;
    std::vector<TreeNode> nodes; // 0..num_leaves-1 are leaves; num_leaves..2*num_leaves-2 are internal
};

// Exact O(N^2) UPGMA via Nearest-Neighbor Chain algorithm
inline GuideTree build_upgma_tree(int N, const std::vector<float>& dist_in) {
    GuideTree tree;
    tree.num_leaves = N;
    if (N == 0) return tree;
    if (N == 1) {
        tree.nodes.resize(1);
        tree.root = 0;
        return tree;
    }

    tree.nodes.resize(static_cast<size_t>(2 * N - 1));
    for (int i = 0; i < N; ++i) {
        tree.nodes[static_cast<size_t>(i)].size = 1;
        tree.nodes[static_cast<size_t>(i)].height = 0.0;
    }

    // Active cluster slots 0..N-1 map to node IDs
    std::vector<int> slot_node(static_cast<size_t>(N));
    std::vector<int> slot_size(static_cast<size_t>(N), 1);
    std::vector<bool> alive(static_cast<size_t>(N), true);
    for (int i = 0; i < N; ++i) slot_node[static_cast<size_t>(i)] = i;

    std::vector<double> D(static_cast<size_t>(N) * static_cast<size_t>(N));
    for (size_t i = 0; i < D.size(); ++i) D[i] = static_cast<double>(dist_in[i]);

    std::vector<int> chain;
    chain.reserve(static_cast<size_t>(N));
    int next_node = N;
    int alive_count = N;

    while (alive_count > 1) {
        if (chain.empty()) {
            for (int i = 0; i < N; ++i) {
                if (alive[static_cast<size_t>(i)]) {
                    chain.push_back(i);
                    break;
                }
            }
        }
        int u = chain.back();
        // Find nearest neighbor v of u among alive slots
        int best_v = -1;
        double best_d = std::numeric_limits<double>::infinity();
        const double* row_u = D.data() + static_cast<size_t>(u) * static_cast<size_t>(N);
        for (int v = 0; v < N; ++v) {
            if (!alive[static_cast<size_t>(v)] || v == u) continue;
            double dv = row_u[v];
            if (dv < best_d) {
                best_d = dv;
                best_v = v;
            }
        }

        if (chain.size() >= 2 && best_v == chain[chain.size() - 2]) {
            // Mutual nearest neighbors: merge u and best_v!
            chain.pop_back();
            chain.pop_back();
            int a = best_v;
            int b = u;
            if (a > b) std::swap(a, b);

            int na = slot_node[static_cast<size_t>(a)];
            int nb = slot_node[static_cast<size_t>(b)];
            int sa = slot_size[static_cast<size_t>(a)];
            int sb = slot_size[static_cast<size_t>(b)];
            double h = 0.5 * std::max(0.0, best_d);
            // Enforce ultrametric monotonicity
            double min_h = std::max(tree.nodes[static_cast<size_t>(na)].height,
                                    tree.nodes[static_cast<size_t>(nb)].height);
            if (h < min_h) h = min_h;

            int nid = next_node++;
            auto& nd = tree.nodes[static_cast<size_t>(nid)];
            nd.left = na;
            nd.right = nb;
            nd.size = sa + sb;
            nd.height = h;
            tree.nodes[static_cast<size_t>(na)].parent = nid;
            tree.nodes[static_cast<size_t>(nb)].parent = nid;
            tree.nodes[static_cast<size_t>(na)].branch_len = std::max(0.0, h - tree.nodes[static_cast<size_t>(na)].height);
            tree.nodes[static_cast<size_t>(nb)].branch_len = std::max(0.0, h - tree.nodes[static_cast<size_t>(nb)].height);

            // Update distances into slot a, deactivate slot b
            double inv_s = 1.0 / static_cast<double>(sa + sb);
            for (int k = 0; k < N; ++k) {
                if (!alive[static_cast<size_t>(k)] || k == a || k == b) continue;
                double d_ak = (sa * D[static_cast<size_t>(a) * N + k] +
                               sb * D[static_cast<size_t>(b) * N + k]) * inv_s;
                D[static_cast<size_t>(a) * N + k] = d_ak;
                D[static_cast<size_t>(k) * N + a] = d_ak;
            }
            slot_node[static_cast<size_t>(a)] = nid;
            slot_size[static_cast<size_t>(a)] = sa + sb;
            alive[static_cast<size_t>(b)] = false;
            alive_count--;
        } else {
            chain.push_back(best_v);
        }
    }

    tree.root = next_node - 1;
    return tree;
}

// Gerstein-Sonnhammer-Chothia (GSC) / Clustal-style phylogenetic sequence weights from guide tree.
// Returns weights normalized so sum(w) == N (mean weight = 1.0).
inline std::vector<double> compute_tree_weights(const GuideTree& tree) {
    const int N = tree.num_leaves;
    std::vector<double> w(static_cast<size_t>(N), 1.0);
    if (N <= 1) return w;

    // Bottom-up GSC weights: each internal node distributes its incoming branch length
    // proportionally to the existing weights of its leaves!
    std::vector<std::vector<int>> sub_leaves(tree.nodes.size());
    for (int i = 0; i < N; ++i) {
        sub_leaves[static_cast<size_t>(i)] = {i};
        w[static_cast<size_t>(i)] = tree.nodes[static_cast<size_t>(i)].branch_len;
    }

    // Internal nodes are numbered N..2N-2 in exact topological (bottom-up) order!
    for (int nid = N; nid < static_cast<int>(tree.nodes.size()); ++nid) {
        const auto& nd = tree.nodes[static_cast<size_t>(nid)];
        auto& lv = sub_leaves[static_cast<size_t>(nid)];
        const auto& ll = sub_leaves[static_cast<size_t>(nd.left)];
        const auto& lr = sub_leaves[static_cast<size_t>(nd.right)];
        lv.reserve(ll.size() + lr.size());
        lv.insert(lv.end(), ll.begin(), ll.end());
        lv.insert(lv.end(), lr.begin(), lr.end());

        double b = nd.branch_len;
        if (b > 0.0) {
            double sub_sum = 0.0;
            for (int l : lv) sub_sum += w[static_cast<size_t>(l)];
            if (sub_sum > 1e-12) {
                double scale = 1.0 + b / sub_sum;
                for (int l : lv) w[static_cast<size_t>(l)] *= scale;
            } else {
                double add = b / static_cast<double>(lv.size());
                for (int l : lv) w[static_cast<size_t>(l)] += add;
            }
        }
    }

    // Guard against all-zero branch lengths (e.g. identical distances)
    double total = 0.0;
    for (double v : w) total += v;
    if (total <= 1e-12) {
        std::fill(w.begin(), w.end(), 1.0);
    } else {
        double norm = static_cast<double>(N) / total;
        for (double& v : w) v *= norm;
    }
    return w;
}

} // namespace stratamsa
