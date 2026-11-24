#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include "consistency.hpp"
#include "fasta.hpp"
#include "matrices.hpp"
#include "tree.hpp"

namespace stratamsa {

// Compact alignment representation for a group of items (sequences or clusters).
// For each item index g in 0..ids.size()-1, pos_to_col[g][r] is the 0-based column of residue r.
struct GroupAlignment {
    std::vector<int> ids;
    std::vector<std::vector<int>> pos_to_col;
    int width = 0;
};

// Reusable workspace for MEA DP
struct MEAWorkspace {
    std::vector<float> score_mat;
    std::vector<float> dp_prev, dp_cur;
    std::vector<uint8_t> trace; // 0 = diag, 1 = up (gap in B), 2 = left (gap in A)

    void ensure(int W1, int W2) {
        size_t sz = static_cast<size_t>(W1) * static_cast<size_t>(W2);
        if (score_mat.size() < sz) score_mat.resize(sz);
        size_t cols = static_cast<size_t>(W2) + 1;
        if (dp_prev.size() < cols) dp_prev.resize(cols);
        if (dp_cur.size() < cols) dp_cur.resize(cols);
        size_t tsz = static_cast<size_t>(W1 + 1) * cols;
        if (trace.size() < tsz) trace.resize(tsz);
    }
};

// Align two GroupAlignments A and B by Maximum Expected Accuracy over posterior matrices P.
// Optionally takes `old_colA_glob` and `old_colB_glob` (global columns of A and B before split)
// to compute `out_old_score` in O(W1 + W2) from the already-accumulated score matrix S!
// Optional `mea_gamma` subtracts gamma * wA_col(i) * wB_col(j) (gamma-centroid regularization).
inline GroupAlignment align_groups_mea(const GroupAlignment& A,
                                       const GroupAlignment& B,
                                       const PairwisePosteriors& P,
                                       const std::vector<double>& weights,
                                       MEAWorkspace& ws,
                                       double* out_score = nullptr,
                                       const std::vector<int>* old_colA_glob = nullptr,
                                       const std::vector<int>* old_colB_glob = nullptr,
                                       double* out_old_score = nullptr,
                                       float mea_gamma = 0.0f) {
    const int W1 = A.width;
    const int W2 = B.width;

    if (W1 == 0 || W2 == 0) {
        GroupAlignment merged;
        merged.width = W1 + W2;
        merged.ids.reserve(A.ids.size() + B.ids.size());
        merged.pos_to_col.reserve(A.ids.size() + B.ids.size());
        for (size_t i = 0; i < A.ids.size(); ++i) {
            merged.ids.push_back(A.ids[i]);
            merged.pos_to_col.push_back(A.pos_to_col[i]);
        }
        for (size_t j = 0; j < B.ids.size(); ++j) {
            merged.ids.push_back(B.ids[j]);
            auto p2c = B.pos_to_col[j];
            for (int& c : p2c) c += W1;
            merged.pos_to_col.push_back(std::move(p2c));
        }
        if (out_score) *out_score = 0.0;
        if (out_old_score) *out_old_score = 0.0;
        return merged;
    }

    ws.ensure(W1, W2);
    float* S = ws.score_mat.data();
    std::fill(S, S + static_cast<size_t>(W1) * static_cast<size_t>(W2), 0.0f);

    // Sparse accumulation of weighted pairwise posteriors into W1 x W2 column score matrix
    for (size_t ia = 0; ia < A.ids.size(); ++ia) {
        int idA = A.ids[ia];
        const auto& mapA = A.pos_to_col[ia];
        const double wA = weights[static_cast<size_t>(idA)];
        for (size_t ib = 0; ib < B.ids.size(); ++ib) {
            int idB = B.ids[ib];
            const auto& mapB = B.pos_to_col[ib];
            const float wAB = static_cast<float>(wA * weights[static_cast<size_t>(idB)]);
            const SparseMatrix& Pab = P.at(idA, idB);
            for (int r = 0; r < Pab.rows; ++r) {
                int cA = mapA[static_cast<size_t>(r)];
                float* srow = S + static_cast<size_t>(cA) * static_cast<size_t>(W2);
                const uint32_t k0 = Pab.row_ptr[static_cast<size_t>(r)];
                const uint32_t k1 = Pab.row_ptr[static_cast<size_t>(r + 1)];
                for (uint32_t k = k0; k < k1; ++k) {
                    int cB = mapB[static_cast<size_t>(Pab.col[k])];
                    srow[cB] += wAB * Pab.val[k];
                }
            }
        }
    }

    // Optional gamma-centroid penalty scaled by actual non-gap column weights
    if (mea_gamma > 0.0f) {
        std::vector<float> wcolA(static_cast<size_t>(W1), 0.0f);
        std::vector<float> wcolB(static_cast<size_t>(W2), 0.0f);
        for (size_t ia = 0; ia < A.ids.size(); ++ia) {
            float wa = static_cast<float>(weights[static_cast<size_t>(A.ids[ia])]);
            for (int c : A.pos_to_col[ia]) wcolA[static_cast<size_t>(c)] += wa;
        }
        for (size_t ib = 0; ib < B.ids.size(); ++ib) {
            float wb = static_cast<float>(weights[static_cast<size_t>(B.ids[ib])]);
            for (int c : B.pos_to_col[ib]) wcolB[static_cast<size_t>(c)] += wb;
        }
        for (int i = 0; i < W1; ++i) {
            float gwA = mea_gamma * wcolA[static_cast<size_t>(i)];
            float* srow = S + static_cast<size_t>(i) * static_cast<size_t>(W2);
            for (int j = 0; j < W2; ++j) {
                if (srow[j] > 0.0f) {
                    srow[j] -= gwA * wcolB[static_cast<size_t>(j)];
                }
            }
        }
    }

    // Fast O(W1 + W2) computation of old cross-group objective using sorted global column indices
    if (old_colA_glob && old_colB_glob && out_old_score) {
        double old_sc = 0.0;
        int ia = 0, ib = 0;
        while (ia < W1 && ib < W2) {
            int ga = (*old_colA_glob)[static_cast<size_t>(ia)];
            int gb = (*old_colB_glob)[static_cast<size_t>(ib)];
            if (ga == gb) {
                old_sc += static_cast<double>(S[static_cast<size_t>(ia) * static_cast<size_t>(W2) + static_cast<size_t>(ib)]);
                ++ia; ++ib;
            } else if (ga < gb) {
                ++ia;
            } else {
                ++ib;
            }
        }
        *out_old_score = old_sc;
    }

    // Needleman-Wunsch MEA DP
    const int stride = W2 + 1;
    float* prev = ws.dp_prev.data();
    float* cur  = ws.dp_cur.data();
    uint8_t* tr = ws.trace.data();

    prev[0] = 0.0f;
    tr[0] = 0;
    for (int j = 1; j <= W2; ++j) {
        prev[j] = 0.0f;
        tr[j] = 2; // left
    }

    for (int i = 1; i <= W1; ++i) {
        const float* srow = S + static_cast<size_t>(i - 1) * static_cast<size_t>(W2);
        uint8_t* trow = tr + static_cast<size_t>(i) * static_cast<size_t>(stride);
        cur[0] = 0.0f;
        trow[0] = 1; // up
        float left_val = 0.0f;
        for (int j = 1; j <= W2; ++j) {
            float sc = srow[j - 1];
            float up_val = prev[j];
            float diag_val = prev[j - 1] + sc;

            float best;
            uint8_t dir;
            if (sc > 0.0f && diag_val >= up_val && diag_val >= left_val) {
                best = diag_val;
                dir = 0; // diag
            } else if (up_val >= left_val) {
                best = up_val;
                dir = 1; // up
            } else {
                best = left_val;
                dir = 2; // left
            }
            cur[j] = best;
            trow[j] = dir;
            left_val = best;
        }
        std::swap(prev, cur);
    }

    if (out_score) *out_score = static_cast<double>(prev[W2]);
    // Early exit without traceback if caller is checking improvement and didn't improve!
    if (out_old_score && out_score && *out_score <= *out_old_score + 1e-5 * std::max(1.0, std::fabs(*out_old_score))) {
        return GroupAlignment{};
    }

    // Traceback to build column mappings new_colA[0..W1-1], new_colB[0..W2-1]
    std::vector<uint8_t> ops;
    ops.reserve(static_cast<size_t>(W1 + W2));
    int ci = W1, cj = W2;
    while (ci > 0 || cj > 0) {
        uint8_t dir = tr[static_cast<size_t>(ci) * static_cast<size_t>(stride) + static_cast<size_t>(cj)];
        ops.push_back(dir);
        if (dir == 0) { --ci; --cj; }
        else if (dir == 1) { --ci; }
        else { --cj; }
    }
    std::reverse(ops.begin(), ops.end());

    std::vector<int> mapA_new(static_cast<size_t>(W1));
    std::vector<int> mapB_new(static_cast<size_t>(W2));
    int out_col = 0, ia_pos = 0, ib_pos = 0;
    for (uint8_t op : ops) {
        if (op == 0) {
            mapA_new[static_cast<size_t>(ia_pos++)] = out_col;
            mapB_new[static_cast<size_t>(ib_pos++)] = out_col;
        } else if (op == 1) {
            mapA_new[static_cast<size_t>(ia_pos++)] = out_col;
        } else {
            mapB_new[static_cast<size_t>(ib_pos++)] = out_col;
        }
        ++out_col;
    }

    GroupAlignment merged;
    merged.width = out_col;
    merged.ids.reserve(A.ids.size() + B.ids.size());
    merged.pos_to_col.reserve(A.ids.size() + B.ids.size());
    for (size_t k = 0; k < A.ids.size(); ++k) {
        merged.ids.push_back(A.ids[k]);
        std::vector<int> p2c(A.pos_to_col[k].size());
        for (size_t r = 0; r < p2c.size(); ++r) p2c[r] = mapA_new[static_cast<size_t>(A.pos_to_col[k][r])];
        merged.pos_to_col.push_back(std::move(p2c));
    }
    for (size_t k = 0; k < B.ids.size(); ++k) {
        merged.ids.push_back(B.ids[k]);
        std::vector<int> p2c(B.pos_to_col[k].size());
        for (size_t r = 0; r < p2c.size(); ++r) p2c[r] = mapB_new[static_cast<size_t>(B.pos_to_col[k][r])];
        merged.pos_to_col.push_back(std::move(p2c));
    }
    return merged;
}

// Progressive MEA alignment following a UPGMA GuideTree
inline GroupAlignment progressive_align_mea(const GuideTree& tree,
                                            const PairwisePosteriors& P,
                                            const std::vector<double>& weights,
                                            float mea_gamma = 0.0f) {
    const int N = tree.num_leaves;
    if (N == 0) return {};
    std::vector<GroupAlignment> node_aln(tree.nodes.size());
    for (int i = 0; i < N; ++i) {
        auto& g = node_aln[static_cast<size_t>(i)];
        g.ids = {i};
        int len = P.lengths[static_cast<size_t>(i)];
        g.width = len;
        g.pos_to_col.resize(1);
        g.pos_to_col[0].resize(static_cast<size_t>(len));
        for (int r = 0; r < len; ++r) g.pos_to_col[0][static_cast<size_t>(r)] = r;
    }

    MEAWorkspace ws;
    for (int nid = N; nid < static_cast<int>(tree.nodes.size()); ++nid) {
        const auto& nd = tree.nodes[static_cast<size_t>(nid)];
        node_aln[static_cast<size_t>(nid)] = align_groups_mea(
            node_aln[static_cast<size_t>(nd.left)],
            node_aln[static_cast<size_t>(nd.right)],
            P, weights, ws, nullptr, nullptr, nullptr, nullptr, mea_gamma
        );
        node_aln[static_cast<size_t>(nd.left)] = GroupAlignment{};
        node_aln[static_cast<size_t>(nd.right)] = GroupAlignment{};
    }

    GroupAlignment res;
    const auto& root_aln = node_aln[static_cast<size_t>(tree.root)];
    res.width = root_aln.width;
    res.ids.resize(static_cast<size_t>(N));
    res.pos_to_col.resize(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) res.ids[static_cast<size_t>(i)] = i;
    for (size_t k = 0; k < root_aln.ids.size(); ++k) {
        int id = root_aln.ids[k];
        res.pos_to_col[static_cast<size_t>(id)] = root_aln.pos_to_col[k];
    }
    return res;
}

// Extract compressed sub-alignment for a subset of item ids (removing all-gap columns)
// and also record `out_orig_cols[new_col] = old_global_col`.
inline GroupAlignment extract_subalignment(const GroupAlignment& aln,
                                           const std::vector<int>& subset,
                                           std::vector<int>& out_orig_cols) {
    std::vector<uint8_t> used(static_cast<size_t>(aln.width), 0);
    for (int id : subset) {
        for (int c : aln.pos_to_col[static_cast<size_t>(id)]) {
            used[static_cast<size_t>(c)] = 1;
        }
    }
    std::vector<int> col_map(static_cast<size_t>(aln.width), -1);
    out_orig_cols.clear();
    out_orig_cols.reserve(static_cast<size_t>(aln.width));
    int w = 0;
    for (int c = 0; c < aln.width; ++c) {
        if (used[static_cast<size_t>(c)]) {
            col_map[static_cast<size_t>(c)] = w++;
            out_orig_cols.push_back(c);
        }
    }
    GroupAlignment sub;
    sub.width = w;
    sub.ids = subset;
    sub.pos_to_col.resize(subset.size());
    for (size_t k = 0; k < subset.size(); ++k) {
        const auto& src = aln.pos_to_col[static_cast<size_t>(subset[k])];
        auto& dst = sub.pos_to_col[k];
        dst.resize(src.size());
        for (size_t r = 0; r < src.size(); ++r) dst[r] = col_map[static_cast<size_t>(src[r])];
    }
    return sub;
}

// Fast monotonic iterative bipartition refinement:
// 1. Tree-edge bipartitions (ordered by branch length descending -> fixes divergent subfamilies & orphans first!)
// 2. Deterministic random bipartitions (with early stopping)
inline void iterative_refinement_mea(GroupAlignment& aln,
                                     const GuideTree& tree,
                                     const PairwisePosteriors& P,
                                     const std::vector<double>& weights,
                                     int max_random_iters = 100,
                                     float mea_gamma = 0.0f) {
    const int N = tree.num_leaves;
    if (N <= 2) return;

    MEAWorkspace ws;
    std::vector<int> origA, origB;

    auto try_split = [&](const std::vector<int>& groupA, const std::vector<int>& groupB) -> bool {
        if (groupA.empty() || groupB.empty()) return false;
        GroupAlignment subA = extract_subalignment(aln, groupA, origA);
        GroupAlignment subB = extract_subalignment(aln, groupB, origB);
        double old_sc = 0.0, new_sc = 0.0;
        GroupAlignment merged = align_groups_mea(
            subA, subB, P, weights, ws, &new_sc, &origA, &origB, &old_sc, mea_gamma
        );
        if (!merged.ids.empty()) {
            aln.width = merged.width;
            for (size_t k = 0; k < merged.ids.size(); ++k) {
                aln.pos_to_col[static_cast<size_t>(merged.ids[k])] = std::move(merged.pos_to_col[k]);
            }
            return true;
        }
        return false;
    };

    // Precompute subtree leaf lists for tree-edge cuts
    std::vector<std::vector<int>> sub_leaves(tree.nodes.size());
    for (int i = 0; i < N; ++i) sub_leaves[static_cast<size_t>(i)] = {i};
    for (int nid = N; nid < static_cast<int>(tree.nodes.size()); ++nid) {
        const auto& nd = tree.nodes[static_cast<size_t>(nid)];
        auto& lv = sub_leaves[static_cast<size_t>(nid)];
        const auto& ll = sub_leaves[static_cast<size_t>(nd.left)];
        const auto& lr = sub_leaves[static_cast<size_t>(nd.right)];
        lv.reserve(ll.size() + lr.size());
        lv.insert(lv.end(), ll.begin(), ll.end());
        lv.insert(lv.end(), lr.begin(), lr.end());
    }

    // Collect candidate tree edges sorted by branch_len descending (most divergent subfamilies & orphans first!)
    std::vector<int> cand_edges;
    cand_edges.reserve(tree.nodes.size());
    for (int nid = 0; nid < static_cast<int>(tree.nodes.size()) - 1; ++nid) {
        if (tree.nodes[static_cast<size_t>(nid)].parent == tree.root &&
            nid == tree.nodes[static_cast<size_t>(tree.root)].right) {
            continue;
        }
        cand_edges.push_back(nid);
    }
    std::sort(cand_edges.begin(), cand_edges.end(), [&](int a, int b) {
        double ba = tree.nodes[static_cast<size_t>(a)].branch_len;
        double bb = tree.nodes[static_cast<size_t>(b)].branch_len;
        return (ba != bb) ? (ba > bb) : (a < b);
    });

    int max_sweeps = (N <= 40) ? 2 : 1;
    int max_edges = (N <= 50) ? static_cast<int>(cand_edges.size()) : std::min<int>(static_cast<int>(cand_edges.size()), 90);

    std::vector<uint8_t> inA(static_cast<size_t>(N), 0);
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool improved = false;
        for (int eidx = 0; eidx < max_edges; ++eidx) {
            int nid = cand_edges[static_cast<size_t>(eidx)];
            const auto& gA = sub_leaves[static_cast<size_t>(nid)];
            if (gA.empty() || static_cast<int>(gA.size()) == N) continue;
            std::fill(inA.begin(), inA.end(), 0);
            for (int x : gA) inA[static_cast<size_t>(x)] = 1;
            std::vector<int> gB;
            gB.reserve(static_cast<size_t>(N) - gA.size());
            for (int i = 0; i < N; ++i) if (!inA[static_cast<size_t>(i)]) gB.push_back(i);
            if (try_split(gA, gB)) improved = true;
        }
        if (!improved) break;
    }

    // Deterministic random bipartitions (capped cleanly for large N)
    int rand_budget = (N <= 50) ? max_random_iters : std::min(max_random_iters, 50);
    int patience = (N <= 50) ? 25 : 15;
    std::mt19937 rng(20261123u);
    int no_improve = 0;
    std::vector<int> gA, gB;
    gA.reserve(static_cast<size_t>(N));
    gB.reserve(static_cast<size_t>(N));
    for (int iter = 0; iter < rand_budget; ++iter) {
        gA.clear();
        gB.clear();
        for (int i = 0; i < N; ++i) {
            if (rng() & 1u) gA.push_back(i);
            else gB.push_back(i);
        }
        if (gA.empty() || gB.empty()) continue;
        if (try_split(gA, gB)) {
            no_improve = 0;
        } else {
            ++no_improve;
            if (no_improve >= patience) break;
        }
    }
}

// Convert GroupAlignment of sequences to aligned strings
inline std::vector<std::string> materialize_alignment(const std::vector<Sequence>& seqs,
                                                      const GroupAlignment& aln) {
    const int N = static_cast<int>(seqs.size());
    std::vector<std::string> out(static_cast<size_t>(N), std::string(static_cast<size_t>(aln.width), '-'));
    for (int i = 0; i < N; ++i) {
        const auto& raw = seqs[static_cast<size_t>(i)].raw;
        const auto& p2c = aln.pos_to_col[static_cast<size_t>(i)];
        auto& row = out[static_cast<size_t>(i)];
        for (size_t r = 0; r < raw.size(); ++r) {
            row[static_cast<size_t>(p2c[r])] = raw[r];
        }
    }
    return out;
}

// =========================================================================
// Fast Double-Affine Profile-Profile Progressive Aligner (for large tight clusters)
// =========================================================================
struct FastProfile {
    int width = 0;
    std::vector<int> seq_ids;
    std::vector<std::vector<int>> pos_to_col;
    // Per-column data (width * 20 floats for frequencies, plus gap stats)
    std::vector<float> freq;       // [width * 20]: AA frequencies normalized over non-gap weight
    std::vector<float> occ_int;    // [width]: w_res / (w_res + w_int_gap)
    std::vector<float> gopen_mod;  // [width]: position-specific gap-open modifier in [0.3, 1.0]
    double total_weight = 0.0;
};

inline FastProfile make_singleton_profile(int seq_id, const Sequence& seq, double w) {
    FastProfile p;
    int L = static_cast<int>(seq.enc.size());
    p.width = L;
    p.seq_ids = {seq_id};
    p.pos_to_col.resize(1);
    p.pos_to_col[0].resize(static_cast<size_t>(L));
    p.freq.assign(static_cast<size_t>(L) * NUM_STD_AA, 0.0f);
    p.occ_int.assign(static_cast<size_t>(L), 1.0f);
    p.gopen_mod.assign(static_cast<size_t>(L), 1.0f);
    p.total_weight = w;
    for (int r = 0; r < L; ++r) {
        p.pos_to_col[0][static_cast<size_t>(r)] = r;
        uint8_t aa = seq.enc[static_cast<size_t>(r)];
        float* f = p.freq.data() + static_cast<size_t>(r) * NUM_STD_AA;
        if (aa < NUM_STD_AA) {
            f[aa] = 1.0f;
        } else if (aa == 20) { // B -> D/N
            f[2] = 0.5f; f[3] = 0.5f;
        } else if (aa == 21) { // Z -> Q/E
            f[5] = 0.5f; f[6] = 0.5f;
        } else if (aa == 22) { // J -> I/L
            f[9] = 0.5f; f[10] = 0.5f;
        } else {
            for (int a = 0; a < NUM_STD_AA; ++a) f[a] = static_cast<float>(AA_BG[a]);
        }
    }
    return p;
}

inline FastProfile rebuild_fast_profile(const std::vector<Sequence>& seqs,
                                        const std::vector<double>& weights,
                                        std::vector<int>&& seq_ids,
                                        std::vector<std::vector<int>>&& pos_to_col,
                                        int width) {
    FastProfile p;
    p.width = width;
    p.seq_ids = std::move(seq_ids);
    p.pos_to_col = std::move(pos_to_col);
    p.freq.assign(static_cast<size_t>(width) * NUM_STD_AA, 0.0f);
    p.occ_int.assign(static_cast<size_t>(width), 1.0f);
    p.gopen_mod.assign(static_cast<size_t>(width), 1.0f);

    std::vector<double> w_res(static_cast<size_t>(width), 0.0);
    std::vector<double> w_span(static_cast<size_t>(width), 0.0);
    std::vector<double> w_gap_trans(static_cast<size_t>(width), 0.0);
    double total_w = 0.0;

    for (size_t k = 0; k < p.seq_ids.size(); ++k) {
        int sid = p.seq_ids[k];
        double w = weights[static_cast<size_t>(sid)];
        total_w += w;
        const auto& enc = seqs[static_cast<size_t>(sid)].enc;
        const auto& p2c = p.pos_to_col[k];
        if (enc.empty()) continue;

        int first_c = p2c.front();
        int last_c  = p2c.back();
        for (int c = first_c; c <= last_c; ++c) {
            w_span[static_cast<size_t>(c)] += w;
        }

        int prev_c = first_c - 1;
        for (size_t r = 0; r < enc.size(); ++r) {
            int c = p2c[r];
            if (r > 0 && c > prev_c + 1) {
                // Internal gap opened after prev_c and closed before c
                w_gap_trans[static_cast<size_t>(prev_c)] += w;
                w_gap_trans[static_cast<size_t>(c)] += w;
            }
            prev_c = c;

            w_res[static_cast<size_t>(c)] += w;
            uint8_t aa = enc[r];
            float* f = p.freq.data() + static_cast<size_t>(c) * NUM_STD_AA;
            float wf = static_cast<float>(w);
            if (aa < NUM_STD_AA) {
                f[aa] += wf;
            } else if (aa == 20) {
                f[2] += 0.5f * wf; f[3] += 0.5f * wf;
            } else if (aa == 21) {
                f[5] += 0.5f * wf; f[6] += 0.5f * wf;
            } else if (aa == 22) {
                f[9] += 0.5f * wf; f[10] += 0.5f * wf;
            } else {
                for (int a = 0; a < NUM_STD_AA; ++a) f[a] += wf * static_cast<float>(AA_BG[a]);
            }
        }
    }
    p.total_weight = total_w;

    for (int c = 0; c < width; ++c) {
        double wr = w_res[static_cast<size_t>(c)];
        double ws = w_span[static_cast<size_t>(c)];
        float* f = p.freq.data() + static_cast<size_t>(c) * NUM_STD_AA;
        if (wr > 1e-12) {
            float inv = static_cast<float>(1.0 / wr);
            for (int a = 0; a < NUM_STD_AA; ++a) f[a] *= inv;
        } else {
            for (int a = 0; a < NUM_STD_AA; ++a) f[a] = static_cast<float>(AA_BG[a]);
        }
        // Exact expected gap-open modifier when stepping over a column with internal occupancy occ_int:
        // Gap-vs-gap pairs incur zero cost, so opening/extending a gap against a column scales with occ_int!
        double occ = (ws > 1e-12) ? (wr / ws) : 1.0;
        p.occ_int[static_cast<size_t>(c)] = static_cast<float>(occ);
        double trans_frac = (ws > 1e-12) ? std::min(1.0, w_gap_trans[static_cast<size_t>(c)] / ws) : 0.0;
        double mod = occ * (1.0 - 0.35 * trans_frac);
        if (mod < 0.02) mod = 0.02;
        p.gopen_mod[static_cast<size_t>(c)] = static_cast<float>(mod);
    }
    return p;
}

// 5-state Double-Affine Gotoh DP with free terminal gaps for aligning two FastProfiles
inline FastProfile align_fast_profiles(const FastProfile& A,
                                       const FastProfile& B,
                                       const std::vector<Sequence>& seqs,
                                       const std::vector<double>& weights,
                                       const ScoringModel& model) {
    const int W1 = A.width;
    const int W2 = B.width;
    if (W1 == 0 || W2 == 0) {
        std::vector<int> ids = A.seq_ids;
        ids.insert(ids.end(), B.seq_ids.begin(), B.seq_ids.end());
        std::vector<std::vector<int>> p2c = A.pos_to_col;
        for (auto v : B.pos_to_col) {
            for (int& c : v) c += W1;
            p2c.push_back(std::move(v));
        }
        return rebuild_fast_profile(seqs, weights, std::move(ids), std::move(p2c), W1 + W2);
    }

    // Precompute Q_B = M * freq_B (W2 x 20)
    std::vector<float> QB(static_cast<size_t>(W2) * NUM_STD_AA, 0.0f);
    for (int j = 0; j < W2; ++j) {
        const float* fb = B.freq.data() + static_cast<size_t>(j) * NUM_STD_AA;
        float* qb = QB.data() + static_cast<size_t>(j) * NUM_STD_AA;
        for (int a = 0; a < NUM_STD_AA; ++a) {
            float sum = 0.0f;
            for (int b = 0; b < NUM_STD_AA; ++b) {
                sum += static_cast<float>(model.score[a][b]) * fb[b];
            }
            qb[a] = sum;
        }
    }

    // Precompute W1 x W2 column-column score matrix (in nats), scaled by sqrt(occ_intA * occ_intB)
    std::vector<float> S(static_cast<size_t>(W1) * static_cast<size_t>(W2));
    for (int i = 0; i < W1; ++i) {
        const float* fa = A.freq.data() + static_cast<size_t>(i) * NUM_STD_AA;
        const float oa = A.occ_int[static_cast<size_t>(i)];
        float* srow = S.data() + static_cast<size_t>(i) * static_cast<size_t>(W2);
        for (int j = 0; j < W2; ++j) {
            const float* qb = QB.data() + static_cast<size_t>(j) * NUM_STD_AA;
            float dot = 0.0f;
            for (int a = 0; a < NUM_STD_AA; ++a) dot += fa[a] * qb[a];
            float ob = B.occ_int[static_cast<size_t>(j)];
            float occ = std::sqrt(oa * ob);
            // Positive similarity scales down by occupancy; mismatches stay negative;
            // mild penalty when internal occupancies disagree strongly (prevents rare inserts hitting cores)
            float sc = (dot >= 0.0f) ? (dot * occ) : dot;
            sc -= 0.40f * std::fabs(oa - ob);
            srow[j] = sc;
        }
    }

    // Double-affine gap penalties in natural log units (nats), mild scaling with profile size
    double n_tot = static_cast<double>(A.seq_ids.size() + B.seq_ids.size());
    double size_scale = (n_tot > 20.0) ? std::pow(n_tot / 20.0, 1.0 / 8.0) : 1.0;
    const float go1 = static_cast<float>(-3.6 * size_scale);
    const float ge1 = static_cast<float>(-0.35 * size_scale);
    const float go2 = static_cast<float>(-7.0 * size_scale);
    const float ge2 = static_cast<float>(-0.02 * size_scale);
    const float ge_term = -0.001f; // Near-free terminal gaps

    const float NEG_INF = -1e20f;
    const int stride = W2 + 1;

    // 5 DP states: 0=M, 1=Ix (short), 2=Iy (short), 3=Lx (long), 4=Ly (long)
    std::vector<float> pM(stride, NEG_INF), pIx(stride, NEG_INF), pIy(stride, NEG_INF), pLx(stride, NEG_INF), pLy(stride, NEG_INF);
    std::vector<float> cM(stride, NEG_INF), cIx(stride, NEG_INF), cIy(stride, NEG_INF), cLx(stride, NEG_INF), cLy(stride, NEG_INF);

    // Compact traceback byte per cell:
    // bits 0..2: pred of M (0..4)
    // bit 3: Ix came from Ix (1) vs M (0)
    // bit 4: Iy came from Iy (1) vs M (0)
    // bit 5: Lx came from Lx (1) vs M (0)
    // bits 6..7: Ly came from M(0), Ly(1), Lx(2)
    std::vector<uint8_t> trace(static_cast<size_t>(W1 + 1) * static_cast<size_t>(stride), 0);

    // Row 0: free leading Y-gap via Ly
    pM[0] = 0.0f;
    for (int j = 1; j <= W2; ++j) {
        pLy[j] = static_cast<float>(j) * ge_term;
        trace[static_cast<size_t>(j)] = static_cast<uint8_t>((j == 1 ? 0 : 1) << 6);
    }

    for (int i = 1; i <= W1; ++i) {
        const float* srow = S.data() + static_cast<size_t>(i - 1) * static_cast<size_t>(W2);
        uint8_t* trow = trace.data() + static_cast<size_t>(i) * static_cast<size_t>(stride);
        const float modA = A.gopen_mod[static_cast<size_t>(i - 1)];
        const float occA = A.occ_int[static_cast<size_t>(i - 1)];

        cM[0] = NEG_INF;
        cIx[0] = NEG_INF;
        cIy[0] = NEG_INF;
        cLy[0] = NEG_INF;
        cLx[0] = static_cast<float>(i) * ge_term;
        trow[0] = static_cast<uint8_t>((i == 1 ? 0 : 1) << 5);

        // Vertical move (Ix/Lx) aligns col i-1 of A against gap in B -> cost scales with occA / modA!
        const float go1_v_base = go1 * modA;
        const float go2_v_base = go2 * modA;
        const float ge1_v_base = ge1 * occA;
        const float ge2_v_base = ge2 * occA;

        for (int j = 1; j <= W2; ++j) {
            const float modB = B.gopen_mod[static_cast<size_t>(j - 1)];
            const float occB = B.occ_int[static_cast<size_t>(j - 1)];
            // Horizontal move (Iy/Ly) aligns gap in A against col j-1 of B -> cost scales with occB / modB!
            const float go1_term_h = (i == W1) ? 0.0f : (go1 * modB);
            const float go2_term_h = (i == W1) ? 0.0f : (go2 * modB);
            const float ge1_h = (i == W1) ? ge_term : (ge1 * occB);
            const float ge2_h = (i == W1) ? ge_term : (ge2 * occB);

            const float go1_term_v = (j == W2) ? 0.0f : go1_v_base;
            const float go2_term_v = (j == W2) ? 0.0f : go2_v_base;
            const float ge1_v = (j == W2) ? ge_term : ge1_v_base;
            const float ge2_v = (j == W2) ? ge_term : ge2_v_base;

            // M(i, j)
            float best_m = pM[j - 1];
            uint8_t bm = 0;
            if (pIx[j - 1] > best_m) { best_m = pIx[j - 1]; bm = 1; }
            if (pIy[j - 1] > best_m) { best_m = pIy[j - 1]; bm = 2; }
            if (pLx[j - 1] > best_m) { best_m = pLx[j - 1]; bm = 3; }
            if (pLy[j - 1] > best_m) { best_m = pLy[j - 1]; bm = 4; }
            cM[j] = best_m + srow[j - 1];

            // Ix(i, j) (gap in B, emit col i-1 from A)
            float ix_m = pM[j] + go1_term_v + ge1_v;
            float ix_x = pIx[j] + ge1_v;
            uint8_t bix = 0;
            if (ix_x > ix_m) { cIx[j] = ix_x; bix = 1; }
            else { cIx[j] = ix_m; bix = 0; }

            // Lx(i, j)
            float lx_m = pM[j] + go2_term_v + ge2_v;
            float lx_x = pLx[j] + ge2_v;
            uint8_t blx = 0;
            if (lx_x > lx_m) { cLx[j] = lx_x; blx = 1; }
            else { cLx[j] = lx_m; blx = 0; }

            // Iy(i, j) (gap in A, emit col j-1 from B)
            float iy_m = cM[j - 1] + go1_term_h + ge1_h;
            float iy_y = cIy[j - 1] + ge1_h;
            uint8_t biy = 0;
            if (iy_y > iy_m) { cIy[j] = iy_y; biy = 1; }
            else { cIy[j] = iy_m; biy = 0; }

            // Ly(i, j) (allow Lx -> Ly for double-sided unaligned blocks)
            float ly_m = cM[j - 1] + go2_term_h + ge2_h;
            float ly_y = cLy[j - 1] + ge2_h;
            float ly_x = cLx[j - 1] + go2_term_h + ge2_h;
            uint8_t bly = 0;
            float best_ly = ly_m;
            if (ly_y > best_ly) { best_ly = ly_y; bly = 1; }
            if (ly_x > best_ly) { best_ly = ly_x; bly = 2; }
            cLy[j] = best_ly;

            trow[j] = static_cast<uint8_t>(bm | (bix << 3) | (biy << 4) | (blx << 5) | (bly << 6));
        }
        std::swap(pM, cM);
        std::swap(pIx, cIx);
        std::swap(pIy, cIy);
        std::swap(pLx, cLx);
        std::swap(pLy, cLy);
    }

    // Pick best ending state at (W1, W2)
    float ends[5] = {pM[W2], pIx[W2], pIy[W2], pLx[W2], pLy[W2]};
    int state = 0;
    for (int s = 1; s < 5; ++s) if (ends[s] > ends[state]) state = s;

    std::vector<uint8_t> ops;
    ops.reserve(static_cast<size_t>(W1 + W2));
    int ci = W1, cj = W2;
    while (ci > 0 || cj > 0) {
        uint8_t t = trace[static_cast<size_t>(ci) * static_cast<size_t>(stride) + static_cast<size_t>(cj)];
        if (state == 0) {
            ops.push_back(0);
            state = t & 7u;
            --ci; --cj;
        } else if (state == 1) {
            ops.push_back(1);
            state = ((t >> 3) & 1u) ? 1 : 0;
            --ci;
        } else if (state == 2) {
            ops.push_back(2);
            state = ((t >> 4) & 1u) ? 2 : 0;
            --cj;
        } else if (state == 3) {
            ops.push_back(1);
            state = ((t >> 5) & 1u) ? 3 : 0;
            --ci;
        } else {
            ops.push_back(2);
            uint8_t bly = (t >> 6) & 3u;
            state = (bly == 0) ? 0 : ((bly == 1) ? 4 : 3);
            --cj;
        }
    }
    std::reverse(ops.begin(), ops.end());

    std::vector<int> mapA(static_cast<size_t>(W1)), mapB(static_cast<size_t>(W2));
    int out_col = 0, ia = 0, ib = 0;
    for (uint8_t op : ops) {
        if (op == 0) { mapA[static_cast<size_t>(ia++)] = out_col; mapB[static_cast<size_t>(ib++)] = out_col; }
        else if (op == 1) { mapA[static_cast<size_t>(ia++)] = out_col; }
        else { mapB[static_cast<size_t>(ib++)] = out_col; }
        ++out_col;
    }

    std::vector<int> ids;
    ids.reserve(A.seq_ids.size() + B.seq_ids.size());
    std::vector<std::vector<int>> p2c;
    p2c.reserve(A.seq_ids.size() + B.seq_ids.size());
    for (size_t k = 0; k < A.seq_ids.size(); ++k) {
        ids.push_back(A.seq_ids[k]);
        std::vector<int> v(A.pos_to_col[k].size());
        for (size_t r = 0; r < v.size(); ++r) v[r] = mapA[static_cast<size_t>(A.pos_to_col[k][r])];
        p2c.push_back(std::move(v));
    }
    for (size_t k = 0; k < B.seq_ids.size(); ++k) {
        ids.push_back(B.seq_ids[k]);
        std::vector<int> v(B.pos_to_col[k].size());
        for (size_t r = 0; r < v.size(); ++r) v[r] = mapB[static_cast<size_t>(B.pos_to_col[k][r])];
        p2c.push_back(std::move(v));
    }
    return rebuild_fast_profile(seqs, weights, std::move(ids), std::move(p2c), out_col);
}

// Progressive FastProfile alignment on a GuideTree over a subset of sequences
inline GroupAlignment align_subset_profile_progressive(const std::vector<Sequence>& sub_seqs,
                                                       const GuideTree& sub_tree,
                                                       const std::vector<double>& sub_weights,
                                                       const ScoringModel& model) {
    const int M = static_cast<int>(sub_seqs.size());
    std::vector<FastProfile> profs(sub_tree.nodes.size());
    for (int i = 0; i < M; ++i) {
        profs[static_cast<size_t>(i)] = make_singleton_profile(i, sub_seqs[static_cast<size_t>(i)], sub_weights[static_cast<size_t>(i)]);
    }
    for (int nid = M; nid < static_cast<int>(sub_tree.nodes.size()); ++nid) {
        const auto& nd = sub_tree.nodes[static_cast<size_t>(nid)];
        profs[static_cast<size_t>(nid)] = align_fast_profiles(
            profs[static_cast<size_t>(nd.left)],
            profs[static_cast<size_t>(nd.right)],
            sub_seqs, sub_weights, model
        );
        profs[static_cast<size_t>(nd.left)] = FastProfile{};
        profs[static_cast<size_t>(nd.right)] = FastProfile{};
    }
    const auto& root_p = profs[static_cast<size_t>(sub_tree.root)];
    GroupAlignment res;
    res.width = root_p.width;
    res.ids.resize(static_cast<size_t>(M));
    res.pos_to_col.resize(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) res.ids[static_cast<size_t>(i)] = i;
    for (size_t k = 0; k < root_p.seq_ids.size(); ++k) {
        res.pos_to_col[static_cast<size_t>(root_p.seq_ids[k])] = root_p.pos_to_col[k];
    }
    return res;
}

} // namespace stratamsa
