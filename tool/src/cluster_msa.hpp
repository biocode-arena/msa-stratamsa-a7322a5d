#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <string>
#include <vector>
#include "consistency.hpp"
#include "fasta.hpp"
#include "matrices.hpp"
#include "pair_hmm.hpp"
#include "profile_hmm.hpp"
#include "progressive.hpp"
#include "thread_pool.hpp"
#include "tree.hpp"

namespace stratamsa {

struct AlignConfig {
    int direct_consistency_max_n = 160;   // Full all-pairs sequence consistency up to this N_uniq
    int max_clusters = 60;                // Target K clusters for large N_uniq (e.g. N=1000)
    int intra_cluster_cons_max_n = 20;    // Run sequence-level consistency inside clusters <= this size
    int consistency_rounds = 2;           // Number of consistency transformation rounds
    int max_random_refinement = 80;       // Random bipartition refinement iterations
    float posterior_cutoff = 0.01f;       // Sparsification threshold after Forward-Backward
    float consistency_cutoff = 0.001f;    // Sparsification threshold after consistency (preserves weak orphan signals!)
    int max_per_row = 10;                 // Top-k sparsity cap per row
    double consistency_self_frac = 0.20;  // Direct self-term floor in consistency transform
    float mea_gamma = 0.0f;               // MEA threshold (0.0 = exact MEA)

    // 4-Model Stratified Ensemble weights (Global 5-state HMM + Stiff 3-state Free-End PF
    // + Local 5-state Remote PF + Soft-gap 3-state Free-End PF)
    float w_model1 = 0.28f;
    float w_model2 = 0.27f;
    float w_model3 = 0.25f;
    float w_model4 = 0.20f;
    bool adaptive_local_weight = true;
    double prof_scale_boost = 1.15;

    // Plan-7 Profile-HMM Polish settings
    int l7_min_n = 30;                    // Apply Plan-7 Profile-HMM polish when N >= l7_min_n
    int l7_passes = 3;
    float l7_match_occ = 0.12f;
    double l7_emit_beta = 1.10;
    float l7_mea_gamma = 0.05f;
    double l7_neff_cap = 30.0;
    double l7_tau_pc = 4.0;
};

struct EnsembleModels {
    ScoringModel m1, m2, m3, m4;
    PairHMMParams p1, p2, p3, p4;

    static EnsembleModels make_default() {
        EnsembleModels em;
        // Model 1: Global 5-state double-affine Pair-HMM (BLOSUM50, short + long gap states)
        em.m1 = build_scoring_model(BLOSUM50_RAW, 1.0, 1.35, 0.05);
        em.p1 = PairHMMParams::make_5state_hmm(0.01195, 0.3966, 0.00800, 0.9965, 0.03, 0.0020);
        // Model 2: Semi-global 3-state Free-End Partition Function (BLOSUM62, stiff gaps)
        em.m2 = build_scoring_model(BLOSUM62_RAW, 1.0, 1.40, 0.03);
        em.p2 = PairHMMParams::make_partfunc(-3.5, -0.32, -1e9, 0.0, 1.40);
        // Model 3: Local 5-state Double-Affine Partition Function (remote Markov-extrapolated BLOSUM62^1.20)
        em.m3 = build_scoring_model(BLOSUM62_RAW, 1.20, 1.65, 0.00);
        em.p3 = PairHMMParams::make_local_partfunc(-2.9, -0.28, -7.2, -0.025, 1.65, 1.0);
        // Model 4: Semi-global 3-state Free-End Partition Function (BLOSUM50, soft gaps for loop/indel diversity)
        em.m4 = build_scoring_model(BLOSUM50_RAW, 1.0, 1.40, 0.03);
        em.p4 = PairHMMParams::make_partfunc(-2.7, -0.22, -1e9, 0.0, 1.40);
        return em;
    }
};

// Direct all-pairs 4-model stratified probabilistic consistency MSA for small/medium families (N <= 160)
inline GroupAlignment align_direct_consistency(const std::vector<Sequence>& seqs,
                                               int num_threads,
                                               const AlignConfig& cfg,
                                               const EnsembleModels& tm,
                                               int cons_rounds_override = -1,
                                               int refine_iters_override = -1,
                                               bool allow_l7 = true) {
    const int N = static_cast<int>(seqs.size());
    if (N == 0) return {};
    if (N == 1) {
        GroupAlignment g;
        g.ids = {0};
        int L = static_cast<int>(seqs[0].enc.size());
        g.width = L;
        g.pos_to_col.resize(1);
        g.pos_to_col[0].resize(static_cast<size_t>(L));
        for (int r = 0; r < L; ++r) g.pos_to_col[0][static_cast<size_t>(r)] = r;
        return g;
    }

    std::vector<int> lens(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) lens[static_cast<size_t>(i)] = static_cast<int>(seqs[static_cast<size_t>(i)].enc.size());

    PairwisePosteriors P(N, lens);
    std::vector<float> ea_dist(static_cast<size_t>(N) * static_cast<size_t>(N), 0.0f);
    std::vector<float> sim_mat(static_cast<size_t>(N) * static_cast<size_t>(N), 1.0f);

    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2);
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            pairs.emplace_back(i, j);

    int workers = std::max(1, num_threads);
    std::vector<FBWorkspace> wss(static_cast<size_t>(workers));

    // Stage 1: Tri-model pairwise posteriors + Expected Accuracy distance & similarity matrices
    parallel_for(pairs.size(), workers, [&](size_t pidx, int tid) {
        int i = pairs[pidx].first;
        int j = pairs[pidx].second;
        auto& ws = wss[static_cast<size_t>(tid)];

        SparseMatrix P1 = compute_seq_pair_posteriors(
            seqs[static_cast<size_t>(i)], seqs[static_cast<size_t>(j)],
            tm.m1, tm.p1, ws, cfg.posterior_cutoff, cfg.max_per_row
        );
        SparseMatrix P2 = compute_seq_pair_posteriors(
            seqs[static_cast<size_t>(i)], seqs[static_cast<size_t>(j)],
            tm.m2, tm.p2, ws, cfg.posterior_cutoff, cfg.max_per_row
        );
        SparseMatrix P3 = compute_seq_pair_posteriors_local(
            seqs[static_cast<size_t>(i)], seqs[static_cast<size_t>(j)],
            tm.m3, tm.p3, ws, cfg.posterior_cutoff, cfg.max_per_row
        );
        SparseMatrix P4 = compute_seq_pair_posteriors(
            seqs[static_cast<size_t>(i)], seqs[static_cast<size_t>(j)],
            tm.m4, tm.p4, ws, cfg.posterior_cutoff, cfg.max_per_row
        );

        float w1 = cfg.w_model1, w2 = cfg.w_model2, w3 = cfg.w_model3, w4 = cfg.w_model4;
        if (cfg.adaptive_local_weight) {
            int minL = std::max(1, std::min(lens[static_cast<size_t>(i)], lens[static_cast<size_t>(j)]));
            int maxL = std::max(lens[static_cast<size_t>(i)], lens[static_cast<size_t>(j)]);
            double ratio = static_cast<double>(maxL) / static_cast<double>(minL);
            if (ratio > 1.35) {
                w3 = static_cast<float>(std::min(0.45, static_cast<double>(cfg.w_model3) + 0.16 * (ratio - 1.35)));
                float rem = 1.0f - w3;
                float s124 = cfg.w_model1 + cfg.w_model2 + cfg.w_model4;
                w1 = rem * (cfg.w_model1 / s124);
                w2 = rem * (cfg.w_model2 / s124);
                w4 = rem * (cfg.w_model4 / s124);
            }
        }
        SparseMatrix Pcomb = combine_sparse_rms4(P1, P2, P3, P4, cfg.posterior_cutoff, w1, w2, w3, w4, cfg.max_per_row);

        double mea = compute_sparse_mea_score(Pcomb);
        int min_len = std::min(lens[static_cast<size_t>(i)], lens[static_cast<size_t>(j)]);
        float sim = (min_len > 0) ? static_cast<float>(mea / static_cast<double>(min_len)) : 1.0f;
        if (sim > 1.0f) sim = 1.0f;
        if (sim < 0.0f) sim = 0.0f;
        sim_mat[static_cast<size_t>(i) * N + j] = sim;
        sim_mat[static_cast<size_t>(j) * N + i] = sim;
        ea_dist[static_cast<size_t>(i) * N + j] = 1.0f - sim;
        ea_dist[static_cast<size_t>(j) * N + i] = 1.0f - sim;

        P.at(i, j) = std::move(Pcomb);
    }, 2);

    P.populate_transposes(workers);

    // Stage 2: Build UPGMA guide tree & phylogenetic GSC sequence weights
    GuideTree tree = build_upgma_tree(N, ea_dist);
    std::vector<double> weights = compute_tree_weights(tree);

    // Stage 3: Cache-blocked similarity-modulated probabilistic consistency transformation
    int rounds = (cons_rounds_override >= 0) ? cons_rounds_override : cfg.consistency_rounds;
    int max_bridges = (N > 60) ? 45 : 0; // Top-45 informative bridges per pair for large N (fast & sharp!)
    if (N >= 3) {
        for (int r = 0; r < rounds; ++r) {
            P = consistency_transform(
                P, weights, sim_mat, workers,
                cfg.consistency_cutoff, max_bridges, cfg.max_per_row, cfg.consistency_self_frac
            );
        }
    }

    // Stage 4: Rebuild guide tree from consistency-refined expected accuracy distances
    if (N >= 4 && rounds > 0) {
        parallel_for(pairs.size(), workers, [&](size_t pidx, int) {
            int i = pairs[pidx].first;
            int j = pairs[pidx].second;
            double mea = compute_sparse_mea_score(P.at(i, j));
            int min_len = std::min(lens[static_cast<size_t>(i)], lens[static_cast<size_t>(j)]);
            float sim = (min_len > 0) ? static_cast<float>(mea / static_cast<double>(min_len)) : 1.0f;
            if (sim > 1.0f) sim = 1.0f;
            if (sim < 0.0f) sim = 0.0f;
            ea_dist[static_cast<size_t>(i) * N + j] = 1.0f - sim;
            ea_dist[static_cast<size_t>(j) * N + i] = 1.0f - sim;
        }, 4);
        tree = build_upgma_tree(N, ea_dist);
        weights = compute_tree_weights(tree);
    }

    // Stage 5: Expected-Accuracy Progressive Alignment + Monotonic Iterative Bipartition Refinement
    GroupAlignment aln = progressive_align_mea(tree, P, weights, cfg.mea_gamma);
    int refine_iters = (refine_iters_override >= 0) ? refine_iters_override : cfg.max_random_refinement;
    if (N >= 3 && refine_iters > 0) {
        iterative_refinement_mea(aln, tree, P, weights, refine_iters, cfg.mea_gamma);
    }

    // Stage 6: Plan-7 Profile-HMM Polish for larger medium families (N >= l7_min_n)
    if (allow_l7 && N >= cfg.l7_min_n && cfg.l7_passes > 0) {
        aln = polish_msa_with_profile_hmm(
            seqs, aln, weights, tm.m1, workers,
            cfg.l7_passes, cfg.l7_match_occ, cfg.l7_emit_beta, cfg.l7_mea_gamma,
            cfg.l7_neff_cap, cfg.l7_tau_pc
        );
    }
    return aln;
}

// =========================================================================
// Hierarchical Cluster-Profile Consistency Engine (for large families, e.g. N = 1,000)
// =========================================================================
struct ClusterProfile {
    int width = 0;          // Number of compressed MATCH columns (excludes rare internal inserts!)
    int raw_width = 0;      // Original cluster alignment width
    std::vector<int> global_seq_ids;
    GroupAlignment local_aln;
    std::vector<int> raw_to_match;
    std::vector<int> raw_to_ins_slot;
    double cluster_weight = 1.0;

    std::vector<float> freq;     // [width * 20]
    std::vector<float> occ_int;  // [width] internal occupancy in (0, 1]
    std::vector<float> score_1;  // [width * 20] = tm.m1.score * freq
    std::vector<float> score_2;  // [width * 20] = tm.m2.score * freq
    std::vector<float> score_3;  // [width * 20] = tm.m3.score * freq
};

inline ClusterProfile build_cluster_profile(const std::vector<Sequence>& all_seqs,
                                            const std::vector<double>& global_weights,
                                            const std::vector<int>& member_ids,
                                            const GroupAlignment& local_aln,
                                            const EnsembleModels& tm,
                                            float match_occ_threshold = 0.20f) {
    ClusterProfile cp;
    cp.global_seq_ids = member_ids;
    cp.local_aln = local_aln;
    const int W_raw = local_aln.width;
    const int M = static_cast<int>(member_ids.size());
    cp.raw_width = W_raw;

    double total_cw = 0.0;
    for (int sid : member_ids) total_cw += global_weights[static_cast<size_t>(sid)];
    cp.cluster_weight = total_cw;

    std::vector<float> raw_freq(static_cast<size_t>(W_raw) * NUM_STD_AA, 0.0f);
    std::vector<double> w_res(static_cast<size_t>(W_raw), 0.0);
    std::vector<double> w_res_sq(static_cast<size_t>(W_raw), 0.0);
    std::vector<double> w_span(static_cast<size_t>(W_raw), 0.0);
    std::vector<int> cov_cnt(static_cast<size_t>(W_raw), 0);

    for (int k = 0; k < M; ++k) {
        int sid = member_ids[static_cast<size_t>(k)];
        double w = global_weights[static_cast<size_t>(sid)];
        const auto& enc = all_seqs[static_cast<size_t>(sid)].enc;
        const auto& p2c = local_aln.pos_to_col[static_cast<size_t>(k)];
        if (enc.empty()) continue;

        int first_c = p2c.front();
        int last_c  = p2c.back();
        for (int c = first_c; c <= last_c; ++c) w_span[static_cast<size_t>(c)] += w;
        for (size_t r = 0; r < enc.size(); ++r) {
            int c = p2c[r];
            w_res[static_cast<size_t>(c)] += w;
            w_res_sq[static_cast<size_t>(c)] += w * w;
            cov_cnt[static_cast<size_t>(c)] += 1;
            uint8_t aa = enc[r];
            float* f = raw_freq.data() + static_cast<size_t>(c) * NUM_STD_AA;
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

    cp.raw_to_match.assign(static_cast<size_t>(W_raw), -1);
    cp.raw_to_ins_slot.assign(static_cast<size_t>(W_raw), 0);
    std::vector<int> match_raw_cols;
    match_raw_cols.reserve(static_cast<size_t>(W_raw));

    for (int c = 0; c < W_raw; ++c) {
        double wr = w_res[static_cast<size_t>(c)];
        double ws = w_span[static_cast<size_t>(c)];
        float occ = (ws > 1e-12) ? static_cast<float>(wr / ws) : 1.0f;
        bool is_m = (M < 4) || (occ >= match_occ_threshold);
        if (is_m) {
            int t = static_cast<int>(match_raw_cols.size());
            cp.raw_to_match[static_cast<size_t>(c)] = t;
            match_raw_cols.push_back(c);
        } else {
            cp.raw_to_ins_slot[static_cast<size_t>(c)] = static_cast<int>(match_raw_cols.size());
        }
    }
    if (match_raw_cols.empty() && W_raw > 0) {
        for (int c = 0; c < W_raw; ++c) {
            cp.raw_to_match[static_cast<size_t>(c)] = c;
            match_raw_cols.push_back(c);
        }
    }

    const int W = static_cast<int>(match_raw_cols.size());
    cp.width = W;
    cp.freq.assign(static_cast<size_t>(W) * NUM_STD_AA, 0.0f);
    cp.occ_int.assign(static_cast<size_t>(W), 1.0f);
    cp.score_1.assign(static_cast<size_t>(W) * NUM_STD_AA, 0.0f);
    cp.score_2.assign(static_cast<size_t>(W) * NUM_STD_AA, 0.0f);
    cp.score_3.assign(static_cast<size_t>(W) * NUM_STD_AA, 0.0f);

    for (int t = 0; t < W; ++t) {
        int c = match_raw_cols[static_cast<size_t>(t)];
        double wr = w_res[static_cast<size_t>(c)];
        double ws = w_span[static_cast<size_t>(c)];
        const float* rf = raw_freq.data() + static_cast<size_t>(c) * NUM_STD_AA;
        float* f = cp.freq.data() + static_cast<size_t>(t) * NUM_STD_AA;
        if (wr > 1e-12) {
            float inv = static_cast<float>(1.0 / wr);
            for (int a = 0; a < NUM_STD_AA; ++a) f[a] = rf[a] * inv;
        } else {
            for (int a = 0; a < NUM_STD_AA; ++a) f[a] = static_cast<float>(AA_BG[a]);
        }

        if (cov_cnt[static_cast<size_t>(c)] >= 2 && w_res_sq[static_cast<size_t>(c)] > 1e-18) {
            double neff = (wr * wr) / w_res_sq[static_cast<size_t>(c)];
            double tau_pc = 0.8;
            double alpha_obs = neff / (neff + tau_pc);
            double alpha_pc  = tau_pc / (neff + tau_pc);
            float smoothed[NUM_STD_AA] = {};
            for (int b = 0; b < NUM_STD_AA; ++b) {
                double pc = 0.0;
                for (int a = 0; a < NUM_STD_AA; ++a) {
                    pc += static_cast<double>(f[a]) * tm.m1.cond_prob[a][b];
                }
                smoothed[b] = static_cast<float>(alpha_obs * f[b] + alpha_pc * pc);
            }
            for (int b = 0; b < NUM_STD_AA; ++b) f[b] = smoothed[b];
        }

        cp.occ_int[static_cast<size_t>(t)] = (ws > 1e-12) ? static_cast<float>(wr / ws) : 1.0f;

        float* q1 = cp.score_1.data() + static_cast<size_t>(t) * NUM_STD_AA;
        float* q2 = cp.score_2.data() + static_cast<size_t>(t) * NUM_STD_AA;
        float* q3 = cp.score_3.data() + static_cast<size_t>(t) * NUM_STD_AA;
        for (int a = 0; a < NUM_STD_AA; ++a) {
            float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int b = 0; b < NUM_STD_AA; ++b) {
                s1 += static_cast<float>(tm.m1.score[a][b]) * f[b];
                s2 += static_cast<float>(tm.m2.score[a][b]) * f[b];
                s3 += static_cast<float>(tm.m3.score[a][b]) * f[b];
            }
            q1[a] = s1;
            q2[a] = s2;
            q3[a] = s3;
        }
    }

    return cp;
}

// Compute Profile-Profile Forward-Backward posteriors using 8-wide AVX2 fast_exp_float
inline SparseMatrix compute_profile_pair_posteriors(const ClusterProfile& A,
                                                    const ClusterProfile& B,
                                                    const std::vector<float>& B_score_mat,
                                                    double scale_mult,
                                                    const PairHMMParams& params,
                                                    bool is_local,
                                                    FBWorkspace& ws,
                                                    std::vector<float>& emit_buf,
                                                    float cutoff = 0.01f,
                                                    int max_per_row = 10) {
    const int W1 = A.width;
    const int W2 = B.width;
    if (W1 == 0 || W2 == 0) return SparseMatrix(W1, W2);

    size_t esz = static_cast<size_t>(W1) * static_cast<size_t>(W2);
    if (emit_buf.size() < esz) emit_buf.resize(esz);
    float* E = emit_buf.data();
    const float sm = static_cast<float>(scale_mult);

    for (int i = 0; i < W1; ++i) {
        const float* fa = A.freq.data() + static_cast<size_t>(i) * NUM_STD_AA;
        const float oa = A.occ_int[static_cast<size_t>(i)];
        float* erow = E + static_cast<size_t>(i) * static_cast<size_t>(W2);
        for (int j = 0; j < W2; ++j) {
            const float* qb = B_score_mat.data() + static_cast<size_t>(j) * NUM_STD_AA;
            float dot = 0.0f;
            for (int a = 0; a < NUM_STD_AA; ++a) dot += fa[a] * qb[a];
            float ob = B.occ_int[static_cast<size_t>(j)];
            float occ = std::sqrt(oa * ob);
            float sc = (dot >= 0.0f) ? (dot * occ) : dot;
            erow[j] = fast_exp_float(sm * sc);
        }
    }

    auto emit_fn = [&](int i1, float* out) {
        const float* erow = E + static_cast<size_t>(i1 - 1) * static_cast<size_t>(W2);
        std::copy(erow, erow + W2, out + 1);
    };
    if (is_local) {
        return forward_backward_local_5state(W1, W2, params, emit_fn, ws, cutoff, max_per_row);
    } else {
        return forward_backward_5state(W1, W2, params, emit_fn, ws, cutoff, max_per_row);
    }
}

// Hierarchical Cluster-Profile Consistency + Plan-7 Profile-HMM Polish for large families (N > 160)
inline GroupAlignment align_hierarchical_cluster_consistency(const std::vector<Sequence>& seqs,
                                                             int num_threads,
                                                             const AlignConfig& cfg,
                                                             const EnsembleModels& tm) {
    const int N = static_cast<int>(seqs.size());
    int workers = std::max(1, num_threads);

    // Stage L1: Exact bit-parallel LCS distance matrix + exact O(N^2) UPGMA guide tree
    std::vector<float> lcs_dist = compute_lcs_distance_matrix(seqs, workers);
    GuideTree global_tree = build_upgma_tree(N, lcs_dist);
    std::vector<double> global_weights = compute_tree_weights(global_tree);

    double avg_len = 0.0;
    for (const auto& s : seqs) avg_len += static_cast<double>(s.enc.size());
    avg_len /= std::max(1, N);

    int target_k = cfg.max_clusters;
    if (avg_len > 600.0) target_k = std::min(target_k, 48);
    if (avg_len > 1000.0) target_k = std::min(target_k, 32);
    target_k = std::min(target_k, N);

    // Stage L2: Top-down splitting of UPGMA tree by merge height into K coherent clusters
    struct PQItem {
        double height;
        int node_id;
        bool operator<(const PQItem& o) const { return height < o.height; }
    };
    std::priority_queue<PQItem> pq;
    pq.push({global_tree.nodes[static_cast<size_t>(global_tree.root)].height, global_tree.root});

    std::vector<int> cluster_roots;
    while (!pq.empty() && static_cast<int>(pq.size() + cluster_roots.size()) < target_k) {
        PQItem top = pq.top();
        pq.pop();
        const auto& nd = global_tree.nodes[static_cast<size_t>(top.node_id)];
        if (nd.left == -1) {
            cluster_roots.push_back(top.node_id);
        } else {
            pq.push({global_tree.nodes[static_cast<size_t>(nd.left)].height, nd.left});
            pq.push({global_tree.nodes[static_cast<size_t>(nd.right)].height, nd.right});
        }
    }
    while (!pq.empty()) {
        cluster_roots.push_back(pq.top().node_id);
        pq.pop();
    }
    const int K = static_cast<int>(cluster_roots.size());

    auto collect_leaves = [&](int root_nid) {
        std::vector<int> leaves;
        std::vector<int> stack = {root_nid};
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            const auto& nd = global_tree.nodes[static_cast<size_t>(u)];
            if (nd.left == -1) leaves.push_back(u);
            else {
                stack.push_back(nd.right);
                stack.push_back(nd.left);
            }
        }
        return leaves;
    };

    std::vector<std::vector<int>> cluster_members(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        cluster_members[static_cast<size_t>(k)] = collect_leaves(cluster_roots[static_cast<size_t>(k)]);
    }

    // Stage L3: Align each cluster internally in parallel & build Match-Column Compressed ClusterProfiles
    std::vector<ClusterProfile> profiles(static_cast<size_t>(K));
    parallel_for(static_cast<size_t>(K), workers, [&](size_t kk, int) {
        int k = static_cast<int>(kk);
        const auto& members = cluster_members[static_cast<size_t>(k)];
        const int M = static_cast<int>(members.size());

        std::vector<Sequence> sub_seqs;
        sub_seqs.reserve(static_cast<size_t>(M));
        for (int sid : members) sub_seqs.push_back(seqs[static_cast<size_t>(sid)]);

        GroupAlignment local_aln;
        if (M == 1) {
            int L = static_cast<int>(sub_seqs[0].enc.size());
            local_aln.ids = {0};
            local_aln.width = L;
            local_aln.pos_to_col.resize(1);
            local_aln.pos_to_col[0].resize(static_cast<size_t>(L));
            for (int r = 0; r < L; ++r) local_aln.pos_to_col[0][static_cast<size_t>(r)] = r;
        } else if (M <= cfg.intra_cluster_cons_max_n) {
            local_aln = align_direct_consistency(
                sub_seqs, 1, cfg, tm,
                /*cons_rounds=*/1, /*refine_iters=*/20, /*allow_l7=*/false
            );
        } else {
            std::vector<float> sub_dist(static_cast<size_t>(M) * static_cast<size_t>(M), 0.0f);
            for (int a = 0; a < M; ++a) {
                for (int b = a + 1; b < M; ++b) {
                    float d = lcs_dist[static_cast<size_t>(members[a]) * static_cast<size_t>(N) + static_cast<size_t>(members[b])];
                    sub_dist[static_cast<size_t>(a) * static_cast<size_t>(M) + static_cast<size_t>(b)] = d;
                    sub_dist[static_cast<size_t>(b) * static_cast<size_t>(M) + static_cast<size_t>(a)] = d;
                }
            }
            GuideTree sub_tree = build_upgma_tree(M, sub_dist);
            std::vector<double> sub_w = compute_tree_weights(sub_tree);
            local_aln = align_subset_profile_progressive(sub_seqs, sub_tree, sub_w, tm.m1);
        }

        profiles[static_cast<size_t>(k)] = build_cluster_profile(
            seqs, global_weights, members, local_aln, tm, 0.20f
        );
    }, 1);

    // Stage L4: All-pairs Tri-Model Profile-Profile Forward-Backward
    // (Global 5-state HMM BLOSUM50 + Semi-Global 3-state Free-End PF BLOSUM62 + Local 5-state Remote PF)
    std::vector<int> clens(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) clens[static_cast<size_t>(k)] = profiles[static_cast<size_t>(k)].width;

    PairwisePosteriors P_prof(K, clens);
    std::vector<float> prof_dist(static_cast<size_t>(K) * static_cast<size_t>(K), 0.0f);
    std::vector<float> prof_sim(static_cast<size_t>(K) * static_cast<size_t>(K), 1.0f);

    std::vector<std::pair<int, int>> cpairs;
    cpairs.reserve(static_cast<size_t>(K) * static_cast<size_t>(K - 1) / 2);
    for (int i = 0; i < K; ++i)
        for (int j = i + 1; j < K; ++j)
            cpairs.emplace_back(i, j);

    std::vector<FBWorkspace> wss(static_cast<size_t>(workers));
    std::vector<std::vector<float>> emit_bufs(static_cast<size_t>(workers));

    parallel_for(cpairs.size(), workers, [&](size_t pidx, int tid) {
        int i = cpairs[pidx].first;
        int j = cpairs[pidx].second;
        auto& ws = wss[static_cast<size_t>(tid)];
        auto& ebuf = emit_bufs[static_cast<size_t>(tid)];

        double boost = (profiles[static_cast<size_t>(i)].global_seq_ids.size() > 1 &&
                        profiles[static_cast<size_t>(j)].global_seq_ids.size() > 1)
                       ? cfg.prof_scale_boost : 1.0;

        SparseMatrix P1 = compute_profile_pair_posteriors(
            profiles[static_cast<size_t>(i)], profiles[static_cast<size_t>(j)],
            profiles[static_cast<size_t>(j)].score_1, tm.m1.lambda * boost,
            tm.p1, false, ws, ebuf, cfg.posterior_cutoff, cfg.max_per_row
        );
        SparseMatrix P2 = compute_profile_pair_posteriors(
            profiles[static_cast<size_t>(i)], profiles[static_cast<size_t>(j)],
            profiles[static_cast<size_t>(j)].score_2, tm.m2.lambda * boost,
            tm.p2, false, ws, ebuf, cfg.posterior_cutoff, cfg.max_per_row
        );
        SparseMatrix P3 = compute_profile_pair_posteriors(
            profiles[static_cast<size_t>(i)], profiles[static_cast<size_t>(j)],
            profiles[static_cast<size_t>(j)].score_3, tm.m3.lambda * boost,
            tm.p3, true, ws, ebuf, cfg.posterior_cutoff, cfg.max_per_row
        );
        SparseMatrix Pcomb = combine_sparse_rms3(P1, P2, P3, cfg.posterior_cutoff, 0.35f, 0.35f, 0.30f, cfg.max_per_row);

        double mea = compute_sparse_mea_score(Pcomb);
        int min_len = std::min(clens[static_cast<size_t>(i)], clens[static_cast<size_t>(j)]);
        float sim = (min_len > 0) ? static_cast<float>(mea / static_cast<double>(min_len)) : 1.0f;
        if (sim > 1.0f) sim = 1.0f;
        if (sim < 0.0f) sim = 0.0f;
        prof_sim[static_cast<size_t>(i) * K + j] = sim;
        prof_sim[static_cast<size_t>(j) * K + i] = sim;
        prof_dist[static_cast<size_t>(i) * K + j] = 1.0f - sim;
        prof_dist[static_cast<size_t>(j) * K + i] = 1.0f - sim;

        P_prof.at(i, j) = std::move(Pcomb);
    }, 2);

    P_prof.populate_transposes(workers);

    // Stage L5: Cluster-level UPGMA, similarity-modulated consistency, MEA progressive + refinement
    GuideTree ctree = build_upgma_tree(K, prof_dist);
    std::vector<double> cweights = compute_tree_weights(ctree);
    double cw_sum = 0.0;
    for (int k = 0; k < K; ++k) {
        cweights[static_cast<size_t>(k)] *= std::sqrt(std::max(0.25, profiles[static_cast<size_t>(k)].cluster_weight));
        cw_sum += cweights[static_cast<size_t>(k)];
    }
    if (cw_sum > 0.0) {
        double norm = static_cast<double>(K) / cw_sum;
        for (double& w : cweights) w *= norm;
    }

    for (int r = 0; r < cfg.consistency_rounds; ++r) {
        P_prof = consistency_transform(
            P_prof, cweights, prof_sim, workers,
            cfg.consistency_cutoff, 0, cfg.max_per_row, cfg.consistency_self_frac
        );
    }

    if (K >= 4) {
        parallel_for(cpairs.size(), workers, [&](size_t pidx, int) {
            int i = cpairs[pidx].first;
            int j = cpairs[pidx].second;
            double mea = compute_sparse_mea_score(P_prof.at(i, j));
            int min_len = std::min(clens[static_cast<size_t>(i)], clens[static_cast<size_t>(j)]);
            float sim = (min_len > 0) ? static_cast<float>(mea / static_cast<double>(min_len)) : 1.0f;
            if (sim > 1.0f) sim = 1.0f;
            if (sim < 0.0f) sim = 0.0f;
            prof_dist[static_cast<size_t>(i) * K + j] = 1.0f - sim;
            prof_dist[static_cast<size_t>(j) * K + i] = 1.0f - sim;
        }, 4);
        ctree = build_upgma_tree(K, prof_dist);
        cweights = compute_tree_weights(ctree);
    }

    GroupAlignment meta_aln = progressive_align_mea(ctree, P_prof, cweights, cfg.mea_gamma);
    if (K >= 3) {
        iterative_refinement_mea(meta_aln, ctree, P_prof, cweights, cfg.max_random_refinement, cfg.mea_gamma);
    }

    // Stage L6: Expand Match-column meta_aln + rare internal inserts back to all N unique sequences
    const int W_meta = meta_aln.width;
    std::vector<int> slot_max_len(static_cast<size_t>(W_meta + 1), 0);

    for (int k = 0; k < K; ++k) {
        const auto& prof = profiles[static_cast<size_t>(k)];
        const auto& c_to_global = meta_aln.pos_to_col[static_cast<size_t>(k)];
        for (size_t m = 0; m < prof.global_seq_ids.size(); ++m) {
            const auto& loc = prof.local_aln.pos_to_col[m];
            int cur_slot = -1;
            int cur_run = 0;
            for (size_t r = 0; r < loc.size(); ++r) {
                int rc = loc[r];
                int mt = prof.raw_to_match[static_cast<size_t>(rc)];
                if (mt >= 0) {
                    if (cur_slot >= 0 && cur_run > slot_max_len[static_cast<size_t>(cur_slot)])
                        slot_max_len[static_cast<size_t>(cur_slot)] = cur_run;
                    cur_slot = -1; cur_run = 0;
                } else {
                    int lslot = prof.raw_to_ins_slot[static_cast<size_t>(rc)];
                    int gslot = (lslot == 0) ? (prof.width > 0 ? c_to_global[0] : 0)
                                             : (c_to_global[static_cast<size_t>(lslot - 1)] + 1);
                    if (gslot == cur_slot) ++cur_run;
                    else {
                        if (cur_slot >= 0 && cur_run > slot_max_len[static_cast<size_t>(cur_slot)])
                            slot_max_len[static_cast<size_t>(cur_slot)] = cur_run;
                        cur_slot = gslot; cur_run = 1;
                    }
                }
            }
            if (cur_slot >= 0 && cur_run > slot_max_len[static_cast<size_t>(cur_slot)])
                slot_max_len[static_cast<size_t>(cur_slot)] = cur_run;
        }
    }

    std::vector<int> slot_start(static_cast<size_t>(W_meta + 1), 0);
    std::vector<int> match_col_out(static_cast<size_t>(W_meta), 0);
    int total_width = 0;
    for (int g = 0; g < W_meta; ++g) {
        slot_start[static_cast<size_t>(g)] = total_width;
        total_width += slot_max_len[static_cast<size_t>(g)];
        match_col_out[static_cast<size_t>(g)] = total_width++;
    }
    slot_start[static_cast<size_t>(W_meta)] = total_width;
    total_width += slot_max_len[static_cast<size_t>(W_meta)];

    GroupAlignment full_aln;
    full_aln.width = total_width;
    full_aln.ids.resize(static_cast<size_t>(N));
    full_aln.pos_to_col.resize(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) full_aln.ids[static_cast<size_t>(i)] = i;

    for (int k = 0; k < K; ++k) {
        const auto& prof = profiles[static_cast<size_t>(k)];
        const auto& c_to_global = meta_aln.pos_to_col[static_cast<size_t>(k)];
        for (size_t m = 0; m < prof.global_seq_ids.size(); ++m) {
            int sid = prof.global_seq_ids[m];
            const auto& loc = prof.local_aln.pos_to_col[m];
            std::vector<int> g_p2c(loc.size());
            int cur_slot = -1;
            int cur_offset = 0;
            for (size_t r = 0; r < loc.size(); ++r) {
                int rc = loc[r];
                int mt = prof.raw_to_match[static_cast<size_t>(rc)];
                if (mt >= 0) {
                    int g = c_to_global[static_cast<size_t>(mt)];
                    g_p2c[r] = match_col_out[static_cast<size_t>(g)];
                    cur_slot = -1; cur_offset = 0;
                } else {
                    int lslot = prof.raw_to_ins_slot[static_cast<size_t>(rc)];
                    int gslot = (lslot == 0) ? (prof.width > 0 ? c_to_global[0] : 0)
                                             : (c_to_global[static_cast<size_t>(lslot - 1)] + 1);
                    if (gslot != cur_slot) { cur_slot = gslot; cur_offset = 0; }
                    g_p2c[r] = slot_start[static_cast<size_t>(gslot)] + cur_offset++;
                }
            }
            full_aln.pos_to_col[static_cast<size_t>(sid)] = std::move(g_p2c);
        }
    }

    // Stage L7: 3-pass Plan-7 Profile-HMM MEA Sequence Polish across all N sequences (BLOSUM50 pseudocounts)
    if (cfg.l7_passes > 0) {
        full_aln = polish_msa_with_profile_hmm(
            seqs, full_aln, global_weights, tm.m1, workers,
            cfg.l7_passes, cfg.l7_match_occ, cfg.l7_emit_beta, cfg.l7_mea_gamma,
            cfg.l7_neff_cap, cfg.l7_tau_pc
        );
    }

    return full_aln;
}

// Top-level StrataMSA entry point
inline std::vector<std::string> run_stratamsa(const std::vector<Sequence>& unique_seqs,
                                              int num_threads,
                                              const AlignConfig& cfg = AlignConfig{}) {
    const int N = static_cast<int>(unique_seqs.size());
    if (N == 0) return {};
    if (N == 1) return {unique_seqs[0].raw};

    EnsembleModels tm = EnsembleModels::make_default();

    double avg_len = 0.0;
    for (const auto& s : unique_seqs) avg_len += static_cast<double>(s.enc.size());
    avg_len /= static_cast<double>(N);

    // Guard against extreme (N, L) quadratic blow-up on giant multi-domain proteins
    bool huge_direct_work = (N > 60) && (static_cast<double>(N) * static_cast<double>(N) * avg_len * avg_len > 3.0e10);

    GroupAlignment aln;
    if (N <= cfg.direct_consistency_max_n && !huge_direct_work) {
        aln = align_direct_consistency(unique_seqs, num_threads, cfg, tm);
    } else {
        aln = align_hierarchical_cluster_consistency(unique_seqs, num_threads, cfg, tm);
    }

    return materialize_alignment(unique_seqs, aln);
}

} // namespace stratamsa
