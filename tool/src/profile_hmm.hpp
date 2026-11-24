#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "fasta.hpp"
#include "matrices.hpp"
#include "progressive.hpp"
#include "thread_pool.hpp"

namespace stratamsa {

// Position-specific Plan-7-like Profile-HMM built from an existing MSA (for fast parallel
// sequence polishing on medium/large families, e.g. RV20/RV30/RV40/RV50/QuanTest2).
struct FamilyProfileHMM {
    int M = 0; // Number of Match columns
    double total_weight = 0.0;
    std::vector<float> emit_odds; // [M * NUM_ALPHA] float32 for 8-wide AVX2
    std::vector<float> t_MM, t_MD, t_MI;
    std::vector<float> t_DM, t_DD;
    std::vector<float> t_IM, t_II;
    std::vector<int> raw_to_match;
};

inline FamilyProfileHMM build_family_profile_hmm(const std::vector<Sequence>& seqs,
                                                 const GroupAlignment& aln,
                                                 const std::vector<double>& weights,
                                                 const ScoringModel& base_model,
                                                 float match_occ_threshold = 0.12f,
                                                 double emit_beta = 1.10,
                                                 double neff_cap = 30.0,
                                                 double tau_pc = 4.0) {
    FamilyProfileHMM hmm;
    const int N = static_cast<int>(seqs.size());
    const int W_raw = aln.width;
    if (N == 0 || W_raw == 0) return hmm;

    std::vector<double> raw_w_res(static_cast<size_t>(W_raw), 0.0);
    std::vector<double> raw_w_span(static_cast<size_t>(W_raw), 0.0);
    std::vector<int> raw_cov(static_cast<size_t>(W_raw), 0);
    double tot_w = 0.0;

    for (int s = 0; s < N; ++s) {
        double w = weights[static_cast<size_t>(s)];
        tot_w += w;
        const auto& p2c = aln.pos_to_col[static_cast<size_t>(s)];
        if (p2c.empty()) continue;
        int first_c = p2c.front(), last_c = p2c.back();
        for (int c = first_c; c <= last_c; ++c) raw_w_span[static_cast<size_t>(c)] += w;
        for (int c : p2c) {
            raw_w_res[static_cast<size_t>(c)] += w;
            raw_cov[static_cast<size_t>(c)] += 1;
        }
    }
    hmm.total_weight = tot_w;

    // Select Match columns: internal occupancy >= threshold AND covered by >= 2 sequences (>= 3% total weight)
    // Protects conserved domains in fragmented families while excluding 1-seq unique terminal extensions!
    hmm.raw_to_match.assign(static_cast<size_t>(W_raw), -1);
    std::vector<int> match_cols;
    match_cols.reserve(static_cast<size_t>(W_raw));
    const int min_cov = (N >= 15) ? 2 : 1;
    const double min_w = (N >= 15) ? (0.03 * tot_w) : 0.0;

    for (int c = 0; c < W_raw; ++c) {
        double ws = raw_w_span[static_cast<size_t>(c)];
        double wr = raw_w_res[static_cast<size_t>(c)];
        float occ = (ws > 1e-12) ? static_cast<float>(wr / ws) : 0.0f;
        if (occ >= match_occ_threshold && raw_cov[static_cast<size_t>(c)] >= min_cov && wr >= min_w && wr > 1e-12) {
            hmm.raw_to_match[static_cast<size_t>(c)] = static_cast<int>(match_cols.size());
            match_cols.push_back(c);
        }
    }
    if (match_cols.empty()) {
        for (int c = 0; c < W_raw; ++c) {
            if (raw_w_res[static_cast<size_t>(c)] > 1e-12) {
                hmm.raw_to_match[static_cast<size_t>(c)] = static_cast<int>(match_cols.size());
                match_cols.push_back(c);
            }
        }
    }

    const int M = static_cast<int>(match_cols.size());
    hmm.M = M;
    std::vector<double> aa_counts(static_cast<size_t>(M) * NUM_STD_AA, 0.0);
    std::vector<double> w_res(static_cast<size_t>(M), 0.0);
    std::vector<double> w_res_sq(static_cast<size_t>(M), 0.0);

    std::vector<double> c_MM(M, 0.0), c_MD(M, 0.0), c_MI(M, 0.0);
    std::vector<double> c_DM(M, 0.0), c_DD(M, 0.0);
    std::vector<double> c_IM(M, 0.0), c_II(M, 0.0);

    for (int s = 0; s < N; ++s) {
        double w = weights[static_cast<size_t>(s)];
        const auto& enc = seqs[static_cast<size_t>(s)].enc;
        const auto& p2c = aln.pos_to_col[static_cast<size_t>(s)];
        if (enc.empty()) continue;

        int prev_mt = -1;
        int ins_len = 0;
        for (size_t r = 0; r < enc.size(); ++r) {
            int c = p2c[r];
            int mt = hmm.raw_to_match[static_cast<size_t>(c)];
            if (mt >= 0) {
                w_res[static_cast<size_t>(mt)] += w;
                w_res_sq[static_cast<size_t>(mt)] += w * w;
                double* cnt = aa_counts.data() + static_cast<size_t>(mt) * NUM_STD_AA;
                uint8_t aa = enc[r];
                if (aa < NUM_STD_AA) {
                    cnt[aa] += w;
                } else if (aa == 20) {
                    cnt[2] += 0.5 * w; cnt[3] += 0.5 * w;
                } else if (aa == 21) {
                    cnt[5] += 0.5 * w; cnt[6] += 0.5 * w;
                } else if (aa == 22) {
                    cnt[9] += 0.5 * w; cnt[10] += 0.5 * w;
                } else {
                    for (int a = 0; a < NUM_STD_AA; ++a) cnt[a] += w * base_model.bg[a];
                }

                if (prev_mt >= 0) {
                    if (ins_len > 0) {
                        c_MI[static_cast<size_t>(prev_mt)] += w;
                        if (ins_len > 1) c_II[static_cast<size_t>(prev_mt)] += w * static_cast<double>(ins_len - 1);
                        c_IM[static_cast<size_t>(prev_mt)] += w;
                        for (int d = prev_mt + 1; d < mt; ++d) {
                            if (d == prev_mt + 1) c_MD[static_cast<size_t>(prev_mt)] += w;
                            else c_DD[static_cast<size_t>(d - 1)] += w;
                        }
                        if (mt > prev_mt + 1) c_DM[static_cast<size_t>(mt - 1)] += w;
                    } else if (mt == prev_mt + 1) {
                        c_MM[static_cast<size_t>(prev_mt)] += w;
                    } else {
                        c_MD[static_cast<size_t>(prev_mt)] += w;
                        for (int d = prev_mt + 1; d < mt - 1; ++d) c_DD[static_cast<size_t>(d)] += w;
                        c_DM[static_cast<size_t>(mt - 1)] += w;
                    }
                }
                prev_mt = mt;
                ins_len = 0;
            } else if (prev_mt >= 0) {
                ++ins_len;
            }
        }
    }

    hmm.t_MM.resize(M); hmm.t_MD.resize(M); hmm.t_MI.resize(M);
    hmm.t_DM.resize(M); hmm.t_DD.resize(M);
    hmm.t_IM.resize(M); hmm.t_II.resize(M);

    const double prior = std::max(1.0, 0.05 * tot_w);
    for (int t = 0; t < M; ++t) {
        double m_mm = c_MM[t] + prior * 0.965;
        double m_md = c_MD[t] + prior * 0.0175;
        double m_mi = c_MI[t] + prior * 0.0175;
        double m_sum = m_mm + m_md + m_mi;
        hmm.t_MM[t] = static_cast<float>(std::clamp(m_mm / m_sum, 0.05, 0.995));
        hmm.t_MD[t] = static_cast<float>(std::clamp(m_md / m_sum, 0.002, 0.92));
        hmm.t_MI[t] = static_cast<float>(std::clamp(m_mi / m_sum, 0.002, 0.92));

        double d_dm = c_DM[t] + prior * 0.45;
        double d_dd = c_DD[t] + prior * 0.55;
        hmm.t_DM[t] = static_cast<float>(std::clamp(d_dm / (d_dm + d_dd), 0.03, 0.97));
        hmm.t_DD[t] = 1.0f - hmm.t_DM[t];

        double i_im = c_IM[t] + prior * 0.42;
        double i_ii = c_II[t] + prior * 0.58;
        hmm.t_IM[t] = static_cast<float>(std::clamp(i_im / (i_im + i_ii), 0.03, 0.97));
        hmm.t_II[t] = 1.0f - hmm.t_IM[t];
    }

    hmm.emit_odds.assign(static_cast<size_t>(M) * NUM_ALPHA, 1.0f);
    for (int t = 0; t < M; ++t) {
        double wr = w_res[static_cast<size_t>(t)];
        double wr2 = w_res_sq[static_cast<size_t>(t)];
        const double* cnt = aa_counts.data() + static_cast<size_t>(t) * NUM_STD_AA;
        double p_obs[NUM_STD_AA];
        if (wr > 1e-12) {
            for (int a = 0; a < NUM_STD_AA; ++a) p_obs[a] = cnt[a] / wr;
        } else {
            for (int a = 0; a < NUM_STD_AA; ++a) p_obs[a] = base_model.bg[a];
        }
        double neff = (wr2 > 1e-18) ? ((wr * wr) / wr2) : 1.0;
        if (neff_cap > 0.0) {
            neff = (neff * neff_cap) / (neff + neff_cap);
        }
        double q[NUM_STD_AA];
        double qsum = 0.0;
        for (int b = 0; b < NUM_STD_AA; ++b) {
            double pc = 0.0;
            for (int a = 0; a < NUM_STD_AA; ++a) pc += p_obs[a] * base_model.cond_prob[a][b];
            q[b] = (neff * p_obs[b] + tau_pc * pc + 0.05 * base_model.bg[b]) / (neff + tau_pc + 0.05);
            qsum += q[b];
        }
        float* eout = hmm.emit_odds.data() + static_cast<size_t>(t) * NUM_ALPHA;
        double log_e[NUM_STD_AA];
        for (int a = 0; a < NUM_STD_AA; ++a) {
            log_e[a] = std::log(std::max(1e-9, (q[a] / qsum) / base_model.bg[a]));
            eout[a] = static_cast<float>(std::exp(emit_beta * log_e[a]));
        }
        eout[20] = static_cast<float>(std::exp(emit_beta * 0.5 * (log_e[2] + log_e[3])));
        eout[21] = static_cast<float>(std::exp(emit_beta * 0.5 * (log_e[5] + log_e[6])));
        eout[22] = static_cast<float>(std::exp(emit_beta * 0.5 * (log_e[9] + log_e[10])));
        eout[23] = 1.0f;
    }

    return hmm;
}

struct ProfHMMWorkspace {
    std::vector<float> F_M;
    std::vector<double> logC;
    std::vector<double> row_lz;
    std::vector<float> fM0, fI0, fD0, fM1, fI1, fD1;
    std::vector<float> bM0, bI0, bD0, bM1, bI1, bD1;
    std::vector<float> uM, uI, uD;
    std::vector<float> post;
    std::vector<float> dp0, dp1;
    std::vector<uint8_t> trace;

    void ensure(int L, int M) {
        size_t cols = static_cast<size_t>(M) + 1;
        size_t fm_sz = static_cast<size_t>(L + 1) * cols;
        if (F_M.size() < fm_sz) F_M.resize(fm_sz);
        if (logC.size() < static_cast<size_t>(L + 1)) logC.resize(static_cast<size_t>(L + 1));
        if (row_lz.size() < static_cast<size_t>(L + 1)) row_lz.resize(static_cast<size_t>(L + 1));
        auto er = [cols](std::vector<float>& v) { if (v.size() < cols) v.resize(cols); };
        er(fM0); er(fI0); er(fD0); er(fM1); er(fI1); er(fD1);
        er(bM0); er(bI0); er(bD0); er(bM1); er(bI1); er(bD1);
        er(uM);  er(uI);  er(uD);
        size_t psz = static_cast<size_t>(L) * static_cast<size_t>(M);
        if (post.size() < psz) post.resize(psz);
        if (dp0.size() < cols) dp0.resize(cols);
        if (dp1.size() < cols) dp1.resize(cols);
        size_t tsz = static_cast<size_t>(L + 1) * cols;
        if (trace.size() < tsz) trace.resize(tsz);
    }
};

// Fast float32 AVX2 Plan-7 Profile-HMM Forward-Backward + MEA sequence alignment
inline void align_seq_to_profile_hmm_mea(const Sequence& seq,
                                         const FamilyProfileHMM& hmm,
                                         ProfHMMWorkspace& ws,
                                         std::vector<int>& res_to_match,
                                         std::vector<int>& res_ins_slot,
                                         float mea_gamma = 0.05f) {
    const int L = static_cast<int>(seq.enc.size());
    const int M = hmm.M;
    res_to_match.assign(static_cast<size_t>(L), -1);
    res_ins_slot.assign(static_cast<size_t>(L), 0);
    if (L == 0 || M == 0) return;

    ws.ensure(L, M);
    const int stride = M + 1;
    const uint8_t* x = seq.enc.data();

    float* pM = ws.fM0.data();
    float* pI = ws.fI0.data();
    float* pD = ws.fD0.data();
    float* cM = ws.fM1.data();
    float* cI = ws.fI1.data();
    float* cD = ws.fD1.data();
    float* F_M = ws.F_M.data();
    double* logC = ws.logC.data();
    double* row_lz = ws.row_lz.data();

    const float* t_MM = hmm.t_MM.data();
    const float* t_MD = hmm.t_MD.data();
    const float* t_MI = hmm.t_MI.data();
    const float* t_DM = hmm.t_DM.data();
    const float* t_DD = hmm.t_DD.data();
    const float* t_IM = hmm.t_IM.data();
    const float* t_II = hmm.t_II.data();
    const float* emit_all = hmm.emit_odds.data();

    constexpr float SCALE_T = 1e15f;
    const float eta_loc = 0.02f;

    std::fill(pM, pM + stride, 0.0f);
    std::fill(pI, pI + stride, 0.0f);
    std::fill(pD, pD + stride, 0.0f);
    float entry_scale = SCALE_T;
    logC[0] = std::log(static_cast<double>(SCALE_T));
    double max_lz = -std::numeric_limits<double>::infinity();

    for (int i = 1; i <= L; ++i) {
        const uint8_t aa = x[i - 1];
        cM[0] = 0.0f; cD[0] = 0.0f; cI[0] = 0.0f;
        const float init_int = (i == 1) ? entry_scale : (eta_loc * entry_scale);

        // t == 1
        cM[1] = emit_all[aa] * entry_scale;
        cI[1] = (1 < M) ? (t_MI[0] * pM[1] + t_II[0] * pI[1]) : 0.0f;
        for (int t = 2; t <= M; ++t) {
            int tm = t - 2;
            float from_prev = init_int + t_MM[tm] * pM[t - 1] + t_DM[tm] * pD[t - 1] + t_IM[tm] * pI[t - 1];
            cM[t] = emit_all[static_cast<size_t>(t - 1) * NUM_ALPHA + aa] * from_prev;
            cI[t] = (t < M) ? (t_MI[t - 1] * pM[t] + t_II[t - 1] * pI[t]) : 0.0f;
        }

        cD[1] = 0.0f;
        float rmax = std::max({entry_scale, cM[1], cI[1]});
        for (int t = 2; t <= M; ++t) {
            int tm = t - 2;
            float d = t_MD[tm] * cM[t - 1] + t_DD[tm] * cD[t - 1];
            cD[t] = d;
            float v1 = cM[t] > cI[t] ? cM[t] : cI[t];
            float v  = v1 > d ? v1 : d;
            if (v > rmax) rmax = v;
        }

        float ci = (rmax > 0.0f) ? (SCALE_T / rmax) : 1.0f;
        entry_scale *= ci;
        float* fm_row = F_M + static_cast<size_t>(i) * stride;
        fm_row[0] = 0.0f;
        double exit_sum = 0.0;
        const double ew_int = (i == L) ? 1.0 : static_cast<double>(eta_loc);
        for (int t = 1; t < M; ++t) {
            cM[t] *= ci; cI[t] *= ci; cD[t] *= ci;
            fm_row[t] = cM[t];
            exit_sum += ew_int * static_cast<double>(cM[t]);
        }
        cM[M] *= ci; cI[M] *= ci; cD[M] *= ci;
        fm_row[M] = cM[M];
        exit_sum += static_cast<double>(cM[M]);

        logC[i] = logC[i - 1] + std::log(static_cast<double>(ci));
        if (exit_sum > 0.0) {
            double lz = std::log(exit_sum) - logC[i];
            row_lz[i] = lz;
            if (lz > max_lz) max_lz = lz;
        } else {
            row_lz[i] = -std::numeric_limits<double>::infinity();
        }
        std::swap(pM, cM); std::swap(pI, cI); std::swap(pD, cD);
    }

    if (!std::isfinite(max_lz)) return;
    double z_sum = 0.0;
    for (int i = 1; i <= L; ++i) {
        double d = row_lz[i] - max_lz;
        if (d > -700.0) z_sum += std::exp(d);
    }
    const double logZ = max_lz + std::log(z_sum);

    // --- Backward ---
    float* nBM = ws.bM0.data();
    float* nBI = ws.bI0.data();
    float* nBD = ws.bD0.data();
    float* cBM = ws.bM1.data();
    float* cBI = ws.bI1.data();
    float* cBD = ws.bD1.data();
    float* uM  = ws.uM.data();
    float* uI  = ws.uI.data();
    float* uD  = ws.uD.data();

    float exit_scale = SCALE_T;
    double logD = std::log(static_cast<double>(SCALE_T));

    std::fill(nBM, nBM + stride, 0.0f);
    std::fill(nBI, nBI + stride, 0.0f);
    std::fill(nBD, nBD + stride, 0.0f);
    for (int t = 1; t <= M; ++t) nBM[t] = exit_scale;

    auto extract_post = [&](int i1, const float* bm, double cur_logD) {
        double la = -logC[i1] - cur_logD - logZ;
        double alpha = (la > -700.0 && la < 700.0) ? std::exp(la) : 0.0;
        const float* fm = F_M + static_cast<size_t>(i1) * stride;
        float* prow = ws.post.data() + static_cast<size_t>(i1 - 1) * static_cast<size_t>(M);
        for (int t = 1; t <= M; ++t) {
            double p = static_cast<double>(fm[t]) * static_cast<double>(bm[t]) * alpha;
            if (p > 1.0) p = 1.0;
            prow[t - 1] = (p >= 1e-4) ? static_cast<float>(p) : 0.0f;
        }
    };

    extract_post(L, nBM, logD);

    for (int i = L - 1; i >= 1; --i) {
        const uint8_t aa_next = x[i];
        const float ew_int = eta_loc * exit_scale;
        for (int t = 1; t < M; ++t) {
            float m_diag = emit_all[static_cast<size_t>(t) * NUM_ALPHA + aa_next] * nBM[t + 1];
            uM[t] = ew_int + t_MM[t - 1] * m_diag + t_MI[t - 1] * nBI[t];
            uD[t] = t_DM[t - 1] * m_diag;
            uI[t] = t_IM[t - 1] * m_diag + t_II[t - 1] * nBI[t];
        }
        cBM[M] = exit_scale;
        cBD[M] = 0.0f;
        cBI[M] = 0.0f;

        float bmax = exit_scale;
        for (int t = M - 1; t >= 1; --t) {
            float bd = uD[t] + t_DD[t - 1] * cBD[t + 1];
            float bm = uM[t] + t_MD[t - 1] * cBD[t + 1];
            cBD[t] = bd;
            cBM[t] = bm;
            cBI[t] = uI[t];
            float v1 = bm > uI[t] ? bm : uI[t];
            float v  = v1 > bd ? v1 : bd;
            if (v > bmax) bmax = v;
        }
        cBM[0] = cBD[0] = cBI[0] = 0.0f;

        extract_post(i, cBM, logD);

        float ds = (bmax > 0.0f) ? (SCALE_T / bmax) : 1.0f;
        exit_scale *= ds;
        for (int t = 1; t <= M; ++t) {
            cBM[t] *= ds; cBI[t] *= ds; cBD[t] *= ds;
        }
        logD += std::log(static_cast<double>(ds));
        std::swap(nBM, cBM); std::swap(nBI, cBI); std::swap(nBD, cBD);
    }

    // --- MEA DP over posterior matrix post[L x M] ---
    float* dp_prev = ws.dp0.data();
    float* dp_cur  = ws.dp1.data();
    uint8_t* tr    = ws.trace.data();

    dp_prev[0] = 0.0f;
    tr[0] = 0;
    for (int t = 1; t <= M; ++t) {
        dp_prev[t] = 0.0f;
        tr[t] = 2;
    }

    const float gamma = mea_gamma;
    for (int i = 1; i <= L; ++i) {
        const float* prow = ws.post.data() + static_cast<size_t>(i - 1) * static_cast<size_t>(M);
        uint8_t* trow = tr + static_cast<size_t>(i) * static_cast<size_t>(stride);
        dp_cur[0] = 0.0f;
        trow[0] = 1;
        float left_v = 0.0f;
        for (int t = 1; t <= M; ++t) {
            float sc = prow[t - 1] - gamma;
            float up_v = dp_prev[t];
            float diag_v = dp_prev[t - 1] + sc;
            float best;
            uint8_t dir;
            if (sc > 0.0f && diag_v >= up_v && diag_v >= left_v) {
                best = diag_v; dir = 0;
            } else if (up_v >= left_v) {
                best = up_v; dir = 1;
            } else {
                best = left_v; dir = 2;
            }
            dp_cur[t] = best;
            trow[t] = dir;
            left_v = best;
        }
        std::swap(dp_prev, dp_cur);
    }

    int ci = L, ct = M;
    while (ci > 0 || ct > 0) {
        uint8_t dir = tr[static_cast<size_t>(ci) * static_cast<size_t>(stride) + static_cast<size_t>(ct)];
        if (dir == 0) {
            res_to_match[static_cast<size_t>(ci - 1)] = ct - 1;
            --ci; --ct;
        } else if (dir == 1) {
            res_to_match[static_cast<size_t>(ci - 1)] = -1;
            res_ins_slot[static_cast<size_t>(ci - 1)] = ct;
            --ci;
        } else {
            --ct;
        }
    }
}

inline GroupAlignment polish_msa_with_profile_hmm(const std::vector<Sequence>& seqs,
                                                  const GroupAlignment& cur_aln,
                                                  const std::vector<double>& weights,
                                                  const ScoringModel& base_model,
                                                  int num_threads,
                                                  int num_passes = 3,
                                                  float match_occ_threshold = 0.12f,
                                                  double emit_beta = 1.10,
                                                  float mea_gamma = 0.05f,
                                                  double neff_cap = 30.0,
                                                  double tau_pc = 4.0) {
    const int N = static_cast<int>(seqs.size());
    if (N <= 2) return cur_aln;

    GroupAlignment aln = cur_aln;
    int workers = std::max(1, num_threads);
    std::vector<ProfHMMWorkspace> wss(static_cast<size_t>(workers));

    for (int pass = 0; pass < num_passes; ++pass) {
        FamilyProfileHMM hmm = build_family_profile_hmm(
            seqs, aln, weights, base_model, match_occ_threshold, emit_beta, neff_cap, tau_pc
        );
        const int M = hmm.M;
        if (M == 0) break;

        std::vector<std::vector<int>> all_r2m(static_cast<size_t>(N));
        std::vector<std::vector<int>> all_slot(static_cast<size_t>(N));

        parallel_for(static_cast<size_t>(N), workers, [&](size_t s, int tid) {
            align_seq_to_profile_hmm_mea(
                seqs[s], hmm, wss[static_cast<size_t>(tid)], all_r2m[s], all_slot[s], mea_gamma
            );
        }, 4);

        std::vector<int> slot_max(static_cast<size_t>(M + 1), 0);
        for (int s = 0; s < N; ++s) {
            const auto& r2m = all_r2m[static_cast<size_t>(s)];
            const auto& rsl = all_slot[static_cast<size_t>(s)];
            int cur_sl = -1, cur_run = 0;
            for (size_t r = 0; r < r2m.size(); ++r) {
                if (r2m[r] >= 0) {
                    if (cur_sl >= 0 && cur_run > slot_max[static_cast<size_t>(cur_sl)])
                        slot_max[static_cast<size_t>(cur_sl)] = cur_run;
                    cur_sl = -1; cur_run = 0;
                } else {
                    int sl = rsl[r];
                    if (sl == cur_sl) ++cur_run;
                    else {
                        if (cur_sl >= 0 && cur_run > slot_max[static_cast<size_t>(cur_sl)])
                            slot_max[static_cast<size_t>(cur_sl)] = cur_run;
                        cur_sl = sl; cur_run = 1;
                    }
                }
            }
            if (cur_sl >= 0 && cur_run > slot_max[static_cast<size_t>(cur_sl)])
                slot_max[static_cast<size_t>(cur_sl)] = cur_run;
        }

        std::vector<int> slot_start(static_cast<size_t>(M + 1), 0);
        std::vector<int> match_col(static_cast<size_t>(M), 0);
        int tot_w = 0;
        for (int t = 0; t < M; ++t) {
            slot_start[static_cast<size_t>(t)] = tot_w;
            tot_w += slot_max[static_cast<size_t>(t)];
            match_col[static_cast<size_t>(t)] = tot_w++;
        }
        slot_start[static_cast<size_t>(M)] = tot_w;
        tot_w += slot_max[static_cast<size_t>(M)];

        GroupAlignment next_aln;
        next_aln.width = tot_w;
        next_aln.ids.resize(static_cast<size_t>(N));
        next_aln.pos_to_col.resize(static_cast<size_t>(N));
        for (int s = 0; s < N; ++s) {
            next_aln.ids[static_cast<size_t>(s)] = s;
            const auto& r2m = all_r2m[static_cast<size_t>(s)];
            const auto& rsl = all_slot[static_cast<size_t>(s)];
            auto& p2c = next_aln.pos_to_col[static_cast<size_t>(s)];
            p2c.resize(r2m.size());
            int cur_sl = -1, cur_off = 0;
            for (size_t r = 0; r < r2m.size(); ++r) {
                if (r2m[r] >= 0) {
                    p2c[r] = match_col[static_cast<size_t>(r2m[r])];
                    cur_sl = -1; cur_off = 0;
                } else {
                    int sl = rsl[r];
                    if (sl != cur_sl) { cur_sl = sl; cur_off = 0; }
                    p2c[r] = slot_start[static_cast<size_t>(sl)] + cur_off++;
                }
            }
        }
        aln = std::move(next_aln);
    }

    return aln;
}

} // namespace stratamsa
