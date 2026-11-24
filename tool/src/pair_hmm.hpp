#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "fasta.hpp"
#include "matrices.hpp"

namespace stratamsa {

struct SparseMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col;
    std::vector<float> val;

    SparseMatrix() = default;
    SparseMatrix(int r, int c) : rows(r), cols(c), row_ptr(static_cast<size_t>(r) + 1, 0) {}

    size_t nnz() const { return val.size(); }

    SparseMatrix transpose() const {
        SparseMatrix t(cols, rows);
        for (uint32_t c : col) t.row_ptr[c + 1]++;
        for (int i = 0; i < cols; ++i) t.row_ptr[i + 1] += t.row_ptr[i];
        t.col.resize(val.size());
        t.val.resize(val.size());
        std::vector<uint32_t> cur(t.row_ptr.begin(), t.row_ptr.end());
        for (int r = 0; r < rows; ++r) {
            for (uint32_t k = row_ptr[r]; k < row_ptr[r + 1]; ++k) {
                uint32_t c = col[k];
                uint32_t dst = cur[c]++;
                t.col[dst] = static_cast<uint32_t>(r);
                t.val[dst] = val[k];
            }
        }
        return t;
    }
};

inline void prune_row_topk(std::vector<std::pair<uint32_t, float>>& row, int max_per_row) {
    if (max_per_row <= 0 || static_cast<int>(row.size()) <= max_per_row) return;
    std::nth_element(row.begin(), row.begin() + max_per_row, row.end(),
                     [](const auto& a, const auto& b) {
                         return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                     });
    row.resize(static_cast<size_t>(max_per_row));
    std::sort(row.begin(), row.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
}

inline SparseMatrix combine_sparse_rms(const SparseMatrix& A, const SparseMatrix& B,
                                       float cutoff = 0.01f, float wA = 0.5f, float wB = 0.5f,
                                       int max_per_row = 10) {
    SparseMatrix C(A.rows, A.cols);
    C.col.reserve(std::max(A.nnz(), B.nnz()) + 64);
    C.val.reserve(std::max(A.nnz(), B.nnz()) + 64);
    std::vector<std::pair<uint32_t, float>> rbuf;
    rbuf.reserve(32);

    const float swA = std::sqrt(wA);
    const float swB = std::sqrt(wB);
    for (int r = 0; r < A.rows; ++r) {
        rbuf.clear();
        uint32_t ia = A.row_ptr[r], ea = A.row_ptr[r + 1];
        uint32_t ib = B.row_ptr[r], eb = B.row_ptr[r + 1];
        while (ia < ea && ib < eb) {
            uint32_t ca = A.col[ia], cb = B.col[ib];
            float va = 0.0f, vb = 0.0f;
            uint32_t c;
            if (ca < cb) {
                c = ca; va = A.val[ia++];
            } else if (cb < ca) {
                c = cb; vb = B.val[ib++];
            } else {
                c = ca; va = A.val[ia++]; vb = B.val[ib++];
            }
            float v = std::sqrt(wA * va * va + wB * vb * vb);
            if (v >= cutoff) rbuf.emplace_back(c, v);
        }
        while (ia < ea) {
            float v = swA * A.val[ia];
            if (v >= cutoff) rbuf.emplace_back(A.col[ia], v);
            ++ia;
        }
        while (ib < eb) {
            float v = swB * B.val[ib];
            if (v >= cutoff) rbuf.emplace_back(B.col[ib], v);
            ++ib;
        }
        prune_row_topk(rbuf, max_per_row);
        for (const auto& kv : rbuf) {
            C.col.push_back(kv.first);
            C.val.push_back(kv.second);
        }
        C.row_ptr[r + 1] = static_cast<uint32_t>(C.col.size());
    }
    return C;
}

inline SparseMatrix combine_sparse_rms3(const SparseMatrix& A,
                                        const SparseMatrix& B,
                                        const SparseMatrix& Cmat,
                                        float cutoff = 0.01f,
                                        float wA = 0.35f, float wB = 0.35f, float wC = 0.30f,
                                        int max_per_row = 10) {
    SparseMatrix out(A.rows, A.cols);
    out.col.reserve(std::max({A.nnz(), B.nnz(), Cmat.nnz()}) + 64);
    out.val.reserve(std::max({A.nnz(), B.nnz(), Cmat.nnz()}) + 64);
    std::vector<std::pair<uint32_t, float>> rbuf;
    rbuf.reserve(48);

    for (int r = 0; r < A.rows; ++r) {
        rbuf.clear();
        uint32_t ia = A.row_ptr[r], ea = A.row_ptr[r + 1];
        uint32_t ib = B.row_ptr[r], eb = B.row_ptr[r + 1];
        uint32_t ic = Cmat.row_ptr[r], ec = Cmat.row_ptr[r + 1];
        while (ia < ea || ib < eb || ic < ec) {
            uint32_t ca = (ia < ea) ? A.col[ia] : UINT32_MAX;
            uint32_t cb = (ib < eb) ? B.col[ib] : UINT32_MAX;
            uint32_t cc = (ic < ec) ? Cmat.col[ic] : UINT32_MAX;
            uint32_t c = std::min({ca, cb, cc});
            float va = (ca == c) ? A.val[ia++] : 0.0f;
            float vb = (cb == c) ? B.val[ib++] : 0.0f;
            float vc = (cc == c) ? Cmat.val[ic++] : 0.0f;
            float v = std::sqrt(wA * va * va + wB * vb * vb + wC * vc * vc);
            if (v >= cutoff) rbuf.emplace_back(c, v);
        }
        prune_row_topk(rbuf, max_per_row);
        for (const auto& kv : rbuf) {
            out.col.push_back(kv.first);
            out.val.push_back(kv.second);
        }
        out.row_ptr[r + 1] = static_cast<uint32_t>(out.col.size());
    }
    return out;
}

inline SparseMatrix combine_sparse_rms4(const SparseMatrix& A,
                                        const SparseMatrix& B,
                                        const SparseMatrix& Cmat,
                                        const SparseMatrix& Dmat,
                                        float cutoff = 0.01f,
                                        float wA = 0.28f, float wB = 0.27f,
                                        float wC = 0.25f, float wD = 0.20f,
                                        int max_per_row = 10) {
    SparseMatrix out(A.rows, A.cols);
    out.col.reserve(std::max({A.nnz(), B.nnz(), Cmat.nnz(), Dmat.nnz()}) + 64);
    out.val.reserve(std::max({A.nnz(), B.nnz(), Cmat.nnz(), Dmat.nnz()}) + 64);
    std::vector<std::pair<uint32_t, float>> rbuf;
    rbuf.reserve(48);

    for (int r = 0; r < A.rows; ++r) {
        rbuf.clear();
        uint32_t ia = A.row_ptr[r], ea = A.row_ptr[r + 1];
        uint32_t ib = B.row_ptr[r], eb = B.row_ptr[r + 1];
        uint32_t ic = Cmat.row_ptr[r], ec = Cmat.row_ptr[r + 1];
        uint32_t id = Dmat.row_ptr[r], ed = Dmat.row_ptr[r + 1];
        while (ia < ea || ib < eb || ic < ec || id < ed) {
            uint32_t ca = (ia < ea) ? A.col[ia] : UINT32_MAX;
            uint32_t cb = (ib < eb) ? B.col[ib] : UINT32_MAX;
            uint32_t cc = (ic < ec) ? Cmat.col[ic] : UINT32_MAX;
            uint32_t cd = (id < ed) ? Dmat.col[id] : UINT32_MAX;
            uint32_t c = std::min({ca, cb, cc, cd});
            float va = (ca == c) ? A.val[ia++] : 0.0f;
            float vb = (cb == c) ? B.val[ib++] : 0.0f;
            float vc = (cc == c) ? Cmat.val[ic++] : 0.0f;
            float vd = (cd == c) ? Dmat.val[id++] : 0.0f;
            float v = std::sqrt(wA * va * va + wB * vb * vb + wC * vc * vc + wD * vd * vd);
            if (v >= cutoff) rbuf.emplace_back(c, v);
        }
        prune_row_topk(rbuf, max_per_row);
        for (const auto& kv : rbuf) {
            out.col.push_back(kv.first);
            out.val.push_back(kv.second);
        }
        out.row_ptr[r + 1] = static_cast<uint32_t>(out.col.size());
    }
    return out;
}

struct PairHMMParams {
    double t_MM;
    double t_MI;
    double t_IM;
    double t_II;
    double t_II_term;
    double t_ML;
    double t_LM;
    double t_LL;
    double t_LL_term;
    double t_IxIy;
    double t_LxLy;
    double pi_M;
    double pi_I;
    double pi_L;
    double end_M;
    double end_I;
    double end_L;
    double local_eta = 1.0;

    static PairHMMParams make_5state_hmm(double d1 = 0.01195, double e1 = 0.3966,
                                         double d2 = 0.00800, double e2 = 0.9965,
                                         double omega_I_term = 0.03,
                                         double omega_L_term = 0.0020) {
        PairHMMParams p{};
        p.t_MM = 1.0 - 2.0 * d1 - 2.0 * d2;
        p.t_MI = d1;
        p.t_II = e1;
        p.t_II_term = e1;
        p.t_IM = 1.0 - e1;
        p.t_ML = d2;
        p.t_LL = e2;
        p.t_LL_term = e2;
        p.t_LM = 1.0 - e2;
        p.t_IxIy = 0.0;
        p.t_LxLy = 0.0;
        p.pi_M = 1.0;
        p.end_M = 1.0;
        p.pi_I = omega_I_term / p.t_IM;
        p.end_I = omega_I_term / p.t_MI;
        p.pi_L = omega_L_term / p.t_LM;
        p.end_L = omega_L_term / p.t_ML;
        p.local_eta = 1.0;
        return p;
    }

    static PairHMMParams make_partfunc(double go_short_nats = -3.4, double ge_short_nats = -0.32,
                                       double go_long_nats = -9.0, double ge_long_nats = -0.04,
                                       double beta = 1.35) {
        PairHMMParams p{};
        p.t_MM = 1.0;
        p.t_MI = std::exp(beta * go_short_nats);
        p.t_II = std::exp(beta * ge_short_nats);
        p.t_II_term = 0.0;
        p.t_IM = 1.0;
        if (go_long_nats < -1e5) {
            p.t_MI = 0.0;
            p.t_II = 0.0;
            p.t_II_term = 0.0;
            p.t_IM = 0.0;
            p.t_ML = std::exp(beta * go_short_nats);
            p.t_LL = std::exp(beta * ge_short_nats);
            p.t_LL_term = 1.0;
            p.t_LM = 1.0;
        } else {
            p.t_ML = std::exp(beta * go_long_nats);
            p.t_LL = std::exp(beta * ge_long_nats);
            p.t_LL_term = 1.0;
            p.t_LM = 1.0;
        }
        p.t_IxIy = 0.0;
        p.t_LxLy = 0.0;
        p.pi_M = 1.0;
        p.end_M = 1.0;
        p.pi_I = 0.0;
        p.end_I = 0.0;
        p.pi_L = 1.0;
        p.end_L = (p.t_ML > 0.0) ? (1.0 / p.t_ML) : 0.0;
        p.local_eta = 1.0;
        return p;
    }

    static PairHMMParams make_local_partfunc(double go_short_nats = -3.4, double ge_short_nats = -0.35,
                                             double go_long_nats = -8.5, double ge_long_nats = -0.025,
                                             double beta = 1.35, double eta = 1.0) {
        PairHMMParams p{};
        p.t_MM = 1.0;
        p.t_MI = std::exp(beta * go_short_nats);
        p.t_II = std::exp(beta * ge_short_nats);
        p.t_II_term = p.t_II;
        p.t_IM = 1.0;
        if (go_long_nats < -1e5) {
            p.t_ML = 0.0;
            p.t_LL = 0.0;
            p.t_LL_term = 0.0;
            p.t_LM = 0.0;
        } else {
            p.t_ML = std::exp(beta * go_long_nats);
            p.t_LL = std::exp(beta * ge_long_nats);
            p.t_LL_term = p.t_LL;
            p.t_LM = 1.0;
        }
        p.t_IxIy = 0.0;
        p.t_LxLy = 0.0;
        p.pi_M = p.end_M = 1.0;
        p.pi_I = p.end_I = 0.0;
        p.pi_L = p.end_L = 0.0;
        p.local_eta = eta;
        return p;
    }
};

// Reusable per-thread float32 workspace (8-wide AVX2 FMA + 2x smaller L2 footprint!)
struct FBWorkspace {
    std::vector<float> F_M;
    std::vector<double> logC;
    std::vector<double> row_log_z;
    std::vector<float> fM0, fIx0, fIy0, fLx0, fLy0;
    std::vector<float> fM1, fIx1, fIy1, fLx1, fLy1;
    std::vector<float> bM0, bIx0, bIy0, bLx0, bLy0;
    std::vector<float> bM1, bIx1, bIy1, bLx1, bLy1;
    std::vector<float> uM, uIx, uIy, uLx, uLy;
    std::vector<float> emit_row;
    std::vector<std::vector<std::pair<uint32_t, float>>> tmp_rows;

    void ensure(int L1, int L2) {
        size_t cols = static_cast<size_t>(L2) + 1;
        size_t fm_size = static_cast<size_t>(L1 + 1) * cols;
        if (F_M.size() < fm_size) F_M.resize(fm_size);
        if (logC.size() < static_cast<size_t>(L1 + 1)) logC.resize(static_cast<size_t>(L1 + 1));
        if (row_log_z.size() < static_cast<size_t>(L1 + 1)) row_log_z.resize(static_cast<size_t>(L1 + 1));
        auto ensure_row = [cols](std::vector<float>& v) {
            if (v.size() < cols) v.resize(cols);
        };
        ensure_row(fM0); ensure_row(fIx0); ensure_row(fIy0); ensure_row(fLx0); ensure_row(fLy0);
        ensure_row(fM1); ensure_row(fIx1); ensure_row(fIy1); ensure_row(fLx1); ensure_row(fLy1);
        ensure_row(bM0); ensure_row(bIx0); ensure_row(bIy0); ensure_row(bLx0); ensure_row(bLy0);
        ensure_row(bM1); ensure_row(bIx1); ensure_row(bIy1); ensure_row(bLx1); ensure_row(bLy1);
        ensure_row(uM);  ensure_row(uIx);  ensure_row(uIy);  ensure_row(uLx);  ensure_row(uLy);
        ensure_row(emit_row);
        if (tmp_rows.size() < static_cast<size_t>(L1)) tmp_rows.resize(static_cast<size_t>(L1));
    }
};

// Target row maximum for float32 per-row scaling:
// Provides e^54 (~3.4e23) overflow headroom AND e^-122 (~1e-53) underflow range below row max!
static constexpr float FB_SCALE_TARGET = 1e15f;

// Global / Semi-Global 5-state (or fast 3-state) float32 AVX2 Forward-Backward
template <typename EmitRowFn>
inline SparseMatrix forward_backward_5state(int L1, int L2,
                                            const PairHMMParams& p,
                                            EmitRowFn&& fill_emit_row,
                                            FBWorkspace& ws,
                                            float cutoff = 0.01f,
                                            int max_per_row = 10,
                                            double* out_logZ_fwd = nullptr,
                                            double* out_logZ_bwd = nullptr) {
    SparseMatrix sp(L1, L2);
    if (L1 == 0 || L2 == 0) return sp;

    ws.ensure(L1, L2);
    const int stride = L2 + 1;

    float* prev_M  = ws.fM0.data();
    float* prev_Ix = ws.fIx0.data();
    float* prev_Iy = ws.fIy0.data();
    float* prev_Lx = ws.fLx0.data();
    float* prev_Ly = ws.fLy0.data();

    float* cur_M   = ws.fM1.data();
    float* cur_Ix  = ws.fIx1.data();
    float* cur_Iy  = ws.fIy1.data();
    float* cur_Lx  = ws.fLx1.data();
    float* cur_Ly  = ws.fLy1.data();

    float* emit    = ws.emit_row.data();
    float* F_M     = ws.F_M.data();
    double* logC   = ws.logC.data();

    const float t_MM = static_cast<float>(p.t_MM);
    const float t_MI = static_cast<float>(p.t_MI), t_IM = static_cast<float>(p.t_IM);
    const float t_II = static_cast<float>(p.t_II), t_II_term = static_cast<float>(p.t_II_term);
    const float t_ML = static_cast<float>(p.t_ML), t_LM = static_cast<float>(p.t_LM);
    const float t_LL = static_cast<float>(p.t_LL), t_LL_term = static_cast<float>(p.t_LL_term);
    const float pi_M = static_cast<float>(p.pi_M), pi_I = static_cast<float>(p.pi_I), pi_L = static_cast<float>(p.pi_L);
    const float end_M = static_cast<float>(p.end_M), end_I = static_cast<float>(p.end_I), end_L = static_cast<float>(p.end_L);
    const bool has_short = (p.t_MI > 0.0 || p.pi_I > 0.0);

    // --- Row 0 (Forward) ---
    std::fill(prev_M,  prev_M  + stride, 0.0f);
    std::fill(prev_Ix, prev_Ix + stride, 0.0f);
    std::fill(prev_Lx, prev_Lx + stride, 0.0f);
    prev_Iy[0] = 0.0f;
    prev_Ly[0] = 0.0f;
    float max0 = 1.0f;
    if (L2 >= 1) {
        prev_Iy[1] = pi_I;
        prev_Ly[1] = pi_L;
        if (prev_Iy[1] > max0) max0 = prev_Iy[1];
        if (prev_Ly[1] > max0) max0 = prev_Ly[1];
        for (int j = 2; j <= L2; ++j) {
            prev_Iy[j] = t_II_term * prev_Iy[j - 1];
            prev_Ly[j] = t_LL_term * prev_Ly[j - 1];
            if (prev_Iy[j] > max0) max0 = prev_Iy[j];
            if (prev_Ly[j] > max0) max0 = prev_Ly[j];
        }
    }
    const float c0 = FB_SCALE_TARGET / max0;
    for (int j = 1; j <= L2; ++j) {
        prev_Iy[j] *= c0;
        prev_Ly[j] *= c0;
    }
    logC[0] = std::log(static_cast<double>(c0));

    // --- Rows 1..L1 (Forward) ---
    for (int i = 1; i <= L1; ++i) {
        fill_emit_row(i, emit);

        cur_M[0]  = 0.0f;
        cur_Iy[0] = 0.0f;
        cur_Ly[0] = 0.0f;
        if (i == 1) {
            cur_Ix[0] = c0 * pi_I;
            cur_Lx[0] = c0 * pi_L;
        } else {
            cur_Ix[0] = t_II_term * prev_Ix[0];
            cur_Lx[0] = t_LL_term * prev_Lx[0];
        }

        if (has_short) {
            for (int j = 1; j <= L2; ++j) {
                float from_prev = t_MM * prev_M[j - 1]
                                + t_IM * (prev_Ix[j - 1] + prev_Iy[j - 1])
                                + t_LM * (prev_Lx[j - 1] + prev_Ly[j - 1]);
                cur_M[j]  = emit[j] * from_prev;
                cur_Ix[j] = t_MI * prev_M[j] + t_II * prev_Ix[j];
                cur_Lx[j] = t_ML * prev_M[j] + t_LL * prev_Lx[j];
            }
            if (i == 1) cur_M[1] += emit[1] * (c0 * pi_M);
            cur_Ix[L2] = t_MI * prev_M[L2] + t_II_term * prev_Ix[L2];
            cur_Lx[L2] = t_ML * prev_M[L2] + t_LL_term * prev_Lx[L2];

            const float t_ii_h = (i == L1) ? t_II_term : t_II;
            const float t_ll_h = (i == L1) ? t_LL_term : t_LL;
            float iy_prev = 0.0f, ly_prev = 0.0f;
            float rmax = cur_Ix[0] > cur_Lx[0] ? cur_Ix[0] : cur_Lx[0];
            for (int j = 1; j <= L2; ++j) {
                iy_prev = t_MI * cur_M[j - 1] + t_ii_h * iy_prev;
                ly_prev = t_ML * cur_M[j - 1] + t_ll_h * ly_prev;
                cur_Iy[j] = iy_prev;
                cur_Ly[j] = ly_prev;
                float v1 = cur_M[j]  > cur_Ix[j] ? cur_M[j]  : cur_Ix[j];
                float v2 = iy_prev   > cur_Lx[j] ? iy_prev   : cur_Lx[j];
                float v3 = v1 > v2 ? v1 : v2;
                float v  = v3 > ly_prev ? v3 : ly_prev;
                if (v > rmax) rmax = v;
            }
            float ci = (rmax > 0.0f) ? (FB_SCALE_TARGET / rmax) : 1.0f;
            float* fm_row = F_M + static_cast<size_t>(i) * stride;
            fm_row[0] = 0.0f;
            cur_Ix[0] *= ci;
            cur_Lx[0] *= ci;
            for (int j = 1; j <= L2; ++j) {
                cur_M[j]  *= ci;
                cur_Ix[j] *= ci;
                cur_Iy[j] *= ci;
                cur_Lx[j] *= ci;
                cur_Ly[j] *= ci;
                fm_row[j] = cur_M[j];
            }
            logC[i] = logC[i - 1] + std::log(static_cast<double>(ci));
        } else {
            for (int j = 1; j <= L2; ++j) {
                float from_prev = t_MM * prev_M[j - 1] + t_LM * (prev_Lx[j - 1] + prev_Ly[j - 1]);
                cur_M[j]  = emit[j] * from_prev;
                cur_Lx[j] = t_ML * prev_M[j] + t_LL * prev_Lx[j];
            }
            if (i == 1) cur_M[1] += emit[1] * (c0 * pi_M);
            cur_Lx[L2] = t_ML * prev_M[L2] + t_LL_term * prev_Lx[L2];

            const float t_ll_h = (i == L1) ? t_LL_term : t_LL;
            float ly_prev = 0.0f;
            float rmax = cur_Lx[0];
            for (int j = 1; j <= L2; ++j) {
                ly_prev = t_ML * cur_M[j - 1] + t_ll_h * ly_prev;
                cur_Ly[j] = ly_prev;
                float v1 = cur_M[j] > cur_Lx[j] ? cur_M[j] : cur_Lx[j];
                float v  = v1 > ly_prev ? v1 : ly_prev;
                if (v > rmax) rmax = v;
            }
            float ci = (rmax > 0.0f) ? (FB_SCALE_TARGET / rmax) : 1.0f;
            float* fm_row = F_M + static_cast<size_t>(i) * stride;
            fm_row[0] = 0.0f;
            cur_Lx[0] *= ci;
            for (int j = 1; j <= L2; ++j) {
                cur_M[j]  *= ci;
                cur_Lx[j] *= ci;
                cur_Ly[j] *= ci;
                fm_row[j] = cur_M[j];
            }
            logC[i] = logC[i - 1] + std::log(static_cast<double>(ci));
        }

        std::swap(prev_M, cur_M);
        std::swap(prev_Ix, cur_Ix);
        std::swap(prev_Iy, cur_Iy);
        std::swap(prev_Lx, cur_Lx);
        std::swap(prev_Ly, cur_Ly);
    }

    double Z_tilde = p.end_M * static_cast<double>(prev_M[L2])
                   + p.end_L * (static_cast<double>(prev_Lx[L2]) + static_cast<double>(prev_Ly[L2]));
    if (has_short) Z_tilde += p.end_I * (static_cast<double>(prev_Ix[L2]) + static_cast<double>(prev_Iy[L2]));
    if (Z_tilde <= 0.0 || !std::isfinite(Z_tilde)) return sp;
    const double logZ = std::log(Z_tilde) - logC[L1];
    if (out_logZ_fwd) *out_logZ_fwd = logZ;

    // --- Backward pass ---
    float* next_BM  = ws.bM0.data();
    float* next_BIx = ws.bIx0.data();
    float* next_BIy = ws.bIy0.data();
    float* next_BLx = ws.bLx0.data();
    float* next_BLy = ws.bLy0.data();

    float* cur_BM   = ws.bM1.data();
    float* cur_BIx  = ws.bIx1.data();
    float* cur_BIy  = ws.bIy1.data();
    float* cur_BLx  = ws.bLx1.data();
    float* cur_BLy  = ws.bLy1.data();

    float* uM  = ws.uM.data();
    float* uIx = ws.uIx.data();
    float* uIy = ws.uIy.data();
    float* uLx = ws.uLx.data();
    float* uLy = ws.uLy.data();

    // Row L1 (Backward)
    next_BM[L2]  = end_M;
    next_BIx[L2] = end_I;
    next_BIy[L2] = end_I;
    next_BLx[L2] = end_L;
    next_BLy[L2] = end_L;
    for (int j = L2 - 1; j >= 0; --j) {
        float iy_r = next_BIy[j + 1];
        float ly_r = next_BLy[j + 1];
        next_BIy[j] = t_II_term * iy_r;
        next_BLy[j] = t_LL_term * ly_r;
        next_BM[j]  = t_MI * iy_r + t_ML * ly_r;
        next_BIx[j] = 0.0f;
        next_BLx[j] = 0.0f;
    }

    auto extract_row = [&](int i1, const float* bm_row, double logD_cur) {
        auto& row_vec = ws.tmp_rows[static_cast<size_t>(i1 - 1)];
        row_vec.clear();
        double log_alpha = -logC[i1] - logD_cur - logZ;
        double alpha = (log_alpha > -700.0 && log_alpha < 700.0) ? std::exp(log_alpha) : 0.0;
        const float* fm_row = F_M + static_cast<size_t>(i1) * stride;
        for (int j = 1; j <= L2; ++j) {
            double prob = static_cast<double>(fm_row[j]) * static_cast<double>(bm_row[j]) * alpha;
            if (prob >= static_cast<double>(cutoff)) {
                if (prob > 1.0) prob = 1.0;
                row_vec.emplace_back(static_cast<uint32_t>(j - 1), static_cast<float>(prob));
            }
        }
        prune_row_topk(row_vec, max_per_row);
    };

    extract_row(L1, next_BM, 0.0);

    float bmax = 0.0f;
    for (int j = 0; j <= L2; ++j) {
        float v = std::max({next_BM[j], next_BLx[j], next_BLy[j]});
        if (has_short) v = std::max({v, next_BIx[j], next_BIy[j]});
        if (v > bmax) bmax = v;
    }
    float d_scale = (bmax > 0.0f) ? (FB_SCALE_TARGET / bmax) : 1.0f;
    for (int j = 0; j <= L2; ++j) {
        next_BM[j] *= d_scale; next_BLx[j] *= d_scale; next_BLy[j] *= d_scale;
        if (has_short) { next_BIx[j] *= d_scale; next_BIy[j] *= d_scale; }
    }
    double logD = std::log(static_cast<double>(d_scale));

    for (int i = L1 - 1; i >= 1; --i) {
        fill_emit_row(i + 1, emit);

        if (has_short) {
            for (int j = 0; j < L2; ++j) {
                float m_diag = emit[j + 1] * next_BM[j + 1];
                float bix = next_BIx[j];
                float blx = next_BLx[j];
                uM[j]  = t_MM * m_diag + t_MI * bix + t_ML * blx;
                uIx[j] = t_IM * m_diag + t_II * bix;
                uLx[j] = t_LM * m_diag + t_LL * blx;
                uIy[j] = t_IM * m_diag;
                uLy[j] = t_LM * m_diag;
            }
            uIx[0] = t_IM * (emit[1] * next_BM[1]) + t_II_term * next_BIx[0];
            uLx[0] = t_LM * (emit[1] * next_BM[1]) + t_LL_term * next_BLx[0];

            cur_BM[L2]  = t_MI * next_BIx[L2] + t_ML * next_BLx[L2];
            cur_BIx[L2] = t_II_term * next_BIx[L2];
            cur_BLx[L2] = t_LL_term * next_BLx[L2];
            cur_BIy[L2] = 0.0f;
            cur_BLy[L2] = 0.0f;

            float iy_r = 0.0f, ly_r = 0.0f;
            bmax = std::max({cur_BM[L2], cur_BIx[L2], cur_BLx[L2]});
            for (int j = L2 - 1; j >= 0; --j) {
                float n_iy = uIy[j] + t_II * iy_r;
                float n_ly = uLy[j] + t_LL * ly_r;
                float bm   = uM[j]  + t_MI * iy_r + t_ML * ly_r;
                cur_BM[j]  = bm;
                cur_BIx[j] = uIx[j];
                cur_BLx[j] = uLx[j];
                cur_BIy[j] = n_iy;
                cur_BLy[j] = n_ly;
                iy_r = n_iy;
                ly_r = n_ly;
                float v1 = bm > uIx[j] ? bm : uIx[j];
                float v2 = n_iy > uLx[j] ? n_iy : uLx[j];
                float v3 = v1 > v2 ? v1 : v2;
                float v  = v3 > n_ly ? v3 : n_ly;
                if (v > bmax) bmax = v;
            }

            extract_row(i, cur_BM, logD);

            d_scale = (bmax > 0.0f) ? (FB_SCALE_TARGET / bmax) : 1.0f;
            for (int j = 0; j <= L2; ++j) {
                cur_BM[j]  *= d_scale;
                cur_BIx[j] *= d_scale;
                cur_BIy[j] *= d_scale;
                cur_BLx[j] *= d_scale;
                cur_BLy[j] *= d_scale;
            }
            logD += std::log(static_cast<double>(d_scale));
        } else {
            for (int j = 0; j < L2; ++j) {
                float m_diag = emit[j + 1] * next_BM[j + 1];
                float blx = next_BLx[j];
                uM[j]  = t_MM * m_diag + t_ML * blx;
                uLx[j] = t_LM * m_diag + t_LL * blx;
                uLy[j] = t_LM * m_diag;
            }
            uLx[0] = t_LM * (emit[1] * next_BM[1]) + t_LL_term * next_BLx[0];

            cur_BM[L2]  = t_ML * next_BLx[L2];
            cur_BLx[L2] = t_LL_term * next_BLx[L2];
            cur_BLy[L2] = 0.0f;

            float ly_r = 0.0f;
            bmax = cur_BM[L2] > cur_BLx[L2] ? cur_BM[L2] : cur_BLx[L2];
            for (int j = L2 - 1; j >= 0; --j) {
                float n_ly = uLy[j] + t_LL * ly_r;
                float bm   = uM[j]  + t_ML * ly_r;
                cur_BM[j]  = bm;
                cur_BLx[j] = uLx[j];
                cur_BLy[j] = n_ly;
                ly_r = n_ly;
                float v1 = bm > uLx[j] ? bm : uLx[j];
                float v  = v1 > n_ly ? v1 : n_ly;
                if (v > bmax) bmax = v;
            }

            extract_row(i, cur_BM, logD);

            d_scale = (bmax > 0.0f) ? (FB_SCALE_TARGET / bmax) : 1.0f;
            for (int j = 0; j <= L2; ++j) {
                cur_BM[j]  *= d_scale;
                cur_BLx[j] *= d_scale;
                cur_BLy[j] *= d_scale;
            }
            logD += std::log(static_cast<double>(d_scale));
        }

        std::swap(next_BM, cur_BM);
        std::swap(next_BIx, cur_BIx);
        std::swap(next_BIy, cur_BIy);
        std::swap(next_BLx, cur_BLx);
        std::swap(next_BLy, cur_BLy);
    }

    if (out_logZ_bwd) {
        fill_emit_row(1, emit);
        double iy_r = 0.0, ly_r = 0.0;
        for (int j = L2; j >= 1; --j) {
            double m_diag = (j < L2) ? (static_cast<double>(emit[j + 1]) * static_cast<double>(next_BM[j + 1])) : 0.0;
            iy_r = p.t_IM * m_diag + p.t_II_term * iy_r;
            ly_r = p.t_LM * m_diag + p.t_LL_term * ly_r;
        }
        double Z_bwd_tilde = p.pi_M * static_cast<double>(emit[1]) * static_cast<double>(next_BM[1])
                           + p.pi_L * (static_cast<double>(next_BLx[0]) + ly_r);
        if (has_short) Z_bwd_tilde += p.pi_I * (static_cast<double>(next_BIx[0]) + iy_r);
        *out_logZ_bwd = std::log(Z_bwd_tilde) - logD;
    }

    size_t total_nnz = 0;
    for (int r = 0; r < L1; ++r) total_nnz += ws.tmp_rows[static_cast<size_t>(r)].size();
    sp.col.reserve(total_nnz);
    sp.val.reserve(total_nnz);
    for (int r = 0; r < L1; ++r) {
        for (const auto& kv : ws.tmp_rows[static_cast<size_t>(r)]) {
            sp.col.push_back(kv.first);
            sp.val.push_back(kv.second);
        }
        sp.row_ptr[static_cast<size_t>(r + 1)] = static_cast<uint32_t>(sp.col.size());
    }
    return sp;
}

// Local 5-state (or 3-state) float32 AVX2 Forward-Backward (Smith-Waterman Partition Function)
template <typename EmitRowFn>
inline SparseMatrix forward_backward_local_5state(int L1, int L2,
                                                  const PairHMMParams& p,
                                                  EmitRowFn&& fill_emit_row,
                                                  FBWorkspace& ws,
                                                  float cutoff = 0.01f,
                                                  int max_per_row = 10,
                                                  double* out_logZ_fwd = nullptr,
                                                  double* out_logZ_bwd = nullptr) {
    SparseMatrix sp(L1, L2);
    if (L1 == 0 || L2 == 0) return sp;

    ws.ensure(L1, L2);
    const int stride = L2 + 1;

    float* prev_M  = ws.fM0.data();
    float* prev_Ix = ws.fIx0.data();
    float* prev_Iy = ws.fIy0.data();
    float* prev_Lx = ws.fLx0.data();
    float* prev_Ly = ws.fLy0.data();

    float* cur_M   = ws.fM1.data();
    float* cur_Ix  = ws.fIx1.data();
    float* cur_Iy  = ws.fIy1.data();
    float* cur_Lx  = ws.fLx1.data();
    float* cur_Ly  = ws.fLy1.data();

    float* emit    = ws.emit_row.data();
    float* F_M     = ws.F_M.data();
    double* logC   = ws.logC.data();
    double* row_lz = ws.row_log_z.data();

    const float t_MM = static_cast<float>(p.t_MM);
    const float t_MI = static_cast<float>(p.t_MI), t_IM = static_cast<float>(p.t_IM), t_II = static_cast<float>(p.t_II);
    const float t_ML = static_cast<float>(p.t_ML), t_LM = static_cast<float>(p.t_LM), t_LL = static_cast<float>(p.t_LL);
    const bool has_long = (p.t_ML > 0.0);

    std::fill(prev_M,  prev_M  + stride, 0.0f);
    std::fill(prev_Ix, prev_Ix + stride, 0.0f);
    std::fill(prev_Iy, prev_Iy + stride, 0.0f);
    std::fill(prev_Lx, prev_Lx + stride, 0.0f);
    std::fill(prev_Ly, prev_Ly + stride, 0.0f);

    float eta_scaled = static_cast<float>(p.local_eta) * FB_SCALE_TARGET;
    logC[0] = std::log(static_cast<double>(FB_SCALE_TARGET));
    double max_row_lz = -std::numeric_limits<double>::infinity();

    for (int i = 1; i <= L1; ++i) {
        fill_emit_row(i, emit);
        cur_M[0] = cur_Ix[0] = cur_Iy[0] = cur_Lx[0] = cur_Ly[0] = 0.0f;

        if (has_long) {
            for (int j = 1; j <= L2; ++j) {
                float from_prev = eta_scaled
                                + t_MM * prev_M[j - 1]
                                + t_IM * (prev_Ix[j - 1] + prev_Iy[j - 1])
                                + t_LM * (prev_Lx[j - 1] + prev_Ly[j - 1]);
                cur_M[j]  = emit[j] * from_prev;
                cur_Ix[j] = t_MI * prev_M[j] + t_II * prev_Ix[j];
                cur_Lx[j] = t_ML * prev_M[j] + t_LL * prev_Lx[j];
            }
            float iy_prev = 0.0f, ly_prev = 0.0f;
            float rmax = eta_scaled;
            for (int j = 1; j <= L2; ++j) {
                iy_prev = t_MI * cur_M[j - 1] + t_II * iy_prev;
                ly_prev = t_ML * cur_M[j - 1] + t_LL * ly_prev;
                cur_Iy[j] = iy_prev;
                cur_Ly[j] = ly_prev;
                float v1 = cur_M[j] > cur_Ix[j] ? cur_M[j] : cur_Ix[j];
                float v2 = iy_prev  > cur_Lx[j] ? iy_prev  : cur_Lx[j];
                float v3 = v1 > v2 ? v1 : v2;
                float v  = v3 > ly_prev ? v3 : ly_prev;
                if (v > rmax) rmax = v;
            }
            float ci = (rmax > 0.0f) ? (FB_SCALE_TARGET / rmax) : 1.0f;
            eta_scaled *= ci;
            float* fm_row = F_M + static_cast<size_t>(i) * stride;
            fm_row[0] = 0.0f;
            double row_m_sum = 0.0;
            for (int j = 1; j <= L2; ++j) {
                cur_M[j]  *= ci;
                cur_Ix[j] *= ci;
                cur_Iy[j] *= ci;
                cur_Lx[j] *= ci;
                cur_Ly[j] *= ci;
                fm_row[j] = cur_M[j];
                row_m_sum += static_cast<double>(cur_M[j]);
            }
            logC[i] = logC[i - 1] + std::log(static_cast<double>(ci));
            double lz = (row_m_sum > 0.0) ? (std::log(row_m_sum) - logC[i])
                                          : -std::numeric_limits<double>::infinity();
            row_lz[i] = lz;
            if (lz > max_row_lz) max_row_lz = lz;
        } else {
            for (int j = 1; j <= L2; ++j) {
                float from_prev = eta_scaled
                                + t_MM * prev_M[j - 1]
                                + t_IM * (prev_Ix[j - 1] + prev_Iy[j - 1]);
                cur_M[j]  = emit[j] * from_prev;
                cur_Ix[j] = t_MI * prev_M[j] + t_II * prev_Ix[j];
            }
            float iy_prev = 0.0f;
            float rmax = eta_scaled;
            for (int j = 1; j <= L2; ++j) {
                iy_prev = t_MI * cur_M[j - 1] + t_II * iy_prev;
                cur_Iy[j] = iy_prev;
                float v1 = cur_M[j] > cur_Ix[j] ? cur_M[j] : cur_Ix[j];
                float v  = v1 > iy_prev ? v1 : iy_prev;
                if (v > rmax) rmax = v;
            }
            float ci = (rmax > 0.0f) ? (FB_SCALE_TARGET / rmax) : 1.0f;
            eta_scaled *= ci;
            float* fm_row = F_M + static_cast<size_t>(i) * stride;
            fm_row[0] = 0.0f;
            double row_m_sum = 0.0;
            for (int j = 1; j <= L2; ++j) {
                cur_M[j]  *= ci;
                cur_Ix[j] *= ci;
                cur_Iy[j] *= ci;
                fm_row[j] = cur_M[j];
                row_m_sum += static_cast<double>(cur_M[j]);
            }
            logC[i] = logC[i - 1] + std::log(static_cast<double>(ci));
            double lz = (row_m_sum > 0.0) ? (std::log(row_m_sum) - logC[i])
                                          : -std::numeric_limits<double>::infinity();
            row_lz[i] = lz;
            if (lz > max_row_lz) max_row_lz = lz;
        }

        std::swap(prev_M, cur_M);
        std::swap(prev_Ix, cur_Ix);
        std::swap(prev_Iy, cur_Iy);
        std::swap(prev_Lx, cur_Lx);
        std::swap(prev_Ly, cur_Ly);
    }

    if (!std::isfinite(max_row_lz)) return sp;
    double z_sum = 0.0;
    for (int i = 1; i <= L1; ++i) {
        double d = row_lz[i] - max_row_lz;
        if (d > -700.0) z_sum += std::exp(d);
    }
    const double logZ = max_row_lz + std::log(z_sum);
    if (out_logZ_fwd) *out_logZ_fwd = logZ;

    // --- Backward pass (Local) ---
    float* next_BM  = ws.bM0.data();
    float* next_BIx = ws.bIx0.data();
    float* next_BIy = ws.bIy0.data();
    float* next_BLx = ws.bLx0.data();
    float* next_BLy = ws.bLy0.data();

    float* cur_BM   = ws.bM1.data();
    float* cur_BIx  = ws.bIx1.data();
    float* cur_BIy  = ws.bIy1.data();
    float* cur_BLx  = ws.bLx1.data();
    float* cur_BLy  = ws.bLy1.data();

    float* uM  = ws.uM.data();
    float* uIx = ws.uIx.data();
    float* uIy = ws.uIy.data();
    float* uLx = ws.uLx.data();
    float* uLy = ws.uLy.data();

    float end_scaled = FB_SCALE_TARGET;
    double logD = std::log(static_cast<double>(FB_SCALE_TARGET));
    double max_bwd_lz = -std::numeric_limits<double>::infinity();

    next_BM[0] = next_BIx[0] = next_BIy[0] = next_BLx[0] = next_BLy[0] = 0.0f;
    for (int j = 1; j <= L2; ++j) {
        next_BM[j]  = end_scaled;
        next_BIx[j] = 0.0f;
        next_BIy[j] = 0.0f;
        next_BLx[j] = 0.0f;
        next_BLy[j] = 0.0f;
    }

    auto extract_row = [&](int i1, const float* bm_row, double logD_cur) {
        auto& row_vec = ws.tmp_rows[static_cast<size_t>(i1 - 1)];
        row_vec.clear();
        double log_alpha = -logC[i1] - logD_cur - logZ;
        double alpha = (log_alpha > -700.0 && log_alpha < 700.0) ? std::exp(log_alpha) : 0.0;
        const float* fm_row = F_M + static_cast<size_t>(i1) * stride;
        for (int j = 1; j <= L2; ++j) {
            double prob = static_cast<double>(fm_row[j]) * static_cast<double>(bm_row[j]) * alpha;
            if (prob >= static_cast<double>(cutoff)) {
                if (prob > 1.0) prob = 1.0;
                row_vec.emplace_back(static_cast<uint32_t>(j - 1), static_cast<float>(prob));
            }
        }
        prune_row_topk(row_vec, max_per_row);
    };

    extract_row(L1, next_BM, logD);
    if (out_logZ_bwd) {
        fill_emit_row(L1, emit);
        double rs = 0.0;
        for (int j = 1; j <= L2; ++j) rs += p.local_eta * static_cast<double>(emit[j]) * static_cast<double>(next_BM[j]);
        double lz = (rs > 0.0) ? (std::log(rs) - logD) : -std::numeric_limits<double>::infinity();
        row_lz[L1] = lz;
        if (lz > max_bwd_lz) max_bwd_lz = lz;
    }

    for (int i = L1 - 1; i >= 1; --i) {
        fill_emit_row(i + 1, emit);

        if (has_long) {
            for (int j = 1; j < L2; ++j) {
                float m_diag = emit[j + 1] * next_BM[j + 1];
                float bix = next_BIx[j];
                float blx = next_BLx[j];
                uM[j]  = end_scaled + t_MM * m_diag + t_MI * bix + t_ML * blx;
                uIx[j] = t_IM * m_diag + t_II * bix;
                uLx[j] = t_LM * m_diag + t_LL * blx;
                uIy[j] = t_IM * m_diag;
                uLy[j] = t_LM * m_diag;
            }
            cur_BM[L2]  = end_scaled + t_MI * next_BIx[L2] + t_ML * next_BLx[L2];
            cur_BIx[L2] = t_II * next_BIx[L2];
            cur_BLx[L2] = t_LL * next_BLx[L2];
            cur_BIy[L2] = 0.0f;
            cur_BLy[L2] = 0.0f;

            float iy_r = 0.0f, ly_r = 0.0f;
            float bmax = std::max({end_scaled, cur_BM[L2], cur_BIx[L2], cur_BLx[L2]});
            for (int j = L2 - 1; j >= 1; --j) {
                float n_iy = uIy[j] + t_II * iy_r;
                float n_ly = uLy[j] + t_LL * ly_r;
                float bm   = uM[j]  + t_MI * iy_r + t_ML * ly_r;
                cur_BM[j]  = bm;
                cur_BIx[j] = uIx[j];
                cur_BLx[j] = uLx[j];
                cur_BIy[j] = n_iy;
                cur_BLy[j] = n_ly;
                iy_r = n_iy;
                ly_r = n_ly;
                float v1 = bm > uIx[j] ? bm : uIx[j];
                float v2 = n_iy > uLx[j] ? n_iy : uLx[j];
                float v3 = v1 > v2 ? v1 : v2;
                float v  = v3 > n_ly ? v3 : n_ly;
                if (v > bmax) bmax = v;
            }

            extract_row(i, cur_BM, logD);
            if (out_logZ_bwd) {
                fill_emit_row(i, emit);
                double rs = 0.0;
                for (int j = 1; j <= L2; ++j) rs += p.local_eta * static_cast<double>(emit[j]) * static_cast<double>(cur_BM[j]);
                double lz = (rs > 0.0) ? (std::log(rs) - logD) : -std::numeric_limits<double>::infinity();
                row_lz[i] = lz;
                if (lz > max_bwd_lz) max_bwd_lz = lz;
            }

            float d_scale = (bmax > 0.0f) ? (FB_SCALE_TARGET / bmax) : 1.0f;
            end_scaled *= d_scale;
            for (int j = 1; j <= L2; ++j) {
                cur_BM[j]  *= d_scale;
                cur_BIx[j] *= d_scale;
                cur_BIy[j] *= d_scale;
                cur_BLx[j] *= d_scale;
                cur_BLy[j] *= d_scale;
            }
            logD += std::log(static_cast<double>(d_scale));
        } else {
            for (int j = 1; j < L2; ++j) {
                float m_diag = emit[j + 1] * next_BM[j + 1];
                float bix = next_BIx[j];
                uM[j]  = end_scaled + t_MM * m_diag + t_MI * bix;
                uIx[j] = t_IM * m_diag + t_II * bix;
                uIy[j] = t_IM * m_diag;
            }
            cur_BM[L2]  = end_scaled + t_MI * next_BIx[L2];
            cur_BIx[L2] = t_II * next_BIx[L2];
            cur_BIy[L2] = 0.0f;

            float iy_r = 0.0f;
            float bmax = std::max({end_scaled, cur_BM[L2], cur_BIx[L2]});
            for (int j = L2 - 1; j >= 1; --j) {
                float n_iy = uIy[j] + t_II * iy_r;
                float bm   = uM[j]  + t_MI * iy_r;
                cur_BM[j]  = bm;
                cur_BIx[j] = uIx[j];
                cur_BIy[j] = n_iy;
                iy_r = n_iy;
                float v1 = bm > uIx[j] ? bm : uIx[j];
                float v  = v1 > n_iy ? v1 : n_iy;
                if (v > bmax) bmax = v;
            }

            extract_row(i, cur_BM, logD);
            if (out_logZ_bwd) {
                fill_emit_row(i, emit);
                double rs = 0.0;
                for (int j = 1; j <= L2; ++j) rs += p.local_eta * static_cast<double>(emit[j]) * static_cast<double>(cur_BM[j]);
                double lz = (rs > 0.0) ? (std::log(rs) - logD) : -std::numeric_limits<double>::infinity();
                row_lz[i] = lz;
                if (lz > max_bwd_lz) max_bwd_lz = lz;
            }

            float d_scale = (bmax > 0.0f) ? (FB_SCALE_TARGET / bmax) : 1.0f;
            end_scaled *= d_scale;
            for (int j = 1; j <= L2; ++j) {
                cur_BM[j]  *= d_scale;
                cur_BIx[j] *= d_scale;
                cur_BIy[j] *= d_scale;
            }
            logD += std::log(static_cast<double>(d_scale));
        }

        std::swap(next_BM, cur_BM);
        std::swap(next_BIx, cur_BIx);
        std::swap(next_BIy, cur_BIy);
        std::swap(next_BLx, cur_BLx);
        std::swap(next_BLy, cur_BLy);
    }

    if (out_logZ_bwd) {
        double bz = 0.0;
        for (int i = 1; i <= L1; ++i) {
            double d = row_lz[i] - max_bwd_lz;
            if (d > -700.0) bz += std::exp(d);
        }
        *out_logZ_bwd = max_bwd_lz + std::log(bz);
    }

    size_t total_nnz = 0;
    for (int r = 0; r < L1; ++r) total_nnz += ws.tmp_rows[static_cast<size_t>(r)].size();
    sp.col.reserve(total_nnz);
    sp.val.reserve(total_nnz);
    for (int r = 0; r < L1; ++r) {
        for (const auto& kv : ws.tmp_rows[static_cast<size_t>(r)]) {
            sp.col.push_back(kv.first);
            sp.val.push_back(kv.second);
        }
        sp.row_ptr[static_cast<size_t>(r + 1)] = static_cast<uint32_t>(sp.col.size());
    }
    return sp;
}

inline SparseMatrix compute_seq_pair_posteriors(const Sequence& s1, const Sequence& s2,
                                                const ScoringModel& model,
                                                const PairHMMParams& params,
                                                FBWorkspace& ws,
                                                float cutoff = 0.01f,
                                                int max_per_row = 10,
                                                double* out_logZ_fwd = nullptr,
                                                double* out_logZ_bwd = nullptr) {
    const int L1 = static_cast<int>(s1.enc.size());
    const int L2 = static_cast<int>(s2.enc.size());
    const uint8_t* x = s1.enc.data();
    const uint8_t* y = s2.enc.data();
    return forward_backward_5state(
        L1, L2, params,
        [&](int i1, float* out) {
            const float* row_e = model.emit_odds_f[x[i1 - 1]];
            for (int j = 1; j <= L2; ++j) out[j] = row_e[y[j - 1]];
        },
        ws, cutoff, max_per_row, out_logZ_fwd, out_logZ_bwd
    );
}

inline SparseMatrix compute_seq_pair_posteriors_local(const Sequence& s1, const Sequence& s2,
                                                      const ScoringModel& model,
                                                      const PairHMMParams& params,
                                                      FBWorkspace& ws,
                                                      float cutoff = 0.01f,
                                                      int max_per_row = 10,
                                                      double* out_logZ_fwd = nullptr,
                                                      double* out_logZ_bwd = nullptr) {
    const int L1 = static_cast<int>(s1.enc.size());
    const int L2 = static_cast<int>(s2.enc.size());
    const uint8_t* x = s1.enc.data();
    const uint8_t* y = s2.enc.data();
    return forward_backward_local_5state(
        L1, L2, params,
        [&](int i1, float* out) {
            const float* row_e = model.emit_odds_f[x[i1 - 1]];
            for (int j = 1; j <= L2; ++j) out[j] = row_e[y[j - 1]];
        },
        ws, cutoff, max_per_row, out_logZ_fwd, out_logZ_bwd
    );
}

inline double compute_sparse_mea_score(const SparseMatrix& P) {
    if (P.rows == 0 || P.cols == 0 || P.nnz() == 0) return 0.0;
    const int C = P.cols;
    std::vector<double> bit(static_cast<size_t>(C) + 1, 0.0);
    std::vector<std::pair<uint32_t, double>> updates;
    updates.reserve(64);
    double global_best = 0.0;

    for (int r = 0; r < P.rows; ++r) {
        uint32_t s = P.row_ptr[r], e = P.row_ptr[r + 1];
        if (s == e) continue;
        updates.clear();
        for (uint32_t k = s; k < e; ++k) {
            uint32_t c = P.col[k];
            double best_prev = 0.0;
            for (uint32_t idx = c; idx > 0; idx &= idx - 1) {
                if (bit[idx] > best_prev) best_prev = bit[idx];
            }
            double cand = best_prev + static_cast<double>(P.val[k]);
            if (cand > global_best) global_best = cand;
            updates.emplace_back(c + 1, cand);
        }
        for (const auto& u : updates) {
            for (uint32_t idx = u.first; idx <= static_cast<uint32_t>(C); idx += idx & (~idx + 1)) {
                if (u.second > bit[idx]) bit[idx] = u.second;
                else break;
            }
        }
    }
    return global_best;
}

} // namespace stratamsa
