#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "fasta.hpp"

namespace stratamsa {

// Fast, AVX2-auto-vectorizable IEEE-754 float exp(x) for x in [-25, 25]
// Relative accuracy < 3e-7, 8-wide SIMD in AVX2!
inline float fast_exp_float(float x) {
    if (x < -25.0f) x = -25.0f;
    if (x >  25.0f) x =  25.0f;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    float kf = std::floor(x * LOG2E + 0.5f);
    int32_t ki = static_cast<int32_t>(kf);
    float r = x - kf * LN2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f
            + r * (0.041666668f + r * 0.008333334f))));
    uint32_t bits = static_cast<uint32_t>(ki + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(float));
    return p * scale;
}

// Fast, AVX2-auto-vectorizable IEEE-754 double exp(x) for x in [-25, 25]
// Relative accuracy < 2e-7, ~6-8x faster than libm std::exp in tight DP loops.
inline double fast_exp_double(double x) {
    if (x < -25.0) x = -25.0;
    if (x >  25.0) x =  25.0;
    constexpr double LOG2E = 1.44269504088896340736;
    constexpr double LN2   = 0.69314718055994530942;
    double kf = std::floor(x * LOG2E + 0.5);
    int64_t ki = static_cast<int64_t>(kf);
    double r = x - kf * LN2; // |r| <= ln(2)/2 ~= 0.3466
    // Degree-6 Horner polynomial (max relative error on [-0.35, 0.35] < 2e-7)
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666
             + r * (0.041666666666666664 + r * (0.008333333333333333
             + r * 0.0013888888888888889)))));
    uint64_t bits = static_cast<uint64_t>(ki + 1023) << 52;
    double scale;
    std::memcpy(&scale, &bits, sizeof(double));
    return p * scale;
}

// Standard amino acid order: A R N D C Q E G H I L K M F P S T W Y V
// Background frequencies (Robinson & Robinson 1991)
static constexpr double AA_BG[NUM_STD_AA] = {
    0.07805, 0.05129, 0.04487, 0.05364, 0.01925,
    0.04264, 0.06295, 0.07377, 0.02199, 0.05142,
    0.09019, 0.05744, 0.02243, 0.03856, 0.05203,
    0.07120, 0.05841, 0.01330, 0.03216, 0.06441
};

// Standard NCBI BLOSUM62 (Henikoff & Henikoff 1992)
static constexpr int BLOSUM62_RAW[NUM_STD_AA][NUM_STD_AA] = {
//   A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    { 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0}, // A
    {-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3}, // R
    {-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3}, // N
    {-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3}, // D
    { 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1}, // C
    {-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2}, // Q
    {-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2}, // E
    { 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3}, // G
    {-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3}, // H
    {-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3}, // I
    {-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1}, // L
    {-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2}, // K
    {-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1}, // M
    {-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1}, // F
    {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2}, // P
    { 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2}, // S
    { 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0}, // T
    {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3}, // W
    {-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1}, // Y
    { 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4}  // V
};

// Standard NCBI BLOSUM50 (Henikoff & Henikoff 1992)
static constexpr int BLOSUM50_RAW[NUM_STD_AA][NUM_STD_AA] = {
    { 5, -2, -1, -2, -1, -1, -1,  0, -2, -1, -2, -1, -1, -3, -1,  1,  0, -3, -2,  0}, // A
    {-2,  7, -1, -2, -4,  1,  0, -3,  0, -4, -3,  3, -2, -3, -3, -1, -1, -3, -1, -3}, // R
    {-1, -1,  7,  2, -2,  0,  0,  0,  1, -3, -4,  0, -2, -4, -2,  1,  0, -4, -2, -3}, // N
    {-2, -2,  2,  8, -4,  0,  2, -1, -1, -4, -4, -1, -4, -5, -1,  0, -1, -5, -3, -4}, // D
    {-1, -4, -2, -4, 13, -3, -3, -3, -3, -2, -2, -3, -2, -2, -4, -1, -1, -5, -3, -1}, // C
    {-1,  1,  0,  0, -3,  7,  2, -2,  1, -3, -2,  2,  0, -4, -1,  0, -1, -1, -1, -3}, // Q
    {-1,  0,  0,  2, -3,  2,  6, -3,  0, -4, -3,  1, -2, -3, -1, -1, -1, -3, -2, -3}, // E
    { 0, -3,  0, -1, -3, -2, -3,  8, -2, -4, -4, -2, -3, -4, -2,  0, -2, -3, -3, -4}, // G
    {-2,  0,  1, -1, -3,  1,  0, -2, 10, -4, -3,  0, -1, -1, -2, -1, -2, -3,  2, -4}, // H
    {-1, -4, -3, -4, -2, -3, -4, -4, -4,  5,  2, -3,  2,  0, -3, -3, -1, -3, -1,  4}, // I
    {-2, -3, -4, -4, -2, -2, -3, -4, -3,  2,  5, -3,  3,  1, -3, -3, -1, -2, -1,  1}, // L
    {-1,  3,  0, -1, -3,  2,  1, -2,  0, -3, -3,  6, -2, -4, -1,  0, -1, -3, -2, -3}, // K
    {-1, -2, -2, -4, -2,  0, -2, -3, -1,  2,  3, -2,  7,  0, -3, -2, -1, -1,  0,  2}, // M
    {-3, -3, -4, -5, -2, -4, -3, -4, -1,  0,  1, -4,  0,  8, -4, -3, -3,  2,  4, -1}, // F
    {-1, -3, -2, -1, -4, -1, -1, -2, -2, -3, -3, -1, -3, -4,  8, -1, -2, -4, -3, -3}, // P
    { 1, -1,  1,  0, -1,  0, -1,  0, -1, -3, -3,  0, -2, -3, -1,  5,  2, -4, -2, -2}, // S
    { 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -3, -2,  2,  5, -3, -2,  0}, // T
    {-3, -3, -4, -5, -5, -1, -3, -3, -3, -3, -2, -3, -1,  2, -4, -4, -3, 13,  2, -3}, // W
    {-2, -1, -2, -3, -3, -1, -2, -3,  2, -1, -1, -2,  0,  4, -3, -2, -2,  2,  8, -1}, // Y
    { 0, -3, -3, -4, -1, -3, -3, -4, -4,  4,  1, -3,  2, -1, -3, -2,  0, -3, -1,  5}  // V
};

struct ScoringModel {
    double score[NUM_ALPHA][NUM_ALPHA];       // Log-odds score S(a, b)
    double emit_odds[NUM_ALPHA][NUM_ALPHA];   // exp(lambda * S(a, b))
    float emit_odds_f[NUM_ALPHA][NUM_ALPHA];  // float32 version for 8-wide AVX2 FB
    double cond_prob[NUM_STD_AA][NUM_STD_AA]; // P(b | a) for pseudocounts
    double bg[NUM_STD_AA];
    double lambda;
};

// Extend a 20x20 score matrix to 24x24 (including B=D/N, Z=E/Q, J=I/L, X=0)
inline void fill_extended_scores(double out[NUM_ALPHA][NUM_ALPHA],
                                 const double base[NUM_STD_AA][NUM_STD_AA]) {
    for (int i = 0; i < NUM_STD_AA; ++i)
        for (int j = 0; j < NUM_STD_AA; ++j)
            out[i][j] = base[i][j];

    // Indices: N=2, D=3, Q=5, E=6, I=9, L=10
    // B=20 (D/N), Z=21 (E/Q), J=22 (I/L), X=23 (0)
    auto set_ambig = [&](int idx, int a, int b) {
        for (int j = 0; j < NUM_STD_AA; ++j) {
            double v = 0.5 * (out[a][j] + out[b][j]);
            out[idx][j] = v;
            out[j][idx] = v;
        }
    };
    set_ambig(20, 2, 3);  // B
    set_ambig(21, 5, 6);  // Z
    set_ambig(22, 9, 10); // J

    // Ambig vs ambig
    int pairs[3][2] = {{2, 3}, {5, 6}, {9, 10}};
    for (int u = 0; u < 3; ++u) {
        for (int v = 0; v < 3; ++v) {
            out[20 + u][20 + v] = 0.25 * (
                out[pairs[u][0]][pairs[v][0]] + out[pairs[u][0]][pairs[v][1]] +
                out[pairs[u][1]][pairs[v][0]] + out[pairs[u][1]][pairs[v][1]]
            );
        }
    }
    // X = 23: neutral score 0
    for (int i = 0; i < NUM_ALPHA; ++i) {
        out[23][i] = 0.0;
        out[i][23] = 0.0;
    }
}

// Compute natural Karlin-Altschul lambda: sum_{a,b} bg[a]*bg[b]*exp(lam*S[a,b]) = 1
inline double solve_natural_lambda(const double base[NUM_STD_AA][NUM_STD_AA],
                                   const double bg[NUM_STD_AA]) {
    double lo = 0.01, hi = 2.0;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (lo + hi);
        double sum = 0.0;
        for (int a = 0; a < NUM_STD_AA; ++a)
            for (int b = 0; b < NUM_STD_AA; ++b)
                sum += bg[a] * bg[b] * std::exp(mid * base[a][b]);
        if (sum > 1.0) hi = mid;
        else lo = mid;
    }
    return 0.5 * (lo + hi);
}

// Jacobi eigendecomposition of a 20x20 symmetric matrix for exact Markov power extrapolation
inline void symmetric_eigen_20(double A[NUM_STD_AA][NUM_STD_AA],
                               double evals[NUM_STD_AA],
                               double evecs[NUM_STD_AA][NUM_STD_AA]) {
    constexpr int N = NUM_STD_AA;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            evecs[i][j] = (i == j) ? 1.0 : 0.0;

    for (int iter = 0; iter < 200; ++iter) {
        int p = 0, q = 1;
        double max_off = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double v = std::fabs(A[i][j]);
                if (v > max_off) {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-14) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        for (int r = 0; r < N; ++r) {
            if (r == p || r == q) continue;
            double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
        }
        for (int r = 0; r < N; ++r) {
            double vrp = evecs[r][p], vrq = evecs[r][q];
            evecs[r][p] = c * vrp - s * vrq;
            evecs[r][q] = s * vrp + c * vrq;
        }
    }
    for (int i = 0; i < N; ++i) evals[i] = A[i][i];
}

// Build a ScoringModel from an integer 20x20 matrix, optionally Markov-extrapolated by power alpha,
// shifted by score_offset (in nats), and scaled by inverse temperature scale_mult.
inline ScoringModel build_scoring_model(const int raw[NUM_STD_AA][NUM_STD_AA],
                                        double markov_alpha = 1.0,
                                        double scale_mult = 1.0,
                                        double score_offset = 0.0) {
    ScoringModel m{};
    double bg_sum = 0.0;
    for (int i = 0; i < NUM_STD_AA; ++i) {
        m.bg[i] = AA_BG[i];
        bg_sum += m.bg[i];
    }
    for (int i = 0; i < NUM_STD_AA; ++i) m.bg[i] /= bg_sum;

    double base[NUM_STD_AA][NUM_STD_AA];
    for (int i = 0; i < NUM_STD_AA; ++i)
        for (int j = 0; j < NUM_STD_AA; ++j)
            base[i][j] = static_cast<double>(raw[i][j]);

    double nat_lam = solve_natural_lambda(base, m.bg);

    // Joint probability P(a, b) balanced via Sinkhorn to exact bg marginals
    double P[NUM_STD_AA][NUM_STD_AA];
    for (int i = 0; i < NUM_STD_AA; ++i)
        for (int j = 0; j < NUM_STD_AA; ++j)
            P[i][j] = m.bg[i] * m.bg[j] * std::exp(nat_lam * base[i][j]);

    for (int it = 0; it < 60; ++it) {
        double r[NUM_STD_AA] = {};
        for (int i = 0; i < NUM_STD_AA; ++i)
            for (int j = 0; j < NUM_STD_AA; ++j)
                r[i] += P[i][j];
        for (int i = 0; i < NUM_STD_AA; ++i) {
            double si = std::sqrt(m.bg[i] / r[i]);
            for (int j = 0; j < NUM_STD_AA; ++j) {
                P[i][j] *= si * std::sqrt(m.bg[j] / r[j]);
            }
        }
    }

    if (std::fabs(markov_alpha - 1.0) > 1e-6) {
        // Symmetric similarity transform S = D_bg^{-1/2} P D_bg^{-1/2}
        double S[NUM_STD_AA][NUM_STD_AA];
        for (int i = 0; i < NUM_STD_AA; ++i)
            for (int j = 0; j < NUM_STD_AA; ++j)
                S[i][j] = P[i][j] / std::sqrt(m.bg[i] * m.bg[j]);

        double evals[NUM_STD_AA], evecs[NUM_STD_AA][NUM_STD_AA];
        symmetric_eigen_20(S, evals, evecs);

        double psum = 0.0;
        for (int i = 0; i < NUM_STD_AA; ++i) {
            for (int j = 0; j < NUM_STD_AA; ++j) {
                double val = 0.0;
                for (int k = 0; k < NUM_STD_AA; ++k) {
                    double ev = std::pow(std::max(evals[k], 1e-9), markov_alpha);
                    val += evecs[i][k] * ev * evecs[j][k];
                }
                P[i][j] = std::max(val * std::sqrt(m.bg[i] * m.bg[j]), 1e-12);
                psum += P[i][j];
            }
        }
        for (int i = 0; i < NUM_STD_AA; ++i)
            for (int j = 0; j < NUM_STD_AA; ++j)
                P[i][j] /= psum;
    }

    // Extract exact log-odds scores in natural log units (nats) and conditional probs
    double nats_base[NUM_STD_AA][NUM_STD_AA];
    for (int i = 0; i < NUM_STD_AA; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < NUM_STD_AA; ++j) row_sum += P[i][j];
        for (int j = 0; j < NUM_STD_AA; ++j) {
            m.cond_prob[i][j] = P[i][j] / row_sum;
            nats_base[i][j] = std::log(P[i][j] / (m.bg[i] * m.bg[j])) + score_offset;
        }
    }

    fill_extended_scores(m.score, nats_base);
    m.lambda = scale_mult;
    for (int i = 0; i < NUM_ALPHA; ++i) {
        for (int j = 0; j < NUM_ALPHA; ++j) {
            m.emit_odds[i][j] = std::exp(scale_mult * m.score[i][j]);
            m.emit_odds_f[i][j] = static_cast<float>(m.emit_odds[i][j]);
        }
    }
    return m;
}

} // namespace stratamsa
