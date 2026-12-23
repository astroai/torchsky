/*
 * The rows of the Gauss–Hermite LSF ⊗ box band operator (hermite_fill).
 *
 * Compiled at run time by torchsky._native_kernels with the system C
 * compiler and called through ctypes; the torch code of
 * torchsky.spectral_hermite (hermite_repeated_integrals and the rows of
 * hermite_operator) is the reference and the fallback.
 *
 * Pixel p's LSF is (1 − A) φ_σ(t)[1 + Σ h_n He_n(t/σ)] + A φ_{rσ}(t) and its
 * kernel K_p(u) = [G(u − a) − G(u − b)]/(b − a) over its box. B_j is a sum of
 * truncated powers at its knots with jumps J_jim, so
 * W_pj = Σ_{i,m} J_jim R_{m+1}(t_{j+i} + ζ), R_q the divided difference over
 * the box of Φ_q, the q-fold integral of 1 − G from the right (F_q) or
 * (−1)^{q+1} that of G from the left (L_q), whichever side B_j lies on. A
 * row evaluates Φ_q at its knots once and sums the jumps of each of its
 * columns; the response derivatives in (ζ, stretch, ln σ) are combinations
 * of R_{q−2}, R_{q−1}, R_q, their width derivatives P_q, P2_q and τ − c.
 *
 * Arrays are contiguous float64 and int64. jumps is [n_basis, p + 2, p + 1];
 * hermite is [n_rows, n_h]; wing is [n_rows, 2] (A, r). mode 0 fills the
 * values, 1 adds ∂W/∂ζ, 2 adds the nine response derivatives. values is
 * the band [n_out, n_rows, w]: row i's first width[i] entries are the
 * columns first[i] .. first[i] + width[i] − 1, the rest zero.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define P_MAX 7
#define H_MAX 16
/* Φ_q for q = −1 .. p + 1. */
#define Q_MAX (P_MAX + 3)

static const double SQRT1_2 = 0.70710678118654752440;
static const double INV_SQRT_2PI = 0.39894228040143267794;

/* plus[k + 1] = j_k(y) and minus[k + 1] = j_k(−y), k = −1 .. order:
 * j_{−1} = φ, j_0(y) = Φ(−y), k j_k = j_{k−2} − y j_{k−1}. Φ(±y) come from
 * one erf or erfc as torch.special.ndtr takes each. */
static void tail_pair(double y, int order, double *minus, double *plus) {
    double phi = exp(-0.5 * y * y) * INV_SQRT_2PI;
    double v = y * SQRT1_2, z = fabs(v), up, down; /* Φ(y), Φ(−y) */
    if (z < SQRT1_2) {
        double e = erf(v);
        up = 0.5 + 0.5 * e;
        down = 0.5 - 0.5 * e;
    } else {
        double r = 0.5 * erfc(z);
        up = v > 0.0 ? 1.0 - r : r;
        down = v > 0.0 ? r : 1.0 - r;
    }
    double sign[2] = {1.0, -1.0};
    double *out[2] = {plus, minus};
    for (int side = 0; side < 2; ++side) {
        double x = sign[side] * y, prev2 = phi, prev1 = side ? up : down;
        double *o = out[side];
        o[0] = prev2;
        o[1] = prev1;
        for (int k = 1; k <= order; ++k) {
            double next = (prev2 - x * prev1) / k;
            prev2 = prev1;
            prev1 = next;
            o[k + 1] = next;
        }
    }
}

/* L_q (left) and F_q (right) of G at t for q = lowest .. order, at index
 * q − lowest; width_q[q − lowest] = σ^q and wide_q[q − lowest] = (rσ)^q. */
static void profile(double t, double s, const double *h, int n_h, double amp,
                    double ratio, int order, int lowest, const double *width_q,
                    const double *wide_q, double *left, double *right) {
    double w = t / s;
    double he[H_MAX + 2];
    int n_he = n_h - lowest; /* He_0 .. He_{n_h − 1 − lowest} */
    he[0] = 1.0;
    if (n_he > 1) he[1] = w;
    for (int n = 1; n + 1 < n_he; ++n) he[n + 1] = w * he[n] - n * he[n - 1];
    double fl[Q_MAX], fr[Q_MAX], wl[Q_MAX], wr[Q_MAX];
    tail_pair(w, order, fl, fr);
    double phi = fr[0];
    if (amp != 0.0) tail_pair(w / ratio, order, wl, wr);
    for (int q = lowest; q <= order; ++q) {
        double cl = fl[q + 1], cr = fr[q + 1];
        for (int n = 1; n <= n_h; ++n) {
            double hn = h[n - 1];
            if (n <= q) {
                cl += ((n & 1) ? -hn : hn) * fl[q - n + 1];
                cr += hn * fr[q - n + 1];
            } else {
                double term = hn * he[n - q - 1] * phi;
                cl += (((q + 1) & 1) ? -term : term);
                cr += term;
            }
        }
        double core = (1.0 - amp) * width_q[q - lowest];
        left[q - lowest] = core * cl;
        right[q - lowest] = core * cr;
        if (amp != 0.0) {
            double wide = amp * wide_q[q - lowest];
            left[q - lowest] += wide * wl[q + 1];
            right[q - lowest] += wide * wr[q + 1];
        }
    }
}

/* One side's sequences at a knot from Φ at the box's edges: R_k
 * (k = lowest .. order), then for the response P_k (k > lowest) and P2_k
 * (k > lowest + 1). */
static void sequences(const double *pa, const double *pb, double ta, double tb,
                      double size, int order, int lowest, int response,
                      double *out) {
    int n_r = order + 1 - lowest;
    for (int i = 0; i < n_r; ++i) out[i] = (pb[i] - pa[i]) / size;
    if (!response) return;
    int at = n_r;
    for (int k = lowest + 1; k <= order; ++k) {
        int i = k - lowest;
        double db = k * pb[i] + tb * pb[i - 1];
        double da = k * pa[i] + ta * pa[i - 1];
        out[at++] = (db - da) / size;
    }
    for (int k = lowest + 2; k <= order; ++k) {
        int i = k - lowest;
        double db = k * k * pb[i] + tb * ((2 * k - 1) * pb[i - 1] + tb * pb[i - 2]);
        double da = k * k * pa[i] + ta * ((2 * k - 1) * pa[i - 1] + ta * pa[i - 2]);
        out[at++] = (db - da) / size;
    }
}

/* Fill rows r0 .. r1 − 1 of the band values [n_out, n_rows, w]. */
void hermite_fill(int64_t r0, int64_t r1, int64_t n_rows, const double *a,
                  const double *b, const double *sigma, const double *hermite,
                  int64_t n_h, const double *wing, const double *zeta,
                  const int64_t *first, const int64_t *width,
                  const double *knots, const double *jumps, int64_t degree,
                  int64_t mode, int64_t w, double *values) {
    int d = (int)degree;
    int order = d + 1;
    int response = mode == 2;
    int lowest = response ? -1 : 0;
    int n_r = order + 1 - lowest;
    int n_seq = response ? 3 * n_r - 3 : n_r;
    int n_out = mode == 2 ? 10 : (mode == 1 ? 2 : 1);
    int n_knot_max = (int)w + d + 1;
    double *seq_r = malloc(sizeof(double) * (size_t)n_knot_max * n_seq);
    double *seq_l = malloc(sizeof(double) * (size_t)n_knot_max * n_seq);
    double *tau = malloc(sizeof(double) * (size_t)n_knot_max);
    if (!seq_r || !seq_l || !tau) {
        free(seq_r);
        free(seq_l);
        free(tau);
        return;
    }
    for (int64_t r = r0; r < r1; ++r) {
        for (int o = 0; o < n_out; ++o)
            memset(values + ((int64_t)o * n_rows + r) * w, 0, sizeof(double) * w);
        int64_t cols = width[r];
        if (cols <= 0) continue;
        double ar = a[r], br = b[r], s = sigma[r], z = zeta[r];
        double amp = wing[2 * r];
        double ratio = amp > 0.0 ? wing[2 * r + 1] : 1.0;
        const double *h = hermite + r * n_h;
        double size = br - ar, middle = 0.5 * (ar + br);
        int64_t j0 = first[r];
        int n_knot = (int)cols + d + 1;
        double width_q[Q_MAX], wide_q[Q_MAX];
        for (int q = lowest; q <= order; ++q) {
            width_q[q - lowest] = pow(s, q);
            wide_q[q - lowest] = pow(ratio * s, q);
        }
        for (int k = 0; k < n_knot; ++k) {
            double t = knots[j0 + k] + z;
            double la[Q_MAX], ra_[Q_MAX], lb[Q_MAX], rb[Q_MAX];
            double ta = t - ar, tb = t - br;
            tau[k] = t;
            profile(ta, s, h, (int)n_h, amp, ratio, order, lowest, width_q, wide_q,
                    la, ra_);
            profile(tb, s, h, (int)n_h, amp, ratio, order, lowest, width_q, wide_q,
                    lb, rb);
            for (int q = lowest; q <= order; ++q) {
                if (!((q + 1) & 1)) continue; /* (−1)^{q+1} = 1 */
                la[q - lowest] = -la[q - lowest];
                lb[q - lowest] = -lb[q - lowest];
            }
            sequences(ra_, rb, ta, tb, size, order, lowest, response,
                      seq_r + (size_t)k * n_seq);
            sequences(la, lb, ta, tb, size, order, lowest, response,
                      seq_l + (size_t)k * n_seq);
        }
        for (int64_t c = 0; c < cols; ++c) {
            int64_t j = j0 + c;
            double centre = 0.5 * (knots[j] + knots[j + d + 1]) + z;
            const double *seq = centre > middle ? seq_r : seq_l;
            double acc[10] = {0.0};
            for (int i = 0; i <= d + 1; ++i) {
                const double *sk = seq + (size_t)(c + i) * n_seq;
                const double *jump = jumps + ((size_t)j * (d + 2) + i) * (d + 1);
                double sc = tau[c + i] - middle;
                for (int m = 0; m <= d; ++m) {
                    double jv = jump[m];
                    if (jv == 0.0) continue;
                    int q = m + 1;
                    double r0q = sk[q - lowest];
                    acc[0] += jv * r0q;
                    if (mode == 1) {
                        acc[1] -= jv * sk[q - 1 - lowest];
                    } else if (response) {
                        double r1q = sk[q - 1 - lowest], r2q = sk[q - 2 - lowest];
                        /* P_k at n_r + k − (lowest + 1), P2_k at
                         * 2 n_r − 1 + k − (lowest + 2). */
                        double p0 = sk[n_r + q - lowest - 1];
                        double p1 = sk[n_r + q - 1 - lowest - 1];
                        double p2 = sk[2 * n_r - 1 + q - lowest - 2];
                        acc[1] -= jv * r1q;
                        acc[2] += jv * ((q - 1) * r0q + sc * r1q);
                        acc[3] += jv * p0;
                        acc[4] += jv * r2q;
                        acc[5] += jv * (-(q - 2) * r1q - sc * r2q);
                        acc[6] -= jv * p1;
                        acc[7] += jv * ((q - 1) * (q - 2) * r0q
                                        + sc * (2 * (q - 2) * r1q + sc * r2q));
                        acc[8] += jv * ((q - 1) * p0 + sc * p1);
                        acc[9] += jv * p2;
                    }
                }
            }
            for (int o = 0; o < n_out; ++o)
                values[((int64_t)o * n_rows + r) * w + c] = acc[o];
        }
    }
    free(seq_r);
    free(seq_l);
    free(tau);
}
