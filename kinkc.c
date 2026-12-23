/* The statistic of fold_slices.kink_cells: gain of one hinge relu(s-c), common to all cells, in the
   thin responses Y, on top of 1,s,s^2 fitted in every cell. X: thick coordinates (N x p), row-major. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct { double n, m, a, b, e1, e2, r0, r1, r2, y0, y1, y2; } cell;

int kink_eval(int N, int p, int q, int K, const float *X, const float *Y, const int *ci,
              const float *n, double c, int grad, int order, double *J, double *v, double *gn, double *gc, float *rres_out)
{
    float *s = malloc(sizeof(float) * N), *rr = malloc(sizeof(float) * N), *g = malloc(sizeof(float) * N);
    cell *C = calloc(K, sizeof(cell));
    float *vf = malloc(sizeof(float) * (q > p ? q : p));
    for (int i = 0; i < N; i++) { const float *x = X + (size_t)i * p; float t = 0; for (int j = 0; j < p; j++) t += x[j] * n[j]; s[i] = t; }
    for (int i = 0; i < N; i++) { cell *k = C + ci[i]; k->n += 1; k->m += s[i]; }
    for (int k = 0; k < K; k++) if (C[k].n > 0) C[k].m /= C[k].n;
    double *m3 = calloc(K, sizeof(double));
    for (int i = 0; i < N; i++) { cell *k = C + ci[i]; double t = s[i] - k->m; k->e1 += t * t; m3[ci[i]] += t * t * t; }
    for (int k = 0; k < K; k++) if (C[k].n > 0) { C[k].b = C[k].e1 / C[k].n; C[k].a = C[k].e1 > 1e-9 ? m3[k] / C[k].e1 : 0; }
    free(m3);
    /* orthogonal polynomials per cell: 1, t = s-m, t^2 - a t - b */
    for (int i = 0; i < N; i++) {
        cell *k = C + ci[i]; double t = s[i] - k->m, t2 = t * t - k->a * t - k->b, r = s[i] > c ? s[i] - c : 0;
        k->e2 += t2 * t2; k->r0 += r; k->r1 += r * t; k->r2 += r * t2;
    }
    if (order < 2) for (int k = 0; k < K; k++) C[k].e2 = 0;          /* straight-line background: no quadratic term */
    for (int k = 0; k < K; k++) { cell *z = C + k; if (z->n > 0) z->r0 /= z->n; z->r1 = z->e1 > 1e-9 ? z->r1 / z->e1 : 0; z->r2 = z->e2 > 1e-9 ? z->r2 / z->e2 : 0; }
    double den = 0;
    for (int i = 0; i < N; i++) {
        cell *k = C + ci[i]; double t = s[i] - k->m, t2 = t * t - k->a * t - k->b, r = s[i] > c ? s[i] - c : 0;
        rr[i] = r - k->r0 - k->r1 * t - k->r2 * t2; den += (double)rr[i] * rr[i];
    }
    if (rres_out) memcpy(rres_out, rr, sizeof(float) * N);
    if (den < 1e-300) den = 1e-300;
    memset(v, 0, sizeof(double) * q);
    for (int i0 = 0; i0 < N; i0 += 1024) {
        int i1 = i0 + 1024 < N ? i0 + 1024 : N; memset(vf, 0, sizeof(float) * q);
        for (int i = i0; i < i1; i++) { const float *y = Y + (size_t)i * q; float w = rr[i]; for (int j = 0; j < q; j++) vf[j] += w * y[j]; }
        for (int j = 0; j < q; j++) v[j] += vf[j];
    }
    double ss = 0; for (int j = 0; j < q; j++) ss += v[j] * v[j];
    *J = ss / den; for (int j = 0; j < q; j++) v[j] /= den;
    if (den < 1e-4 * N) { *J = 0; ss = 0; memset(v, 0, sizeof(double) * q); }     /* hinge indistinguishable from the background: no evidence */
    double vn = sqrt(ss) / den;
    if (grad) {
        memset(gn, 0, sizeof(double) * p); *gc = 0;
        if (vn > 1e-300) {
            float *y1 = malloc(sizeof(float) * N);
            for (int j = 0; j < q; j++) vf[j] = v[j] / vn;
            for (int i = 0; i < N; i++) { const float *y = Y + (size_t)i * q; float t = 0; for (int j = 0; j < q; j++) t += y[j] * vf[j]; y1[i] = t; }
            for (int i = 0; i < N; i++) { cell *k = C + ci[i]; double t = s[i] - k->m, t2 = t * t - k->a * t - k->b; k->y0 += y1[i]; k->y1 += y1[i] * t; k->y2 += y1[i] * t2; }
            for (int k = 0; k < K; k++) { cell *z = C + k; if (z->n > 0) z->y0 /= z->n; z->y1 = z->e1 > 1e-9 ? z->y1 / z->e1 : 0; z->y2 = z->e2 > 1e-9 ? z->y2 / z->e2 : 0; }
            double gcs = 0;
            for (int i = 0; i < N; i++) {
                cell *k = C + ci[i]; double t = s[i] - k->m, t2 = t * t - k->a * t - k->b, dt2 = 2 * t - k->a; int act = s[i] > c;
                double yr = y1[i] - k->y0 - k->y1 * t - k->y2 * t2, R1 = yr - rr[i] * vn;
                double d0 = k->y1 + k->y2 * dt2, d1 = d0 - vn * (k->r1 + k->r2 * dt2) + act * vn;
                g[i] = -2 * yr * d0 + 2 * R1 * d1; if (act) gcs += R1;
            }
            *gc = -2 * vn * gcs;
            for (int i0 = 0; i0 < N; i0 += 1024) {
                int i1 = i0 + 1024 < N ? i0 + 1024 : N; memset(vf, 0, sizeof(float) * p);
                for (int i = i0; i < i1; i++) { const float *x = X + (size_t)i * p; float w = g[i]; for (int j = 0; j < p; j++) vf[j] += w * x[j]; }
                for (int j = 0; j < p; j++) gn[j] += vf[j];
            }
            free(y1);
        }
    }
    free(s); free(rr); free(g); free(C); free(vf); return 0;
}
