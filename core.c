// Hot loops: anisotropic minimum-travel-time spread and the interval/pair lists of the gateway trees.
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct { float d; int i; } node;
static void push(node *h, int *n, float d, int i) { int k = (*n)++; while (k) { int p = (k - 1) >> 1; if (h[p].d <= d) break; h[k] = h[p]; k = p; } h[k].d = d; h[k].i = i; }
static node pop(node *h, int *n) { node r = h[0], x = h[--(*n)]; int k = 0; for (;;) { int c = 2 * k + 1; if (c >= *n) break; if (c + 1 < *n && h[c + 1].d < h[c].d) c++; if (h[c].d >= x.d) break; h[k] = h[c]; k = c; } h[k] = x; return r; }
static const int DY[32] = {0,0,1,-1,1,1,-1,-1,1,1,-1,-1,2,2,-2,-2,1,1,-1,-1,3,3,-3,-3,2,2,-2,-2,3,3,-3,-3};
static const int DX[32] = {1,-1,0,0,1,-1,1,-1,2,-2,2,-2,1,-1,1,-1,3,-3,3,-3,1,-1,1,-1,3,-3,3,-3,2,-2,2,-2};
// D: in = 0 on burnt cells and INF elsewhere, out = travel time. R: local rate of spread. Elliptical front with eccentricity e, wind towards angle th.
void spread(int G, const float *R, float e, float th, float *D) {
  int N = G * G, n = 0; node *h = malloc(sizeof(node) * N * 34); float w[32];
  for (int a = 0; a < 32; a++) { float L = hypotf(DY[a], DX[a]), c = cosf(atan2f(DY[a], DX[a]) - th); w[a] = L * (1 - e * c) / (1 - e); }
  for (int i = 0; i < N; i++) if (D[i] == 0) push(h, &n, 0, i);
  while (n) { node q = pop(h, &n); if (q.d > D[q.i]) continue; int y = q.i / G, x = q.i % G;
    for (int a = 0; a < 32; a++) { int Y = y + DY[a], X = x + DX[a]; if (Y < 0 || X < 0 || Y >= G || X >= G) continue; int j = Y * G + X;
      float m = R[((y + Y) / 2) * G + (x + X) / 2], r = fminf(m, .5f * (R[q.i] + R[j])), d = q.d + w[a] / r; if (d < D[j]) { D[j] = d; push(h, &n, d, j); } } }
  free(h);
}
static int cmp(const void *a, const void *b) { float x = *(float *)a, y = *(float *)b; return (x > y) - (x < y); }
// Children of group g are ch[off[g]..off[g+1]). Breakpoints {s, s+r, bin edges}; every interval is paired with every child of its group.
int build(int Ng, const int *off, const int *ch, const float *s, const float *alive, const float *r, int K, int sub, int maxm, int maxp, float *u, float *du, int *mg, int *pm, int *ps, int *np) {
  int m = 0, p = 0; float b[2048];
  for (int g = 0; g < Ng; g++) { int k = 0; for (int j = 0; j <= K; j++) b[k++] = (float)j / K;
    for (int c = off[g]; c < off[g + 1]; c++) { int i = ch[c]; if (!alive[i] && k < 2040) { if (s[i] < 1) b[k++] = s[i]; if (s[i] + r[g] < 1) b[k++] = s[i] + r[g]; } }
    qsort(b, k, sizeof(float), cmp);
    for (int j = 0; j + 1 < k; j++) for (int a = 0; a < sub; a++) { float w = (b[j + 1] - b[j]) / sub; if (w < 1e-6f) continue; if (m >= maxm) return -1; u[m] = b[j] + (a + .5f) * w; du[m] = w; mg[m] = g;
      for (int c = off[g]; c < off[g + 1]; c++) { if (p >= maxp) return -1; pm[p] = m; ps[p++] = ch[c]; } m++; } }
  *np = p; return m;
}
