/* Watches the matrix products of numpy, scipy and torch in a running program (DYLD_INSERT_LIBRARIES). With beta == 0 the result is write-only, so its memory is filled with NaN BEFORE the call:
   a routine that leaves an element unwritten is then caught every time and not only by chance. Afterwards the result is searched for values that are not finite.
   One line per process and routine goes to $NAN_LOG. Built by task10/nan/replay.py. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef long I; typedef int J;
enum { ROW = 101, COL = 102, NO = 111 };
#define D(ret_, name, sym, args) extern ret_ name args __asm("_" sym);
D(void, sgemv64, "cblas_sgemv$NEWLAPACK$ILP64", (int, int, I, I, float, const float *, I, const float *, I, float, float *, I))
D(void, dgemv64, "cblas_dgemv$NEWLAPACK$ILP64", (int, int, I, I, double, const double *, I, const double *, I, double, double *, I))
D(void, sgemm64, "cblas_sgemm$NEWLAPACK$ILP64", (int, int, int, I, I, I, float, const float *, I, const float *, I, float, float *, I))
D(void, dgemm64, "cblas_dgemm$NEWLAPACK$ILP64", (int, int, int, I, I, I, double, const double *, I, const double *, I, double, double *, I))
D(void, sgemvn, "sgemv$NEWLAPACK", (const char *, const J *, const J *, const float *, const float *, const J *, const float *, const J *, const float *, float *, const J *))
D(void, sgemvo, "sgemv_", (const char *, const J *, const J *, const float *, const float *, const J *, const float *, const J *, const float *, float *, const J *))
enum { SGEMV, DGEMV, SGEMM, DGEMM, SGEMV_SCIPY, SGEMV_TORCH, KINDS };
static const char *names[] = {"numpy sgemv", "numpy dgemv", "numpy sgemm", "numpy dgemm", "scipy sgemv", "torch sgemv"};
static long calls[KINDS], trap[KINDS], bad[KINDS], bad_in[KINDS], biggest[KINDS];
static void note(const char *what, int k, long m, long n, long nan) {
  char *f = getenv("NAN_LOG"); if (!f) return;
  FILE *o = fopen(f, "a"); if (!o) return;
  fprintf(o, "%d\t%s\t%s\t%ld\t%ld\t%ld\n", getpid(), what, names[k], m, n, nan); fclose(o);
}
/* for a matrix that starts on a 64-byte boundary; the general rule is in rule.py. The search for NaN after the call does not use this rule. */
static int trapped(long m, long n) { return n >= 256 && m > 512 && m % 512 > 0 && m % 512 < 64; }
#define GEMV_BODY(T, k, colmajor_notrans, my, ny, y, iy, beta, x, ix, a, call)                                    \
  long len = (colmajor_notrans) ? my : ny, s = labs((long)(iy)), wrong = 0; __atomic_add_fetch(&calls[k], 1, 5);      \
  if (len > biggest[k]) biggest[k] = len;                                                                          \
  int t = (colmajor_notrans) && trapped(my, ny); if (t) { __atomic_add_fetch(&trap[k], 1, 5); note("trap size", k, my, ny, 0); } \
  if ((beta) == 0) for (long i = 0; i < len; i++) (y)[i * s] = NAN;                                                \
  call;                                                                                                            \
  for (long i = 0; i < len; i++) wrong += !isfinite((y)[i * s]);                                                   \
  if (wrong) { long lx = (colmajor_notrans) ? ny : my, sx = labs((long)(ix)), dirty = 0; for (long i = 0; i < lx; i++) dirty += !isfinite((x)[i * sx]); \
    __atomic_add_fetch(dirty ? &bad_in[k] : &bad[k], 1, 5); note(dirty ? "NaN came in with the vector" : "NOT FINITE", k, my, ny, wrong); }
/* cblas: rows m, columns n of the matrix as given; stored by rows + transposed is the same call as stored by columns + not transposed */
#define CBLAS_GEMV(T, fn, real, k)                                                                                 \
  static void fn(int o, int tr, I m, I n, T al, const T *a, I la, const T *x, I ix, T be, T *y, I iy) {            \
    int nt = tr == NO, cn = (o == COL) == nt; I my = o == COL ? m : n, ny = o == COL ? n : m;                      \
    GEMV_BODY(T, k, cn, my, ny, y, iy, be, x, ix, a, real(o, tr, m, n, al, a, la, x, ix, be, y, iy)) }
CBLAS_GEMV(float, w_sgemv, sgemv64, SGEMV)
CBLAS_GEMV(double, w_dgemv, dgemv64, DGEMV)
#define CBLAS_GEMM(T, fn, real, k)                                                                                 \
  static void fn(int o, int ta, int tb, I m, I n, I p, T al, const T *a, I la, const T *b, I lb, T be, T *c, I lc) { \
    I outer = o == ROW ? m : n, inner = o == ROW ? n : m; long wrong = 0; __atomic_add_fetch(&calls[k], 1, 5); if (outer > biggest[k]) biggest[k] = outer; \
    if (be == 0) for (I i = 0; i < outer; i++) for (I j = 0; j < inner; j++) c[i * lc + j] = NAN;                  \
    real(o, ta, tb, m, n, p, al, a, la, b, lb, be, c, lc);                                                         \
    for (I i = 0; i < outer; i++) for (I j = 0; j < inner; j++) wrong += !isfinite(c[i * lc + j]);                 \
    if (wrong) { long dirty = 0; I ra = (o == ROW) == (ta == NO) ? m : p, ca = (o == ROW) == (ta == NO) ? p : m, rb = (o == ROW) == (tb == NO) ? p : n, cb = (o == ROW) == (tb == NO) ? n : p; \
      for (I i = 0; i < ra; i++) for (I j = 0; j < ca; j++) dirty += !isfinite(a[i * la + j]);                     \
      for (I i = 0; i < rb; i++) for (I j = 0; j < cb; j++) dirty += !isfinite(b[i * lb + j]);                     \
      __atomic_add_fetch(dirty ? &bad_in[k] : &bad[k], 1, 5); note(dirty ? "NaN came in with a matrix" : "NOT FINITE", k, m, n, wrong); } }
CBLAS_GEMM(float, w_sgemm, sgemm64, SGEMM)
CBLAS_GEMM(double, w_dgemm, dgemm64, DGEMM)
#define FORTRAN_GEMV(fn, real, k)                                                                                  \
  static void fn(const char *tr, const J *m, const J *n, const float *al, const float *a, const J *la, const float *x, const J *ix, const float *be, float *y, const J *iy) { \
    int cn = *tr == 'N' || *tr == 'n';                                                                             \
    GEMV_BODY(float, k, cn, (long)*m, (long)*n, y, *iy, *be, x, *ix, a, real(tr, m, n, al, a, la, x, ix, be, y, iy)) }
FORTRAN_GEMV(w_sgemvn, sgemvn, SGEMV_SCIPY)
FORTRAN_GEMV(w_sgemvo, sgemvo, SGEMV_TORCH)
#define SWAP(i, w, r) __attribute__((used, section("__DATA,__interpose"))) static const struct { const void *a, *b; } swap##i = {(const void *)w, (const void *)r};
SWAP(1, w_sgemv, sgemv64) SWAP(2, w_dgemv, dgemv64) SWAP(3, w_sgemm, sgemm64) SWAP(4, w_dgemm, dgemm64) SWAP(5, w_sgemvn, sgemvn) SWAP(6, w_sgemvo, sgemvo)
__attribute__((destructor)) static void end(void) {
  char *f = getenv("NAN_LOG"); if (!f) return; FILE *o = fopen(f, "a"); if (!o) return;
  for (int k = 0; k < KINDS; k++) if (calls[k]) fprintf(o, "%d\ttotal\t%s\t%ld\t%ld\t%ld\t%ld\t%ld\n", getpid(), names[k], calls[k], trap[k], bad[k], bad_in[k], biggest[k]);
  fclose(o);
}
