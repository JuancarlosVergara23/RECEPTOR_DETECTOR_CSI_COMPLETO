/*
 * Núcleo DSP del preprocesamiento CSI. Todo en aritmética entera: el ESP32-C5 (rv32imac)
 * no tiene FPU y cada operación float se emula por software. La referencia bit-exacta está
 * en tools/preproc_ref.py (run_fixed); cualquier cambio aquí debe reflejarse allí.
 *
 * Formatos: amplitud Q8 (squared: Q0), Hampel en el mismo formato, PCA con W en Q14,
 * Butterworth en forma directa I con coeficientes Q30 y entrada desplazada IIR_IN_SHIFT bits.
 */
#include <stdbool.h>
#include <string.h>

#define CSI_PP_DEFINE_TABLES
#include "csi_preproc.h"

#define AMP_FRAC_BITS           8
#define APPROX_ALPHA_Q8         246     /* alpha-max-beta-min de error máximo mínimo: 0.96043 */
#define APPROX_BETA_Q8          102     /* 0.39782 */
#define HAMPEL_MAD_SCALE_X10000 14826   /* 1.4826: MAD -> desviación estándar (gaussiana) */
#define HAMPEL_THR_FRAC_BITS    8
#define HAMPEL_W_MAX            15
#define PCA_FRAC_BITS           14
#define SOS_FRAC_BITS           30
#define IIR_IN_SHIFT            8

#define RAW_BLOCK_BYTES         (2 * CSI_PP_RAW_ENTRIES)
#define STBC_FRAME_BYTES        (2 * RAW_BLOCK_BYTES)

/* beta * 1.4826 en Q8, redondeado */
#define HAMPEL_K_Q8 \
    ((CSI_PP_HAMPEL_BETA_X10 * HAMPEL_MAD_SCALE_X10000 * (1 << HAMPEL_THR_FRAC_BITS) + 50000) / 100000)

#define HAMPEL_W                CSI_PP_HAMPEL_W
#define HAMPEL_HALF             (HAMPEL_W / 2)

_Static_assert(HAMPEL_W % 2 == 1 && HAMPEL_W >= 3 && HAMPEL_W <= HAMPEL_W_MAX,
               "la ventana Hampel debe ser impar y estar en 3..15");

#if CSI_PP_USE_TOPK
#define PP_K                    CSI_PP_K_TOP
#define pp_idx                  csi_pp_idx_top
#else
#define PP_K                    CSI_PP_K_ALL
#define pp_idx                  csi_pp_idx_all
#endif

#if CSI_PP_AMP_VARIANT == CSI_PP_AMP_SQUARED
#define AMP_OUT_FRAC_BITS       0
#else
#define AMP_OUT_FRAC_BITS       AMP_FRAC_BITS
#endif

#if CSI_PP_USE_PCA
#if CSI_PP_USE_TOPK && CSI_PP_AMP_VARIANT == CSI_PP_AMP_SQUARED
#define pp_pca_w                csi_pp_pca_w_top_sq
#define pp_pca_mu               csi_pp_pca_mu_top_sq
#elif CSI_PP_USE_TOPK
#define pp_pca_w                csi_pp_pca_w_top_amp
#define pp_pca_mu               csi_pp_pca_mu_top_amp
#elif CSI_PP_AMP_VARIANT == CSI_PP_AMP_SQUARED
#define pp_pca_w                csi_pp_pca_w_all_sq
#define pp_pca_mu               csi_pp_pca_mu_all_sq
#else
#define pp_pca_w                csi_pp_pca_w_all_amp
#define pp_pca_mu               csi_pp_pca_mu_all_amp
#endif
#endif

#define PP_OUT                  CSI_PREPROC_OUT_CHANNELS
#define OUT_SCALE               (1.0f / (float)(1L << (AMP_OUT_FRAC_BITS + IIR_IN_SHIFT)))

typedef struct {
    int32_t x1, x2, y1, y2;
} biquad_state_t;

static struct {
    int32_t hist[PP_K][HAMPEL_W];   /* ventana circular por subportadora */
    uint8_t head;                   /* posición de la muestra más reciente */
    uint8_t filled;                 /* muestras válidas en la ventana (satura en W) */
    bool iir_primed;
    biquad_state_t iir[PP_OUT][CSI_PP_IIR_SECTIONS];
} s_pp;

static uint32_t s_outliers_total;

/* ------------------------------------------------------------------ entrada */

static const int8_t *select_block(const int8_t *raw, size_t len)
{
    if (len == RAW_BLOCK_BYTES) {
        return raw;
    }
    if (len == STBC_FRAME_BYTES) {
        return raw + CSI_PP_STBC_BLOCK * RAW_BLOCK_BYTES;
    }
    return NULL;
}

/* ------------------------------------------------------------------ amplitud */

#if CSI_PP_AMP_VARIANT == CSI_PP_AMP_EXACT
static uint32_t isqrt_round_u32(uint32_t v)
{
    uint32_t res = 0;
    uint32_t bit = 1UL << 30;

    while (bit > v) {
        bit >>= 2;
    }
    const uint32_t v0 = v;
    while (bit != 0) {
        if (v >= res + bit) {
            v -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    /* floor -> más cercano: (r + 0.5)^2 = r^2 + r + 0.25 */
    return (v0 - res * res > res) ? res + 1 : res;
}
#endif

static int32_t amplitude(int32_t im, int32_t re)
{
#if CSI_PP_AMP_VARIANT == CSI_PP_AMP_EXACT
    const uint32_t power = (uint32_t)(im * im + re * re);   /* <= 2 * 128^2 = 2^15 */
    return (int32_t)isqrt_round_u32(power << (2 * AMP_FRAC_BITS));
#elif CSI_PP_AMP_VARIANT == CSI_PP_AMP_APPROX
    const int32_t a = im < 0 ? -im : im;
    const int32_t b = re < 0 ? -re : re;
    const int32_t hi = a > b ? a : b;
    const int32_t lo = a > b ? b : a;
    return APPROX_ALPHA_Q8 * hi + APPROX_BETA_Q8 * lo;
#else
    return im * im + re * re;
#endif
}

static void compute_amplitudes(const int8_t *block, int32_t *amp)
{
    for (int k = 0; k < PP_K; k++) {
        const int8_t *iq = &block[2 * pp_idx[k]];          /* [Im, Re] */
        amp[k] = amplitude(iq[0], iq[1]);
    }
}

/* ------------------------------------------------------------------ Hampel */

static void insertion_sort(int32_t *v, int n)
{
    for (int i = 1; i < n; i++) {
        const int32_t x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) {
            v[j + 1] = v[j];
            j--;
        }
        v[j + 1] = x;
    }
}

/*
 * MAD sin segundo ordenamiento: las desviaciones |s[i] - med| a cada lado de la mediana ya
 * están ordenadas, basta mezclar los dos lados hasta llegar al elemento central.
 */
static int32_t mad_from_sorted(const int32_t *s, int n)
{
    const int mid = n / 2;
    const int32_t med = s[mid];
    int lo = mid - 1;
    int hi = mid + 1;
    int32_t dev = 0;

    for (int taken = 1; taken <= mid; taken++) {
        const int32_t d_lo = (lo >= 0) ? med - s[lo] : INT32_MAX;
        const int32_t d_hi = (hi < n) ? s[hi] - med : INT32_MAX;
        if (d_lo <= d_hi) {
            dev = d_lo;
            lo--;
        } else {
            dev = d_hi;
            hi++;
        }
    }
    return dev;
}

static int32_t hampel_channel(const int32_t *window, int32_t x)
{
    int32_t sorted[HAMPEL_W];

    memcpy(sorted, window, sizeof(sorted));
    insertion_sort(sorted, HAMPEL_W);
    const int32_t med = sorted[HAMPEL_HALF];
    const int32_t mad = mad_from_sorted(sorted, HAMPEL_W);
    const int32_t dev = x > med ? x - med : med - x;
    const bool outlier = ((int64_t)dev << HAMPEL_THR_FRAC_BITS) > (int64_t)HAMPEL_K_Q8 * mad;
    return outlier ? med : x;
}

static void hampel_store(const int32_t *amp)
{
    s_pp.head = (uint8_t)((s_pp.head + 1) % HAMPEL_W);
    for (int k = 0; k < PP_K; k++) {
        s_pp.hist[k][s_pp.head] = amp[k];
    }
    if (s_pp.filled < HAMPEL_W) {
        s_pp.filled++;
    }
}

static void hampel_filter(int32_t *clean)
{
    const int center = (s_pp.head + HAMPEL_W - HAMPEL_HALF) % HAMPEL_W;

    for (int k = 0; k < PP_K; k++) {
        const int32_t x = s_pp.hist[k][center];
        clean[k] = hampel_channel(s_pp.hist[k], x);
        s_outliers_total += (clean[k] != x);
    }
}

/* ------------------------------------------------------------------ PCA */

#if CSI_PP_USE_PCA
static void pca_project(const int32_t *x, int32_t *y)
{
    for (int c = 0; c < PP_OUT; c++) {
        int64_t acc = 0;
        for (int k = 0; k < PP_K; k++) {
            acc += (int64_t)pp_pca_w[k * PP_OUT + c] * (x[k] - pp_pca_mu[k]);
        }
        /* >> de un negativo: aritmético en GCC/Clang, igual que numpy */
        y[c] = (int32_t)((acc + (1 << (PCA_FRAC_BITS - 1))) >> PCA_FRAC_BITS);
    }
}
#endif

/* ------------------------------------------------------------------ Butterworth */

static int32_t biquad_step(biquad_state_t *st, const int32_t *c, int32_t x)
{
    const int64_t acc = (int64_t)c[0] * x + (int64_t)c[1] * st->x1 + (int64_t)c[2] * st->x2
                      - (int64_t)c[3] * st->y1 - (int64_t)c[4] * st->y2;
    const int32_t y = (int32_t)((acc + (1LL << (SOS_FRAC_BITS - 1))) >> SOS_FRAC_BITS);

    st->x2 = st->x1;
    st->x1 = x;
    st->y2 = st->y1;
    st->y1 = y;
    return y;
}

/* Cada sección tiene ganancia DC 1: arrancar en régimen permanente evita el transitorio inicial */
static void iir_prime(biquad_state_t *st, int32_t x)
{
    for (int s = 0; s < CSI_PP_IIR_SECTIONS; s++) {
        st[s] = (biquad_state_t){ .x1 = x, .x2 = x, .y1 = x, .y2 = x };
    }
}

static void iir_run(const int32_t *x, float *out)
{
    for (int c = 0; c < PP_OUT; c++) {
        int32_t v = x[c] * (1 << IIR_IN_SHIFT);
        if (!s_pp.iir_primed) {
            iir_prime(s_pp.iir[c], v);
        }
        for (int s = 0; s < CSI_PP_IIR_SECTIONS; s++) {
            v = biquad_step(&s_pp.iir[c][s], csi_pp_sos_q30[s], v);
        }
        out[c] = (float)v * OUT_SCALE;
    }
    s_pp.iir_primed = true;
}

/* ------------------------------------------------------------------ API */

void csi_preproc_init(void)
{
    memset(&s_pp, 0, sizeof(s_pp));
    s_pp.head = HAMPEL_W - 1;       /* la primera muestra va a la posición 0 */
}

int csi_preproc_push(const int8_t *raw, size_t len, float *out)
{
    if (raw == NULL || out == NULL) {
        return CSI_PREPROC_ERR_ARG;
    }
    const int8_t *block = select_block(raw, len);
    if (block == NULL) {
        return CSI_PREPROC_ERR_LEN;
    }

    int32_t amp[PP_K];
    compute_amplitudes(block, amp);
    hampel_store(amp);
    if (s_pp.filled < HAMPEL_W) {
        return CSI_PREPROC_FILLING;
    }

    int32_t clean[PP_K];
    hampel_filter(clean);
#if CSI_PP_USE_PCA
    int32_t proj[PP_OUT];
    pca_project(clean, proj);
    iir_run(proj, out);
#else
    iir_run(clean, out);
#endif
    return CSI_PREPROC_OK;
}

uint32_t csi_preproc_outliers_total(void)
{
    return s_outliers_total;
}
