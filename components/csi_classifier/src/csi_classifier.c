/*
 * Implementación del clasificador vacío / ocupado. Ver csi_classifier.h.
 *
 * Cálculo en doble precisión (el ESP32-C5 no tiene FPU, pero solo se hace 2 veces por segundo):
 * así las características coinciden con tools/features.py, que trabaja en float64.
 */
#define CSI_CLF_DEFINE_TABLES
#include "csi_classifier.h"

#include <math.h>
#include <string.h>

#if CSI_CLF_WINDOW < 2 || CSI_CLF_HOP < 1 || CSI_CLF_HOP > CSI_CLF_WINDOW
#error "ventana o salto del clasificador no válidos"
#endif

static float s_win[CSI_CLF_WINDOW][CSI_CLF_N_CHANNELS];   /* ventana circular */
static uint32_t s_seq[CSI_CLF_WINDOW];
static uint32_t s_count;                                   /* muestras desde csi_clf_init */
static int8_t s_state;
static uint32_t s_run_on;                                  /* decisiones 'ocupado' seguidas */
static uint32_t s_run_off;                                 /* decisiones 'vacío' seguidas */

void csi_clf_init(void)
{
    memset(s_win, 0, sizeof(s_win));
    memset(s_seq, 0, sizeof(s_seq));
    s_count = 0;
    s_state = CSI_CLF_STATE_UNKNOWN;
    s_run_on = 0;
    s_run_off = 0;
}

int8_t csi_clf_state(void)
{
    return s_state;
}

const char *csi_clf_state_name(int8_t state)
{
    switch (state) {
    case CSI_CLF_STATE_EMPTY:
        return "VACIO";
    case CSI_CLF_STATE_OCCUPIED:
        return "OCUPADO";
    default:
        return "INICIANDO";
    }
}

/* Índice en el buffer circular de la muestra i de la ventana (0 = la más antigua). */
static inline uint32_t win_index(uint32_t i)
{
    return (s_count - CSI_CLF_WINDOW + i) % CSI_CLF_WINDOW;
}

/* Igual que features.window_starts: como mucho CSI_CLF_MAX_MISSING tramas perdidas. */
static bool window_complete(void)
{
    const uint32_t span = s_seq[win_index(CSI_CLF_WINDOW - 1)] - s_seq[win_index(0)];   /* módulo 2^32 */
    return span <= (CSI_CLF_WINDOW - 1) + CSI_CLF_MAX_MISSING;
}

/* Igual que features.window_features: bloques [tipo][canal] en el orden de csi_model_params.h. */
static void compute_features(float *f)
{
    for (int c = 0; c < CSI_CLF_N_CHANNELS; c++) {
        double sum = 0.0, abs_diff = 0.0;
        float lo = s_win[win_index(0)][c], hi = lo;
        float prev = lo;
        for (uint32_t i = 0; i < CSI_CLF_WINDOW; i++) {
            const float v = s_win[win_index(i)][c];
            sum += v;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
            if (i > 0) {
                abs_diff += fabs((double)v - (double)prev);
            }
            prev = v;
        }
        const double mean = sum / CSI_CLF_WINDOW;
        double sq = 0.0;
        for (uint32_t i = 0; i < CSI_CLF_WINDOW; i++) {
            const double d = (double)s_win[win_index(i)][c] - mean;
            sq += d * d;
        }
#if CSI_CLF_FEAT_MEAN >= 0
        f[CSI_CLF_FEAT_MEAN * CSI_CLF_N_CHANNELS + c] = (float)mean;
#endif
#if CSI_CLF_FEAT_STD >= 0
        f[CSI_CLF_FEAT_STD * CSI_CLF_N_CHANNELS + c] = (float)sqrt(sq / CSI_CLF_WINDOW);
#endif
#if CSI_CLF_FEAT_RANGE >= 0
        f[CSI_CLF_FEAT_RANGE * CSI_CLF_N_CHANNELS + c] = (float)((double)hi - (double)lo);
#endif
#if CSI_CLF_FEAT_MAD >= 0
        f[CSI_CLF_FEAT_MAD * CSI_CLF_N_CHANNELS + c] = (float)(abs_diff / (CSI_CLF_WINDOW - 1));
#endif
    }
}

static float svm_score(const float *f)
{
    double acc = csi_clf_bias;
    for (int i = 0; i < CSI_CLF_N_FEATURES; i++) {
        acc += (double)csi_clf_weight[i] * (((double)f[i] - csi_clf_mean[i]) * csi_clf_inv_scale[i]);
    }
    return (float)acc;
}

/* Histéresis: la primera decisión fija el estado; después hacen falta decisiones seguidas. */
static bool update_state(uint8_t raw)
{
    const int8_t before = s_state;
    s_run_on = raw ? s_run_on + 1 : 0;
    s_run_off = raw ? 0 : s_run_off + 1;
    if (s_state == CSI_CLF_STATE_UNKNOWN) {
        s_state = raw ? CSI_CLF_STATE_OCCUPIED : CSI_CLF_STATE_EMPTY;
    } else if (s_state == CSI_CLF_STATE_EMPTY && s_run_on >= CSI_CLF_ENTER_DECISIONS) {
        s_state = CSI_CLF_STATE_OCCUPIED;
    } else if (s_state == CSI_CLF_STATE_OCCUPIED && s_run_off >= CSI_CLF_EXIT_DECISIONS) {
        s_state = CSI_CLF_STATE_EMPTY;
    }
    return s_state != before;
}

bool csi_clf_push(const float *x, uint32_t seq, csi_clf_result_t *res)
{
    const uint32_t slot = s_count % CSI_CLF_WINDOW;
    memcpy(s_win[slot], x, sizeof(s_win[slot]));
    s_seq[slot] = seq;
    s_count++;

    /* Ventanas en las muestras 0, HOP, 2*HOP... como features.window_starts */
    if (s_count < CSI_CLF_WINDOW || (s_count - CSI_CLF_WINDOW) % CSI_CLF_HOP != 0) {
        return false;
    }
    if (s_count >= 0x80000000u) {
        /* ~248 días seguidos: se recoloca el contador conservando la alineación de la ventana */
        s_count = CSI_CLF_WINDOW * CSI_CLF_HOP + (s_count % (CSI_CLF_WINDOW * CSI_CLF_HOP));
    }

    res->seq = seq;
    res->valid = window_complete();
    res->changed = false;
    if (!res->valid) {
        res->score = 0.0f;
        res->raw = 0;
        res->state = s_state;
        memset(res->features, 0, sizeof(res->features));
        return true;            /* se informa, pero no cuenta para la histéresis */
    }
    compute_features(res->features);
    res->score = svm_score(res->features);
    res->raw = res->score > CSI_CLF_THRESHOLD;
    res->changed = update_state(res->raw);
    res->state = s_state;
    return true;
}
