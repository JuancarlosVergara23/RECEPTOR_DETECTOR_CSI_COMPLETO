/*
 * Puente captura -> preprocesamiento: pasa cada trama por csi_preproc_push (Hampel +
 * Butterworth), entrega la salida limpia y mide el costo (ciclos, % CPU, outliers, pérdidas,
 * heap y stack) con un resumen cada CONFIG_CSI_STATS_PERIOD_S segundos.
 *
 * FILTERED_DEBUG: tras cada línea CSI_DATA imprime "CSI_FILT,<n>,<seq>,<hex>..." (float32 en
 * hex, sin pérdida) y cada CONFIG_CSI_FILTER_SEGMENT_OUTPUTS salidas reinicia el pipeline con
 * una línea CSI_PP_CFG, para que tools/compare_fw_vs_ref.py pueda validar cualquier tramo.
 *
 * Clasificador (CONFIG_CSI_CLASSIFIER): cada salida limpia entra en components/csi_classifier;
 * cada 0,5 s hay una decisión. FILTERED_DEBUG la imprime completa en hex
 * ("CSI_CLF,<n>,<seq>,<valida>,<cruda>,<estado>,<puntuación>,<características>...") para
 * verificarla contra Python; STATE_ONLY imprime "CLF,<seq>,<puntuación>,<cruda>,<estado>".
 * Los cambios de estado siempre se anuncian con un log "ESTADO: ...".
 */
#include "csi_filter.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "esp_cpu.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "csi_preproc.h"
#include "csi_preproc_selftest.h"
#include "oled_display.h"

#ifdef CONFIG_CSI_CLASSIFIER
#include "csi_classifier.h"

/* El modelo se entrenó sobre una señal concreta: el preprocesamiento debe ser el mismo */
_Static_assert(CSI_PREPROC_OUT_CHANNELS == CSI_CLF_N_CHANNELS,
               "el clasificador espera otro número de canales (¿PCA desactivada?)");
_Static_assert(CSI_PP_HAMPEL_W == CSI_CLF_PP_HAMPEL_W && CSI_PP_HAMPEL_BETA_X10 == CSI_CLF_PP_HAMPEL_BETA_X10,
               "Hampel distinto al usado para entrenar el clasificador");
_Static_assert(CSI_PP_AMP_VARIANT == CSI_CLF_PP_AMP_VARIANT && CSI_PP_USE_TOPK == CSI_CLF_PP_USE_TOPK &&
               CSI_PP_USE_PCA == CSI_CLF_PP_USE_PCA,
               "amplitud, top-k o PCA distintos a los usados para entrenar el clasificador");
#endif

static const char *TAG = "csi_filter";

#define US_PER_S            1000000LL

/* En modo RAW el Kconfig no define el periodo (este archivo se compila igual, sin usarse) */
#ifdef CONFIG_CSI_STATS_PERIOD_S
#define STATS_PERIOD_S      CONFIG_CSI_STATS_PERIOD_S
#else
#define STATS_PERIOD_S      10
#endif
#define HEX_CHARS_PER_VALUE 9           /* ",%08x" */
#define FILT_LINE_MAX       (48 + CSI_PREPROC_OUT_CHANNELS * HEX_CHARS_PER_VALUE)

typedef struct {
    uint32_t frames;            /* tramas recibidas en el periodo */
    uint32_t rejected;          /* longitud no soportada o first_word_invalid */
    uint32_t outputs;
    uint64_t cycles_sum;
    uint32_t cycles_max;
    uint32_t outliers_start;
    uint32_t dropped_start;
    int64_t t_start_us;
    uint32_t clf_decisions;     /* ventanas completadas en el periodo */
    uint32_t clf_invalid;       /* ventanas con tramas perdidas (sin decisión) */
    uint32_t clf_occupied;      /* decisiones crudas 'ocupado' */
    uint64_t clf_cycles_sum;
    uint32_t clf_cycles_max;
} filter_stats_t;

static filter_stats_t s_stats;
static float s_out[CSI_PREPROC_OUT_CHANNELS];
static uint32_t s_seq_ring[CSI_PP_HAMPEL_W];    /* seq de las últimas W tramas aceptadas */
static uint32_t s_accepted;                     /* tramas aceptadas desde el último reinicio */
static uint32_t s_segment_outputs;

/* ------------------------------------------------------------------ autotest */

static void run_selftest(void)
{
#if CSI_PP_SELFTEST
    csi_preproc_selftest_result_t res;
    const int64_t t0 = esp_timer_get_time();
    const bool ok = csi_preproc_selftest_run(&res);
    ESP_LOGI(TAG, "SELFTEST %s: salidas %" PRIu32 "/%" PRIu32 ", rechazadas %" PRIu32 "/%" PRIu32
             ", fuera de tolerancia %" PRIu32 ", error abs max %.3e, rel max %.3e (%lld ms)",
             ok ? "OK" : "FALLA", res.outputs, res.expected, res.rejected, res.invalid_expected,
             res.mismatches, (double)res.max_abs_err, (double)res.max_rel_err,
             (esp_timer_get_time() - t0) / 1000);
#endif
}

/* ------------------------------------------------------------------ pipeline */

static void print_config_line(void)
{
#ifdef CONFIG_CSI_OUTPUT_FILTERED_DEBUG
    printf("CSI_PP_CFG,%d,%d,%d,%d,%d,%d\n", CSI_PP_HAMPEL_W, CSI_PP_HAMPEL_BETA_X10,
           CSI_PP_AMP_VARIANT, CSI_PP_USE_TOPK, CSI_PP_USE_PCA, CSI_PREPROC_OUT_CHANNELS);
#endif
}

static void restart_pipeline(void)
{
    print_config_line();
    csi_preproc_init();
#ifdef CONFIG_CSI_CLASSIFIER
    csi_clf_init();             /* en FILTERED_DEBUG cada segmento se verifica desde cero */
#endif
    s_accepted = 0;
    s_segment_outputs = 0;
}

#ifdef CONFIG_CSI_OUTPUT_FILTERED_DEBUG
static void print_filtered(uint32_t n, uint32_t seq)
{
    static char line[FILT_LINE_MAX];
    int len = snprintf(line, sizeof(line), "CSI_FILT,%" PRIu32 ",%" PRIu32, n, seq);

    for (int c = 0; c < CSI_PREPROC_OUT_CHANNELS; c++) {
        uint32_t bits;
        memcpy(&bits, &s_out[c], sizeof(bits));
        len += snprintf(line + len, sizeof(line) - len, ",%08" PRIx32, bits);
    }
    line[len++] = '\n';
    fwrite(line, 1, len, stdout);
}
#endif

/* seq de la trama central (la que corresponde a la salida actual) */
static uint32_t center_seq(void)
{
    return s_seq_ring[(s_accepted - 1 - CSI_PREPROC_DELAY_FRAMES) % CSI_PP_HAMPEL_W];
}

static void deliver_output(void)
{
    const uint32_t seq = center_seq();

#ifdef CONFIG_CSI_OUTPUT_FILTERED_DEBUG
    print_filtered(s_segment_outputs, seq);
#endif
    csi_filter_on_clean_sample(s_out, CSI_PREPROC_OUT_CHANNELS, seq);
    s_stats.outputs++;
    s_segment_outputs++;

#ifdef CONFIG_CSI_OUTPUT_FILTERED_DEBUG
    /* Reinicio al cerrar el segmento: la próxima CSI_DATA ya pertenece al segmento nuevo */
    if (s_segment_outputs >= CONFIG_CSI_FILTER_SEGMENT_OUTPUTS) {
        restart_pipeline();
    }
#endif
}

/* ------------------------------------------------------------------ estadísticas */

static void stats_reset(uint32_t dropped)
{
    memset(&s_stats, 0, sizeof(s_stats));
    s_stats.outliers_start = csi_preproc_outliers_total();
    s_stats.dropped_start = dropped;
    s_stats.t_start_us = esp_timer_get_time();
}

static void stats_report(uint32_t dropped)
{
    const int64_t elapsed_us = esp_timer_get_time() - s_stats.t_start_us;
    const double seconds = (double)elapsed_us / US_PER_S;
    const uint32_t outliers = csi_preproc_outliers_total() - s_stats.outliers_start;
    const uint32_t samples = s_stats.outputs * CSI_PREPROC_IN_CHANNELS;
    const uint32_t cycles_mean = s_stats.frames ? (uint32_t)(s_stats.cycles_sum / s_stats.frames) : 0;
    const double cpu_pct = 100.0 * (double)s_stats.cycles_sum /
                           ((double)elapsed_us * CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);

    ESP_LOGI(TAG, "STATS %.1f s | tramas %" PRIu32 " (%.1f/s), rechazadas %" PRIu32
             " | push media %" PRIu32 " ciclos (%.1f us), max %" PRIu32 " | CPU %.2f %%",
             seconds, s_stats.frames, s_stats.frames / seconds, s_stats.rejected, cycles_mean,
             (double)cycles_mean / CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, s_stats.cycles_max, cpu_pct);
    ESP_LOGI(TAG, "STATS outliers Hampel %" PRIu32 "/%" PRIu32 " (%.2f %%) | descartes cola %" PRIu32
             " | heap min libre %" PRIu32 " B | stack libre min %u B | cfg w=%d beta=%d.%d amp=%d K=%d pca=%d",
             outliers, samples, samples ? 100.0 * outliers / samples : 0.0, dropped - s_stats.dropped_start,
             esp_get_minimum_free_heap_size(), (unsigned)uxTaskGetStackHighWaterMark(NULL),
             CSI_PP_HAMPEL_W, CSI_PP_HAMPEL_BETA_X10 / 10, CSI_PP_HAMPEL_BETA_X10 % 10,
             CSI_PP_AMP_VARIANT, CSI_PREPROC_IN_CHANNELS, CSI_PP_USE_PCA);
#ifdef CONFIG_CSI_CLASSIFIER
    const uint32_t valid = s_stats.clf_decisions - s_stats.clf_invalid;
    const uint32_t clf_mean = s_stats.clf_decisions ? (uint32_t)(s_stats.clf_cycles_sum / s_stats.clf_decisions) : 0;
    ESP_LOGI(TAG, "STATS clasificador: estado %s | decisiones %" PRIu32 " (%" PRIu32 " sin decidir por pérdidas), "
             "ocupado %" PRIu32 "/%" PRIu32 " | decisión media %" PRIu32 " ciclos (%.1f us), max %" PRIu32,
             csi_clf_state_name(csi_clf_state()), s_stats.clf_decisions, s_stats.clf_invalid,
             s_stats.clf_occupied, valid, clf_mean, (double)clf_mean / CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
             s_stats.clf_cycles_max);
#endif
}

static void stats_tick(uint32_t dropped)
{
    if (esp_timer_get_time() - s_stats.t_start_us >= (int64_t)STATS_PERIOD_S * US_PER_S) {
        stats_report(dropped);
        stats_reset(dropped);
    }
}

/* ------------------------------------------------------------------ API */

void csi_filter_init(void)
{
    run_selftest();
    restart_pipeline();
    stats_reset(0);
    ESP_LOGI(TAG, "Preprocesamiento activo: K=%d -> %d canales, Hampel w=%d (retardo %d tramas), "
             "Butterworth orden %d fc=%g Hz @ fs=%g Hz", CSI_PREPROC_IN_CHANNELS, CSI_PREPROC_OUT_CHANNELS,
             CSI_PP_HAMPEL_W, CSI_PREPROC_DELAY_FRAMES, CSI_PP_IIR_ORDER, (double)CSI_PP_FC_HZ,
             (double)CSI_PP_FS_HZ);
#ifdef CONFIG_CSI_CLASSIFIER
    ESP_LOGI(TAG, "Clasificador activo: SVM lineal, %d características, ventana %d muestras, decisión cada %d, "
             "umbral %.3f, ocupado tras %d decisiones seguidas, vacío tras %d", CSI_CLF_N_FEATURES,
             CSI_CLF_WINDOW, CSI_CLF_HOP, (double)CSI_CLF_THRESHOLD, CSI_CLF_ENTER_DECISIONS,
             CSI_CLF_EXIT_DECISIONS);
#endif
}

void csi_filter_handle(const int8_t *buf, uint16_t len, uint32_t seq, bool first_word_invalid,
                       uint32_t dropped)
{
    s_stats.frames++;
    if (first_word_invalid) {
        s_stats.rejected++;     /* los 4 primeros bytes son basura de HW: no se filtran */
        stats_tick(dropped);
        return;
    }

    const uint32_t c0 = esp_cpu_get_cycle_count();
    const int rc = csi_preproc_push(buf, len, s_out);
    const uint32_t cycles = esp_cpu_get_cycle_count() - c0;

    s_stats.cycles_sum += cycles;
    if (cycles > s_stats.cycles_max) {
        s_stats.cycles_max = cycles;
    }

    if (rc == CSI_PREPROC_ERR_LEN || rc == CSI_PREPROC_ERR_ARG) {
        s_stats.rejected++;
    } else {
        s_seq_ring[s_accepted % CSI_PP_HAMPEL_W] = seq;
        s_accepted++;
        if (rc == CSI_PREPROC_OK) {
            deliver_output();
        }
    }
    stats_tick(dropped);
}

/* ------------------------------------------------------------------ clasificador */

#ifdef CONFIG_CSI_CLASSIFIER

#ifdef CONFIG_CSI_OUTPUT_FILTERED_DEBUG
#define CLF_LINE_MAX    (64 + (1 + CSI_CLF_N_FEATURES) * HEX_CHARS_PER_VALUE)

static uint32_t float_bits(float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

/* Decisión completa en hex: tools/compare_fw_vs_ref.py la recalcula y compara */
static void print_decision_debug(const csi_clf_result_t *r, uint32_t n)
{
    static char line[CLF_LINE_MAX];
    int len = snprintf(line, sizeof(line), "CSI_CLF,%" PRIu32 ",%" PRIu32 ",%d,%u,%d,%08" PRIx32,
                       n, r->seq, r->valid, r->raw, r->state, float_bits(r->score));
    for (int i = 0; i < CSI_CLF_N_FEATURES; i++) {
        len += snprintf(line + len, sizeof(line) - len, ",%08" PRIx32, float_bits(r->features[i]));
    }
    line[len++] = '\n';
    fwrite(line, 1, len, stdout);
}
#endif

static void handle_decision(const csi_clf_result_t *r)
{
    s_stats.clf_decisions++;
    if (!r->valid) {
        s_stats.clf_invalid++;
    } else if (r->raw) {
        s_stats.clf_occupied++;
    }

#if defined(CONFIG_CSI_OUTPUT_FILTERED_DEBUG)
    print_decision_debug(r, s_segment_outputs);
#elif defined(CONFIG_CSI_CLF_PRINT_DECISIONS)
    if (r->valid) {
        printf("CLF,%" PRIu32 ",%.3f,%u,%s\n", r->seq, (double)r->score, r->raw, csi_clf_state_name(r->state));
    } else {
        printf("CLF,%" PRIu32 ",,,%s (ventana con pérdidas)\n", r->seq, csi_clf_state_name(r->state));
    }
#endif

    oled_display_set_room(r->state, r->valid, r->score);

    if (r->changed) {
        ESP_LOGI(TAG, "ESTADO: %s (puntuación %.2f)", csi_clf_state_name(r->state), (double)r->score);
    }
}

#endif /* CONFIG_CSI_CLASSIFIER */

void csi_filter_on_clean_sample(const float *clean, size_t n, uint32_t seq)
{
#ifdef CONFIG_CSI_CLASSIFIER
    static csi_clf_result_t res;    /* estático: no ocupa pila de la tarea */

    if (n != CSI_CLF_N_CHANNELS) {
        return;
    }
    const uint32_t c0 = esp_cpu_get_cycle_count();
    const bool decided = csi_clf_push(clean, seq, &res);
    const uint32_t cycles = esp_cpu_get_cycle_count() - c0;
    if (decided) {
        s_stats.clf_cycles_sum += cycles;
        if (cycles > s_stats.clf_cycles_max) {
            s_stats.clf_cycles_max = cycles;
        }
        handle_decision(&res);
    }
#else
    (void)clean;
    (void)n;
    (void)seq;
#endif
}
