/*
 * Clasificador vacío / ocupado sobre la salida del preprocesamiento (C puro, sin ESP-IDF).
 *
 *   salida limpia (N canales, 100/s) -> ventana circular de CSI_CLF_WINDOW muestras
 *   -> cada CSI_CLF_HOP muestras: características (std, rango, mad...) -> SVM lineal
 *   -> decisión cruda (puntuación > umbral) -> histéresis -> estado estable
 *
 * Parámetros del modelo en csi_model_params.h, generado por tools/export_model.py. Reproduce
 * tools/features.py (window_starts / window_features) y la histéresis simulada en Python.
 * Estado interno estático: una sola instancia, no reentrante.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "csi_model_params.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CSI_CLF_STATE_UNKNOWN   (-1)    /* todavía sin ninguna decisión válida */
#define CSI_CLF_STATE_EMPTY     0
#define CSI_CLF_STATE_OCCUPIED  1

typedef struct {
    uint32_t seq;                           /* seq de la última muestra de la ventana */
    bool valid;                             /* false: la ventana tenía tramas perdidas, no se decidió */
    float score;                            /* puntuación de la SVM (> umbral = ocupado) */
    uint8_t raw;                            /* decisión cruda de esta ventana: 0 vacío, 1 ocupado */
    int8_t state;                           /* estado tras la histéresis (CSI_CLF_STATE_*) */
    bool changed;                           /* el estado cambió con esta decisión */
    float features[CSI_CLF_N_FEATURES];     /* características de la ventana (sin normalizar) */
} csi_clf_result_t;

/* Vacía la ventana y olvida el estado (vuelve a CSI_CLF_STATE_UNKNOWN). */
void csi_clf_init(void);

/*
 * Añade una salida limpia (x[0..CSI_CLF_N_CHANNELS-1]) con el seq de su trama.
 * Devuelve true cuando se completa una ventana; entonces *res tiene la decisión.
 */
bool csi_clf_push(const float *x, uint32_t seq, csi_clf_result_t *res);

/* Estado actual (CSI_CLF_STATE_*). */
int8_t csi_clf_state(void);

const char *csi_clf_state_name(int8_t state);

#ifdef __cplusplus
}
#endif
