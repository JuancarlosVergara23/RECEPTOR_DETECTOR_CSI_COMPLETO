/*
 * Preprocesamiento de CSI en el ESP32-C5 (C puro, sin dependencias de ESP-IDF).
 *
 *   trama int8 [Im,Re,...] -> subportadoras seleccionadas -> amplitud (punto fijo)
 *   -> Hampel por subportadora -> (PCA opcional) -> Butterworth pasa-bajos en SOS
 *
 * Parámetros fijos (índices, PCA, coeficientes) en csi_preproc_params.h, generado por
 * tools/gen_preproc_params.py. Opciones (ventana, umbral, variante de amplitud...) en
 * csi_preproc_config.h / Kconfig. Estado interno estático: una sola instancia, no reentrante.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "csi_preproc_config.h"
#include "csi_preproc_params.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CSI_PREPROC_OK          0    /* hay salida en out */
#define CSI_PREPROC_FILLING     1    /* la ventana Hampel aún se está llenando */
#define CSI_PREPROC_ERR_LEN     (-1) /* longitud de trama no soportada (se ignora) */
#define CSI_PREPROC_ERR_ARG     (-2)

#if CSI_PP_USE_PCA
#define CSI_PREPROC_OUT_CHANNELS    CSI_PP_PCA_COMPONENTS
#elif CSI_PP_USE_TOPK
#define CSI_PREPROC_OUT_CHANNELS    CSI_PP_K_TOP
#else
#define CSI_PREPROC_OUT_CHANNELS    CSI_PP_K_ALL
#endif

/* Subportadoras que entran al Hampel (antes de la PCA) */
#if CSI_PP_USE_TOPK
#define CSI_PREPROC_IN_CHANNELS     CSI_PP_K_TOP
#else
#define CSI_PREPROC_IN_CHANNELS     CSI_PP_K_ALL
#endif

/* Retardo de la salida respecto a la última trama empujada (Hampel centrado) */
#define CSI_PREPROC_DELAY_FRAMES    (CSI_PP_HAMPEL_W / 2)

/* Reinicia ventanas y estado de los filtros. */
void csi_preproc_init(void);

/*
 * Procesa una trama cruda (buf/len del callback CSI; 114 o 228 bytes en HT20).
 * Si devuelve CSI_PREPROC_OK, out[0..CSI_PREPROC_OUT_CHANNELS-1] contiene la salida limpia
 * de la trama empujada CSI_PREPROC_DELAY_FRAMES llamadas antes.
 */
int csi_preproc_push(const int8_t *raw, size_t len, float *out);

/* Muestras reemplazadas por el Hampel desde el arranque (no se reinicia con csi_preproc_init). */
uint32_t csi_preproc_outliers_total(void);

#ifdef __cplusplus
}
#endif
