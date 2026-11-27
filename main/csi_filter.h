/*
 * Puente entre la captura CSI (main.c) y el preprocesamiento (components/csi_preproc).
 * Se usa en los modos de salida FILTERED_DEBUG y STATE_ONLY (menuconfig -> "CSI Router Config").
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Autotest opcional, reinicio del pipeline y línea CSI_PP_CFG inicial. */
void csi_filter_init(void);

/*
 * Procesa una trama ya copiada fuera del callback (se llama desde la tarea de la cola).
 * dropped: total de tramas descartadas por la cola, para las estadísticas.
 */
void csi_filter_handle(const int8_t *buf, uint16_t len, uint32_t seq, bool first_word_invalid,
                       uint32_t dropped);

/*
 * Punto de entrada del clasificador: recibe cada salida limpia (n canales) y el seq de su
 * trama. Con CONFIG_CSI_CLASSIFIER la pasa a components/csi_classifier (vacío / ocupado).
 */
void csi_filter_on_clean_sample(const float *clean, size_t n, uint32_t seq);
