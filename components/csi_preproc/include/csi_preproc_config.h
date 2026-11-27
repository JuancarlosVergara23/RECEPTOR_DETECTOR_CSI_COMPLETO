/*
 * Configuración en compilación del preprocesamiento. Dentro de ESP-IDF sale del Kconfig
 * (menuconfig -> "CSI preprocesamiento"); fuera de ESP-IDF (pruebas en PC) se pueden pasar
 * con -D o se usan los valores por defecto.
 */
#pragma once

#if defined(ESP_PLATFORM)
#include "sdkconfig.h"
#endif

#define CSI_PP_AMP_EXACT        0
#define CSI_PP_AMP_APPROX       1
#define CSI_PP_AMP_SQUARED      2

#ifndef CSI_PP_HAMPEL_W
#ifdef CONFIG_CSI_PREPROC_HAMPEL_W
#define CSI_PP_HAMPEL_W         CONFIG_CSI_PREPROC_HAMPEL_W
#else
#define CSI_PP_HAMPEL_W         11
#endif
#endif

#ifndef CSI_PP_HAMPEL_BETA_X10
#ifdef CONFIG_CSI_PREPROC_HAMPEL_BETA_X10
#define CSI_PP_HAMPEL_BETA_X10  CONFIG_CSI_PREPROC_HAMPEL_BETA_X10
#else
#define CSI_PP_HAMPEL_BETA_X10  30
#endif
#endif

#ifndef CSI_PP_AMP_VARIANT
#if defined(CONFIG_CSI_PREPROC_AMP_APPROX)
#define CSI_PP_AMP_VARIANT      CSI_PP_AMP_APPROX
#elif defined(CONFIG_CSI_PREPROC_AMP_SQUARED)
#define CSI_PP_AMP_VARIANT      CSI_PP_AMP_SQUARED
#else
#define CSI_PP_AMP_VARIANT      CSI_PP_AMP_EXACT
#endif
#endif

#ifndef CSI_PP_USE_TOPK
#ifdef CONFIG_CSI_PREPROC_TOPK
#define CSI_PP_USE_TOPK         1
#else
#define CSI_PP_USE_TOPK         0
#endif
#endif

#ifndef CSI_PP_USE_PCA
#ifdef CONFIG_CSI_PREPROC_PCA
#define CSI_PP_USE_PCA          1
#else
#define CSI_PP_USE_PCA          0
#endif
#endif

#ifndef CSI_PP_SELFTEST
#ifdef CONFIG_CSI_PREPROC_SELFTEST
#define CSI_PP_SELFTEST         1
#else
#define CSI_PP_SELFTEST         0
#endif
#endif
