/*
 * Autotest del pipeline con el golden vector de tools/gen_golden.py
 * (solo se compila con CONFIG_CSI_PREPROC_SELFTEST).
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "csi_preproc_config.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CSI_PREPROC_SELFTEST_REL_TOL    1e-4f

typedef struct {
    uint32_t outputs;       /* salidas producidas */
    uint32_t expected;      /* salidas en el golden */
    uint32_t rejected;      /* tramas rechazadas por longitud (esperadas: invalid_expected) */
    uint32_t invalid_expected;
    uint32_t mismatches;    /* valores fuera de tolerancia */
    float max_abs_err;
    float max_rel_err;
    bool passed;
} csi_preproc_selftest_result_t;

#if CSI_PP_SELFTEST
/* Pasa el golden vector por el pipeline y deja el estado reiniciado al terminar. */
bool csi_preproc_selftest_run(csi_preproc_selftest_result_t *res);
#endif

#ifdef __cplusplus
}
#endif
