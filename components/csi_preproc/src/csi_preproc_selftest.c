#include "csi_preproc_selftest.h"

#if CSI_PP_SELFTEST

#include <string.h>

#include "csi_preproc.h"
#include "csi_preproc_golden.h"

#define GOLDEN_MSG "golden generado con otra configuracion: python tools/gen_golden.py con los mismos valores del Kconfig"

_Static_assert(CSI_PP_GOLDEN_W == CSI_PP_HAMPEL_W, GOLDEN_MSG);
_Static_assert(CSI_PP_GOLDEN_BETA_X10 == CSI_PP_HAMPEL_BETA_X10, GOLDEN_MSG);
_Static_assert(CSI_PP_GOLDEN_AMP == CSI_PP_AMP_VARIANT, GOLDEN_MSG);
_Static_assert(CSI_PP_GOLDEN_TOPK == CSI_PP_USE_TOPK, GOLDEN_MSG);
_Static_assert(CSI_PP_GOLDEN_PCA == CSI_PP_USE_PCA, GOLDEN_MSG);
_Static_assert(CSI_PP_GOLDEN_STBC_BLOCK == CSI_PP_STBC_BLOCK, "golden y csi_preproc_params.h no coinciden");
_Static_assert(CSI_PP_GOLDEN_CHANNELS == CSI_PREPROC_OUT_CHANNELS, "golden y csi_preproc_params.h no coinciden");

#define REL_ERR_FLOOR   1e-12f      /* evita dividir por cero si la referencia vale 0 */

static float abs_f(float x)
{
    return x < 0.0f ? -x : x;
}

static void compare_output(const float *out, const float *expected, csi_preproc_selftest_result_t *res)
{
    for (int c = 0; c < CSI_PREPROC_OUT_CHANNELS; c++) {
        const float err = abs_f(out[c] - expected[c]);
        const float ref = abs_f(expected[c]);
        const float rel = err / (ref > REL_ERR_FLOOR ? ref : REL_ERR_FLOOR);
        if (err > res->max_abs_err) {
            res->max_abs_err = err;
        }
        if (rel > res->max_rel_err) {
            res->max_rel_err = rel;
        }
        if (rel > CSI_PREPROC_SELFTEST_REL_TOL) {
            res->mismatches++;
        }
    }
}

bool csi_preproc_selftest_run(csi_preproc_selftest_result_t *res)
{
    static float out[CSI_PREPROC_OUT_CHANNELS];
    const int8_t *raw = csi_pp_golden_raw;

    memset(res, 0, sizeof(*res));
    res->expected = CSI_PP_GOLDEN_OUTPUTS;
    res->invalid_expected = CSI_PP_GOLDEN_INVALID;
    csi_preproc_init();

    for (uint32_t i = 0; i < CSI_PP_GOLDEN_FRAMES; i++) {
        const int rc = csi_preproc_push(raw, csi_pp_golden_len[i], out);
        raw += csi_pp_golden_len[i];
        if (rc == CSI_PREPROC_ERR_LEN) {
            res->rejected++;
        } else if (rc == CSI_PREPROC_OK) {
            if (res->outputs < CSI_PP_GOLDEN_OUTPUTS) {
                compare_output(out, &csi_pp_golden_out[res->outputs * CSI_PP_GOLDEN_CHANNELS], res);
            }
            res->outputs++;
        }
    }

    csi_preproc_init();
    res->passed = res->outputs == res->expected && res->rejected == res->invalid_expected &&
                  res->mismatches == 0;
    return res->passed;
}

#endif /* CSI_PP_SELFTEST */
