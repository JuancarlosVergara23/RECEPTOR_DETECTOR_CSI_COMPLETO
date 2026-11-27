/* Generado por tools/export_model.py -- no editar a mano. */
/* Modelo: svm_lineal_dyn_w200_tune.pkl (svm_lineal, características dyn, C = 1) */
/* Entrenado con 40 sesiones; exactitud balanceada en validación 0.954, test 0.959 */
#pragma once

/* Señal de entrada: salida del preprocesamiento con esta configuración (se comprueba al compilar) */
#define CSI_CLF_PP_HAMPEL_W         11
#define CSI_CLF_PP_HAMPEL_BETA_X10  30
#define CSI_CLF_PP_AMP_VARIANT      0
#define CSI_CLF_PP_USE_TOPK         0
#define CSI_CLF_PP_USE_PCA          1

#define CSI_CLF_N_CHANNELS          8
#define CSI_CLF_WINDOW              200     /* muestras por ventana (2 s) */
#define CSI_CLF_HOP                 50      /* una decisión cada 0.5 s */
#define CSI_CLF_MAX_MISSING         5       /* tramas perdidas toleradas por ventana */

/* Características: bloques de N_CHANNELS valores, en este orden (-1 = no se usa) */
#define CSI_CLF_FEAT_MEAN           -1
#define CSI_CLF_FEAT_STD            0
#define CSI_CLF_FEAT_RANGE          1
#define CSI_CLF_FEAT_MAD            2
#define CSI_CLF_N_FEATURES          24

/* Decisión: puntuación = bias + sum(weight * (x - mean) * inv_scale); ocupado si > umbral */
#define CSI_CLF_THRESHOLD           0.0f
#define CSI_CLF_ENTER_DECISIONS     6      /* 3 s seguidos de 'ocupado' -> OCUPADO */
#define CSI_CLF_EXIT_DECISIONS      10     /* 5 s seguidos de 'vacío' -> VACÍO */

/* Las tablas solo se definen en csi_classifier.c */
#ifdef CSI_CLF_DEFINE_TABLES

static const float csi_clf_bias = 3.03487754f;

static const float csi_clf_mean[CSI_CLF_N_FEATURES] = {
    3.31314468f, 1.19436455f, 1.10037053f, 0.829327166f,
    0.405358404f, 0.62521708f, 0.479652405f, 0.401367813f,
    15.2800102f, 5.76400995f, 5.3091383f, 4.10798931f,
    2.05376387f, 3.08882642f, 2.37843466f, 1.99524248f,
    0.489710957f, 0.186190113f, 0.247021794f, 0.241640836f,
    0.0827269182f, 0.182462439f, 0.139991298f, 0.117550865f
};

static const float csi_clf_inv_scale[CSI_CLF_N_FEATURES] = {
    0.187460467f, 0.485432953f, 1.13412023f, 9.98833847f,
    1.74879694f, 13.3301258f, 16.5583801f, 18.0829067f,
    0.0387498923f, 0.0924353451f, 0.221322313f, 1.55644453f,
    0.298486143f, 2.06393123f, 2.44879842f, 2.56461239f,
    1.10204017f, 3.26966882f, 6.02980089f, 31.4622746f,
    11.7736788f, 41.1592293f, 53.9561653f, 58.3703156f
};

static const float csi_clf_weight[CSI_CLF_N_FEATURES] = {
    7.1045599f, 3.58875895f, 1.17430091f, -0.0944878086f,
    1.79895341f, -0.0738825575f, -0.148015693f, -0.163820758f,
    -0.405462831f, 0.740693569f, 0.849931777f, -0.0174824242f,
    -0.536115766f, 0.0617833696f, 0.0182669517f, 0.0874931216f,
    -0.836912572f, -4.19097233f, -1.26978207f, 0.0245985985f,
    -1.20411205f, -0.0780704096f, 0.0518820286f, -0.0100898221f
};

#endif /* CSI_CLF_DEFINE_TABLES */
