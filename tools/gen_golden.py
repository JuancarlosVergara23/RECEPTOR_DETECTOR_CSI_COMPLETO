"""
Genera el golden vector del autotest del firmware (CONFIG_CSI_PREPROC_SELFTEST): tramas int8
crudas (mezcla de 114 y 228 bytes y dos tramas de longitud inválida) y la salida
esperada de la referencia en punto fijo (preproc_ref.run_fixed).

La configuración (w, beta, amplitud, canales, PCA) queda en el header y el firmware la
verifica en compilación: si cambias el Kconfig, regenera el golden con los mismos valores.

Uso:
    python tools/gen_golden.py --registro datos/registro_sesiones.csv [--w 11] [--amp exact] [--pca]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from preproc_ref import (AMP_VARIANTS, CHANSETS, CLASSES, Config, Frame, load_frames, load_params,
                         load_session, read_registry, run_fixed)

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "components" / "csi_preproc" / "src" / "csi_preproc_golden.h"
DEFAULT_SOURCES = ["datos/5g_noplot.csv", "datos/5g_vacio_01.csv"]
INVALID_LEN = 106            # longitud de 11a/g (L-LTF): el pipeline debe rechazarla


def registry_sources(path: str) -> list[list[Frame]]:
    """Primera sesión útil de cada clase del registro, ya recortada."""
    sessions = read_registry(path)
    firsts = [next(s for s in sessions if s.clase == c) for c in CLASSES if any(s.clase == c for s in sessions)]
    return [load_session(s) for s in firsts]


def pick_frames(sources: list[list[Frame]], per_source: int) -> list[Frame]:
    frames: list[Frame] = []
    for source in sources:
        frames += source[:per_source]
    for pos in (len(frames) // 6, len(frames) // 2):
        frames.insert(pos, Frame(-1, frames[pos].raw[:INVALID_LEN].copy()))
    return frames


def int_rows(values: np.ndarray, per_line: int = 24) -> str:
    v = values.tolist()
    return ",\n    ".join(", ".join(str(x) for x in v[i:i + per_line]) for i in range(0, len(v), per_line))


def c_float(x: float) -> str:
    """Literal float de C que reconstruye exactamente el float32 (9 dígitos significativos)."""
    s = f"{x:.9g}"
    return (s if any(ch in s for ch in ".e") else s + ".0") + "f"


def float_rows(values: np.ndarray, per_line: int = 8) -> str:
    v = [c_float(x) for x in values.astype(np.float32).tolist()]
    return ",\n    ".join(", ".join(v[i:i + per_line]) for i in range(0, len(v), per_line))


def write_header(frames: list[Frame], out: np.ndarray, cfg: Config, params: dict) -> None:
    lens = np.array([len(f.raw) for f in frames])
    raw = np.concatenate([f.raw for f in frames]).astype(int)
    text = f"""/* Generado por tools/gen_golden.py -- no editar a mano. */
#pragma once

#include <stdint.h>

#define CSI_PP_GOLDEN_W             {cfg.w}
#define CSI_PP_GOLDEN_BETA_X10      {cfg.beta_x10}
#define CSI_PP_GOLDEN_AMP           {AMP_VARIANTS.index(cfg.amp)}   /* 0 exact, 1 approx, 2 squared */
#define CSI_PP_GOLDEN_TOPK          {int(cfg.chanset == "top")}
#define CSI_PP_GOLDEN_PCA           {int(cfg.pca)}
#define CSI_PP_GOLDEN_STBC_BLOCK    {params["stbc_block"]}
#define CSI_PP_GOLDEN_FRAMES        {len(frames)}
#define CSI_PP_GOLDEN_INVALID       {int((lens == INVALID_LEN).sum())}
#define CSI_PP_GOLDEN_OUTPUTS       {out.shape[0]}
#define CSI_PP_GOLDEN_CHANNELS      {out.shape[1]}

static const uint16_t csi_pp_golden_len[CSI_PP_GOLDEN_FRAMES] = {{
    {int_rows(lens)}
}};

static const int8_t csi_pp_golden_raw[{len(raw)}] = {{
    {int_rows(raw)}
}};

static const float csi_pp_golden_out[CSI_PP_GOLDEN_OUTPUTS * CSI_PP_GOLDEN_CHANNELS] = {{
    {float_rows(out.ravel())}
}};
"""
    HEADER.write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--registro", help="usar la primera sesión de cada clase de registro_sesiones.csv")
    # 100 por fuente (~77 KB) cabe en la partición de app de 1 MB actual; 300 (~235 KB) no
    ap.add_argument("--per-source", type=int, default=100)
    ap.add_argument("--w", type=int, default=11)
    ap.add_argument("--beta-x10", type=int, default=30)
    ap.add_argument("--amp", choices=AMP_VARIANTS, default="exact")
    ap.add_argument("--chanset", choices=CHANSETS, default="all")
    ap.add_argument("--pca", action="store_true")
    args = ap.parse_args()

    cfg = Config(args.w, args.beta_x10, args.amp, args.chanset, args.pca)
    params = load_params()
    sources = registry_sources(args.registro) if args.registro else [load_frames(p) for p in args.csv]
    frames = pick_frames(sources, args.per_source)
    out, _ = run_fixed(frames, params, cfg)
    write_header(frames, out, cfg, params)
    print(f"{len(frames)} tramas -> {out.shape[0]} salidas x {out.shape[1]} canales, cfg={cfg}")
    print(f"escrito {HEADER.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
