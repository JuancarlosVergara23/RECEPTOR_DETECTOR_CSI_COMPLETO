"""
Compara la salida FILTERED_DEBUG del firmware contra la referencia en punto fijo.

En modo FILTERED_DEBUG el firmware reinicia el pipeline cada cierto número de tramas y lo
marca con una línea CSI_PP_CFG,<w>,<beta_x10>,<amp>,<topk>,<pca>,<canales>. Después, por cada
trama procesada imprime:
    CSI_DATA,...                        (mismo formato que el modo RAW)
    CSI_FILT,<n>,<seq>,<hex>,<hex>,...  salida n de csi_preproc (float32 en hex)
n cuenta las salidas desde el último CSI_PP_CFG y seq es el de su trama central. Cada segmento entre dos CSI_PP_CFG
se compara por separado, así la captura puede empezar en cualquier momento; se descartan los
segmentos incompletos o con líneas perdidas en el puerto.

Con el clasificador activo, cada 0,5 s aparece además
    CSI_CLF,<n>,<seq>,<válida>,<cruda>,<estado>,<puntuación hex>,<característica hex>...
(decisión al recibir la salida n). Se recalculan en Python las características (features.py),
la puntuación con los parámetros exportados (tools/csi_model_params.json) y la histéresis.

Uso:
    python tools/compare_fw_vs_ref.py --port COM3 --seconds 60 --save datos/fw_debug.log
    python tools/compare_fw_vs_ref.py --log datos/fw_debug.log
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from preproc_ref import AMP_VARIANTS, Config, Frame, extract_block, load_params, parse_csi_row, run_fixed


HEX32 = re.compile(r"[0-9a-f]{8}")
MARKERS = ("CSI_DATA", "CSI_FILT", "CSI_PP_CFG", "CSI_CLF")
SERIAL_RX_BUFFER = 1 << 20      # búfer del driver de Windows: absorbe pausas del script
SERIAL_CHUNK = 1 << 16
MODEL_JSON = Path(__file__).with_name("csi_model_params.json")
SCORE_TOL = 1e-3                # tolerancia absoluta de la puntuación (float32 en el chip)
FEAT_TOL = 1e-4                 # tolerancia relativa de las características


@dataclass
class Decision:
    seq: int
    valid: bool
    raw: int
    state: int
    score: float
    features: np.ndarray


@dataclass
class Segment:
    cfg: Config
    channels: int
    frames: list[Frame] = field(default_factory=list)      # tramas aceptadas, en orden
    outputs: dict[int, np.ndarray] = field(default_factory=dict)
    decisions: dict[int, Decision] = field(default_factory=dict)
    lost: bool = False


def hex_to_float(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def parse_cfg(row: list[str]) -> Segment | None:
    try:
        w, beta, amp, topk, pca, channels = (int(v) for v in row[1:7])
        return Segment(Config(w, beta, AMP_VARIANTS[amp], "top" if topk else "all", bool(pca)), channels)
    except (ValueError, IndexError):
        return None


def is_corrupt(line: str) -> bool:
    """Línea cortada por pérdida de bytes en el puerto: otro marcador incrustado a mitad de línea."""
    return any(m in line[1:] for m in MARKERS)


def add_output(seg: Segment, row: list[str]) -> None:
    values = row[3:]
    if len(values) != seg.channels or not all(HEX32.fullmatch(h) for h in values):
        seg.lost = True
        return
    n = int(row[1])
    # La salida n (trama central n + w/2) sale al empujar la trama n + w - 1; si no cuadra, se perdieron líneas
    if len(seg.frames) != n + seg.cfg.w:
        seg.lost = True
    seg.outputs[n] = np.array([hex_to_float(h) for h in values], dtype=np.float32)


def add_decision(seg: Segment, row: list[str]) -> None:
    try:
        n, seq, valid, raw, state = (int(v) for v in row[1:6])
        values = row[6:]
        if not all(HEX32.fullmatch(h) for h in values):
            raise ValueError
        vals = [hex_to_float(h) for h in values]
    except (ValueError, IndexError):
        seg.lost = True
        return
    seg.decisions[n] = Decision(seq, bool(valid), raw, state, vals[0], np.array(vals[1:], dtype=np.float32))


def add_frame(seg: Segment, line: str, params: dict) -> None:
    row = next(csv.reader([line]))
    fr = parse_csi_row(row)
    if fr is None:
        seg.lost = True                                     # trama dañada: la referencia ya no cuadra
        return
    fwi = len(row) > 12 and row[12] == "1"                  # el firmware no filtra estas tramas
    if not fwi and extract_block(fr.raw, params) is not None:
        seg.frames.append(fr)


def parse_log(lines: list[str], params: dict) -> tuple[list[Segment], int]:
    """Segmentos completos y número de líneas dañadas."""
    segments: list[Segment] = []
    corrupt = 0
    for line in lines:
        line = line.strip()
        if not line.startswith(MARKERS):
            continue
        if is_corrupt(line):
            corrupt += 1
            if segments:
                segments[-1].lost = True
            continue
        if line.startswith("CSI_PP_CFG"):
            seg = parse_cfg(line.split(","))
            if seg is not None:
                segments.append(seg)
            elif segments:
                segments[-1].lost = True
        elif not segments:
            continue                                        # antes del primer reinicio: sin referencia
        elif line.startswith("CSI_DATA"):
            add_frame(segments[-1], line, params)
        elif line.startswith("CSI_CLF"):
            add_decision(segments[-1], line.split(","))
        else:
            add_output(segments[-1], line.split(","))
    return segments[:-1], corrupt                           # el último puede estar cortado


def segment_errors(seg: Segment, params: dict) -> tuple[np.ndarray, np.ndarray] | None:
    if seg.lost or not seg.outputs:
        return None
    ref, _ = run_fixed(seg.frames, params, seg.cfg)
    ns = sorted(n for n in seg.outputs if n < len(ref))
    fw = np.array([seg.outputs[n] for n in ns], dtype=np.float64)
    rf = ref[ns].astype(np.float64)
    return fw, rf


def compare(segments: list[Segment], corrupt: int, params: dict) -> None:
    pairs = [p for p in (segment_errors(s, params) for s in segments) if p is not None]
    print(f"{len(segments)} segmentos completos, {len(pairs)} sin pérdidas, {corrupt} líneas dañadas en el puerto")
    if not pairs:
        raise SystemExit("no hay segmentos comparables: se perdieron datos en el puerto serial "
                         "(cierra otros programas que usen COM, o captura más tiempo)")
    fw = np.vstack([p[0] for p in pairs])
    rf = np.vstack([p[1] for p in pairs])
    err = np.abs(fw - rf)
    rel = err / np.maximum(np.abs(rf), 1e-12)
    print(f"cfg {segments[0].cfg}; {len(fw)} salidas x {fw.shape[1]} canales comparadas")
    print(f"error absoluto max {err.max():.3e}, RMS {np.sqrt(np.mean(err ** 2)):.3e}")
    print(f"error relativo max {rel.max():.3e} (tolerancia 1e-4) -> {'OK' if rel.max() <= 1e-4 else 'FALLA'}")


# ---------------------------------------------------------------- clasificador

def reference_decisions(seg: Segment, params: dict, model: dict) -> list[tuple[int, Decision]]:
    """Decisiones que debería tomar el chip en este segmento (misma lógica que csi_classifier.c)."""
    from features import window_features

    out, seqs = run_fixed(seg.frames, params, seg.cfg)
    seqs = np.asarray(seqs, dtype=np.int64)
    win, hop = model["window"], model["hop"]
    mean, inv_scale, weight = (np.array(model[k], dtype=np.float32) for k in ("mean", "inv_scale", "weight"))
    state, run_on, run_off = -1, 0, 0
    result = []
    for start in range(0, len(out) - win + 1, hop):
        end = start + win - 1                               # salida n con la que el chip decide
        valid = seqs[end] - seqs[start] <= (win - 1) + model["max_missing"]
        if not valid:
            result.append((end, Decision(int(seqs[end]), False, 0, state, 0.0, np.zeros(len(mean), np.float32))))
            continue
        f = window_features(out[start:end + 1], model["feature_set"]).astype(np.float32)
        score = float(model["bias"] + np.sum(weight.astype(np.float64) *
                                             ((f.astype(np.float64) - mean) * inv_scale)))
        raw = int(score > model["threshold"])
        run_on, run_off = (run_on + 1, 0) if raw else (0, run_off + 1)
        if state == -1:
            state = raw
        elif state == 0 and run_on >= model["enter"]:
            state = 1
        elif state == 1 and run_off >= model["exit"]:
            state = 0
        result.append((end, Decision(int(seqs[end]), True, raw, state, score, f)))
    return result


def compare_classifier(segments: list[Segment], params: dict) -> None:
    usable = [s for s in segments if not s.lost and s.decisions]
    if not any(s.decisions for s in segments):
        print("\n(sin líneas CSI_CLF: clasificador desactivado o PCA apagada)")
        return
    if not MODEL_JSON.exists():
        raise SystemExit(f"falta {MODEL_JSON.name}: ejecuta tools/export_model.py")
    model = json.loads(MODEL_JSON.read_text())
    feat_err, score_err = [], []
    n_dec = raw_bad = state_bad = valid_bad = missing = near = 0
    for seg in usable:
        for n, ref in reference_decisions(seg, params, model):
            fw = seg.decisions.get(n)
            if fw is None:
                missing += 1
                continue
            n_dec += 1
            valid_bad += fw.valid != ref.valid
            if not ref.valid or not fw.valid:
                continue
            feat_err.append(np.max(np.abs(fw.features - ref.features) / np.maximum(np.abs(ref.features), 1e-6)))
            score_err.append(abs(fw.score - ref.score))
            if fw.raw != ref.raw:
                # solo es aceptable si la puntuación está pegada al umbral
                near += abs(ref.score - model["threshold"]) <= SCORE_TOL
                raw_bad += abs(ref.score - model["threshold"]) > SCORE_TOL
            state_bad += fw.state != ref.state
    print(f"\nClasificador: {n_dec} decisiones comparadas en {len(usable)} segmentos sin pérdidas"
          + (f" ({missing} esperadas sin línea CSI_CLF)" if missing else ""))
    if not score_err:
        raise SystemExit("no hay decisiones válidas para comparar")
    ok = (max(feat_err) <= FEAT_TOL and max(score_err) <= SCORE_TOL and raw_bad == 0 and state_bad == 0
          and valid_bad == 0 and missing == 0)
    print(f"características: error relativo max {max(feat_err):.2e} (tolerancia {FEAT_TOL:g})")
    print(f"puntuación: error absoluto max {max(score_err):.2e} (tolerancia {SCORE_TOL:g})")
    print(f"decisión cruda distinta: {raw_bad}" + (f" (+{near} con la puntuación en el umbral)" if near else "")
          + f" | estado distinto: {state_bad} | validez distinta: {valid_bad}")
    print(f"clasificador -> {'OK' if ok else 'FALLA'}")


def read_serial(port: str, seconds: float) -> list[str]:
    """Lee por bloques: readline() lee byte a byte y no alcanza los ~100 KB/s de FILTERED_DEBUG."""
    import serial
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, 921600, 0.1
    ser.dtr = ser.rts = False                  # no resetear la placa al abrir
    ser.open()
    if hasattr(ser, "set_buffer_size"):        # solo existe en Windows
        ser.set_buffer_size(rx_size=SERIAL_RX_BUFFER)
    chunks, t_end = [], time.time() + seconds
    while time.time() < t_end:
        chunks.append(ser.read(max(1, min(ser.in_waiting, SERIAL_CHUNK))))
    ser.close()
    return b"".join(chunks).decode("utf-8", errors="ignore").splitlines(keepends=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--log", help="archivo de texto con la salida serial")
    src.add_argument("--port", help="capturar directamente del puerto (p.ej. COM3)")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--save", help="guardar la captura del puerto en este archivo")
    args = ap.parse_args()

    if args.port:
        lines = read_serial(args.port, args.seconds)
        if args.save:
            with open(args.save, "w", encoding="utf-8") as f:
                f.writelines(lines)
    else:
        with open(args.log, encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    params = load_params()
    segments, corrupt = parse_log(lines, params)
    compare(segments, corrupt, params)
    compare_classifier(segments, params)


if __name__ == "__main__":
    main()
