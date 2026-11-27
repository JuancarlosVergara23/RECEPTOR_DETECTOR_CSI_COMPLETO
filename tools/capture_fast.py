"""
Captura CSI en modo RAW leyendo el puerto por bloques (no línea a línea).

Genera exactamente el mismo CSV que `csi_tool.py capture` (mismas columnas + pc_time),
así que `csi_tool.py plot`, preproc_ref.py y gen_preproc_params.py lo leen igual.

Por qué existe: `ser.readline()` de pyserial lee byte a byte; en Windows no siempre llega
a ~45 KB/s (100 tramas/s). Si el PC lee lento, el USB del ESP32 se atasca, su cola se llena
y el firmware descarta tramas (huecos en `seq`). Leyendo bloques de 64 KB eso no ocurre.

Uso:
    python tools/capture_fast.py --port COM4 --out datos/149_vacio_s06.csv --seconds 150
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import serial

HEADER = ["type", "seq", "mac", "rssi", "rate", "noise_floor", "channel", "secondary_channel",
          "local_timestamp", "sig_len", "rx_format", "len", "first_word_invalid", "data", "pc_time"]
SERIAL_RX_BUFFER = 1 << 20      # 1 MB de buffer del driver de Windows
SERIAL_CHUNK = 1 << 16          # lectura máxima por llamada
MIN_RATE = 95.0                 # por debajo, la sesión se repite (regla del registro)


def open_serial(port: str) -> serial.Serial:
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 921600       # irrelevante en USB nativo, necesario para pyserial
    ser.timeout = 0.05
    ser.dtr = False             # evita resetear la placa al abrir el puerto
    ser.rts = False
    ser.open()
    if hasattr(ser, "set_buffer_size"):         # solo existe en Windows
        ser.set_buffer_size(rx_size=SERIAL_RX_BUFFER)
    ser.reset_input_buffer()
    return ser


def capture(port: str, out: str, seconds: float) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ser = open_serial(port)
    n = cut = 0
    first_seq = last_seq = None
    seq_lost = 0
    pending = b""
    t0 = time.time()
    t_end = t0 + seconds
    next_report = t0 + 1.0

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        try:
            while time.time() < t_end:
                chunk = ser.read(max(1, min(ser.in_waiting, SERIAL_CHUNK)))
                if not chunk:
                    continue
                now = f"{time.time():.6f}"
                lines = (pending + chunk).split(b"\n")
                pending = lines.pop()               # última línea, quizá incompleta
                for raw in lines:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("CSI_DATA"):
                        if line and not line.startswith("type,"):
                            print(f"\n[ESP] {line}")
                        continue
                    row = next(csv.reader([line]))
                    if len(row) != len(HEADER) - 1:
                        cut += 1                    # línea cortada
                        continue
                    try:
                        seq = int(row[1])
                    except ValueError:
                        cut += 1
                        continue
                    if last_seq is not None and seq > last_seq + 1:
                        seq_lost += seq - last_seq - 1
                    if first_seq is None:
                        first_seq = seq
                    last_seq = seq
                    row.append(now)
                    w.writerow(row)
                    n += 1
                if time.time() >= next_report:
                    next_report += 1.0
                    el = time.time() - t0
                    print(f"\r{el:5.0f} s | {n} muestras ({n / el:5.1f}/s) | perdidas en el ESP32: {seq_lost}",
                          end="", flush=True)
        except KeyboardInterrupt:
            print("\ninterrumpido")
        finally:
            ser.close()

    dur = time.time() - t0
    rate = n / dur if dur else 0.0
    print(f"\n\nListo: {n} muestras en {dur:.1f} s ({rate:.1f}/s) -> {out}")
    print(f"tramas perdidas en el ESP32 (huecos de seq): {seq_lost} | líneas cortadas: {cut}")
    if rate < MIN_RATE:
        print(f"AVISO: menos de {MIN_RATE:.0f} muestras/s -> marca esta sesión con usar = no y repítela")
    else:
        print(f"OK: anota muestras_s = {n} en el registro")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=150)
    args = ap.parse_args()
    capture(args.port, args.out, args.seconds)


if __name__ == "__main__":
    main()
