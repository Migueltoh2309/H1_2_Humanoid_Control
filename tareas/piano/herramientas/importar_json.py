#!/usr/bin/env python3
"""Importa una canción en JSON (robots.unitree_h1_2_piano: right_hand_melody + left_hand_melody, con
time_s / duration_s / note) a canciones/<nombre>.yaml, el formato del pianista.

  * junta las dos manos en una sola línea de notas (la mano y el dedo los decide pianista/digitacion.py;
    la digitación del JSON queda como comentario);
  * cuantiza a SEMICORCHEAS del bpm del JSON (semicorchea = 60 / bpm / 4 s) y rellena los huecos
    con silencios R; quita el silencio inicial (la cuenta de la grabación de referencia);
  * comprueba que no haya dos notas a la vez (el formato es monofónico).

Uso:  python3 herramientas/importar_json.py ~/Downloads/cancion.json peces_en_el_rio [--titulo "..."]
"""
import argparse
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
CANCIONES = os.path.join(os.path.dirname(AQUI), "canciones")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json")
    ap.add_argument("nombre")
    ap.add_argument("--titulo")
    ap.add_argument("--izq-octavas", type=int, default=0,
                    help="mueve las notas de la mano izquierda N octavas (-1: una más grave, para que las manos no choquen)")
    a = ap.parse_args()
    with open(a.json) as f:
        d = json.load(f)
    meta = d["metadata"]
    bpm = float(meta["bpm"])
    sc = 60.0 / bpm / 4.0
    manos = d["robots"]["unitree_h1_2_piano"]
    notas = sorted((x["time_s"], x["duration_s"], x["note"], lado, x.get("finger", ""))
                   for lado, lista in (("der", manos.get("right_hand_melody", [])), ("izq", manos.get("left_hand_melody", [])))
                   for x in lista)
    if a.izq_octavas:
        notas = [(t, du, n[:-1] + str(int(n[-1]) + a.izq_octavas) if lado == "izq" else n, lado, dedo)
                 for t, du, n, lado, dedo in notas]
    fichas, t_fin, dig = [], None, {}
    for t, dur, n, lado, dedo in notas:
        i0, nd = round(t / sc), max(1, round(dur / sc))
        if abs(t / sc - i0) > 0.1 or abs(dur / sc - nd) > 0.1:
            sys.exit(f"{n} en {t:.3f} s no cae en semicorcheas de {bpm} bpm")
        if t_fin is not None:
            if i0 < t_fin:
                sys.exit(f"{n} en {t:.3f} s empieza antes de que acabe la nota anterior (monofónico)")
            if i0 > t_fin:
                fichas.append(f"R:{i0 - t_fin}")
        fichas.append(f"{n}:{nd}")
        t_fin = i0 + nd
        dig.setdefault(n, f"{lado}-{dedo}")
    lineas = [" ".join(fichas[k:k + 16]) for k in range(0, len(fichas), 16)]
    titulo = a.titulo or meta.get("song", a.nombre)
    salida = os.path.join(CANCIONES, a.nombre + ".yaml")
    with open(salida, "w") as f:
        f.write(f"# {titulo}. Importada de {os.path.basename(a.json)} (herramientas/importar_json.py).\n")
        f.write(f"# {meta.get('key', '')}; compás {meta.get('time_signature', '')} a {bpm:g} negras/min: semicorchea "
                f"{1000 * sc:.0f} ms. Sin la cuenta inicial.\n")
        if a.izq_octavas:
            f.write(f"# Mano izquierda movida {a.izq_octavas:+d} octava(s): con el pulgar recogido, las dos RH56 no caben "
                    "a una tecla de distancia.\n")
        f.write("# Digitación del JSON (referencia; la decide pianista/digitacion.py): "
                + ", ".join(f"{k}={v}" for k, v in sorted(dig.items())) + "\n")
        f.write(f"titulo: {titulo}\nunidad: semicorchea\ntempo: {4 * bpm:g}            # semicorcheas por minuto\n")
        f.write(f"tempo_original: {4 * bpm:g}\nnotas: >\n")
        for ln in lineas:
            f.write(f"  {ln}\n")
    print(f"{salida}: {len(notas)} notas, {t_fin * sc:.1f} s")


if __name__ == "__main__":
    main()
