"""ARRANQUE SENTADO CON EL ARNÉS: la secuencia antes de tocar (config/piano.yaml `arranque`).

  1. el H1-2 sentado en el banco, modo debug (L2+R2), motores amortiguados, brazos colgando y el
     arnés enganchado al cuello. Amortiguado, el torso cae (en el sim, 9.5 grados hacia delante)
     hasta que lo para el cable;
  2. ENDEREZAR con el arnés: la grúa recoge cable hasta que la IMU da el torso derecho;
  3. CONTROL DE ORIENTACIÓN: arranca cuerpo_sentado (rt/lowcmd: postura sentado, compensación de
     gravedad y lazo de la IMU en el cabeceo), con el cable aún tenso;
  4. AFLOJAR: la grúa baja hasta dejar el cable flojo y sin carga: el arnés ya no afecta y el
     control sostiene el cuerpo; se espera a que vuelva a estar derecho;
  5. BRAZOS: de colgando al reposo por los puntos de paso (cuerpo_sentado.subir_brazos). Después,
     tocar.py los lleva por rt/arm_sdk a la posición de tocar.

Simulador: la grúa la mueve el "operador" simulado (RobotMujoco.grua). Robot real: cada paso de
la grúa lo hace el operador; el programa enseña el cabeceo de la IMU y espera Enter.
"""
import math
import sys
import time

from .postura import rpy_de_cuaternion


def cabeceo(estado):
    m, _ = estado.ultimo()
    return math.degrees(rpy_de_cuaternion(*[float(x) for x in m.imu_state.quaternion])[1])


def _operador(texto, estado, log):
    """Robot real: enseña el cabeceo en vivo hasta que el operador pulsa Enter."""
    import select
    log(f"  OPERADOR: {texto} y pulsa Enter")
    while True:
        sys.stdout.write(f"\r    cabeceo del torso (IMU) {cabeceo(estado):+6.2f} grados ")
        sys.stdout.flush()
        if select.select([sys.stdin], [], [], 0.2)[0]:
            sys.stdin.readline()
            print()
            return


def arrancar(cuerpo, estado, cfg, robot=None, log=print, brazos=True):
    """La secuencia entera (`brazos=False`: sin el paso 5, los brazos se quedan colgando). Devuelve un dict con lo medido en cada paso; lanza RuntimeError si un
    paso no se cumple (el llamador cierra: amortigua)."""
    a = cfg["arranque"]
    tol = float(a["enderezar_tol_deg"])
    sim = robot is not None and getattr(robot, "arnes", False)
    if sim:          # amortiguado, el cuerpo cae hasta que el cable lo para: esperar a que se quede quieto
        t0, ant = time.monotonic(), None
        while time.monotonic() - t0 < 10.0:
            time.sleep(0.25)
            c = cabeceo(estado)
            if ant is not None and abs(c - ant) < 0.05 and time.monotonic() - t0 > 1.0:
                break
            ant = c
    inf = {"cabeceo_amortiguado_deg": round(cabeceo(estado), 2)}
    if sim:
        carga, holgura, _ = robot.grua("estado")
        inf["carga_amortiguado"] = round(carga, 3)
    log(f"[1] sentado, amortiguado, brazos colgando, arnés enganchado: cabeceo {inf['cabeceo_amortiguado_deg']:+.2f} grados"
        + (f", el cable lleva el {100 * inf['carga_amortiguado']:.0f} % del peso" if sim else ""))

    # ---- 2. enderezar con la grúa
    if sim:
        paso = float(a["enderezar_vel"]) * 0.02
        recogido = 0.0
        while abs(cabeceo(estado)) > tol:
            if recogido >= float(a["enderezar_max"]):
                raise RuntimeError(f"la grúa no lo endereza (cabeceo {cabeceo(estado):+.2f} con {100 * recogido:.0f} cm recogidos)")
            robot.grua("bajar", -paso)
            recogido += paso
            time.sleep(0.02)
        time.sleep(0.5)
        carga, holgura, _ = robot.grua("estado")
        inf.update(cable_recogido_cm=round(100 * recogido, 1), carga_enderezado=round(carga, 3))
        log(f"[2] enderezado con el arnés: la grúa recogió {100 * recogido:.1f} cm; cabeceo {cabeceo(estado):+.2f} grados, "
            f"el cable lleva el {100 * carga:.0f} %")
    else:
        _operador(f"SUBE LA GRÚA despacio hasta que el torso quede derecho (|cabeceo| < {tol:.1f} grados)", estado, log)
    inf["cabeceo_enderezado_deg"] = round(cabeceo(estado), 2)

    # ---- 3. control de orientación del cuerpo (con el arnés tenso)
    cuerpo.arrancar()
    if not cuerpo.esperar("SENTADO", float(cfg["cuerpo"]["t_postura"]) + 10.0):
        raise RuntimeError(f"el control de cuerpo no llegó a SENTADO ({cuerpo.estado()})")
    derecho = cuerpo.esperar_derecho()
    log(f"[3] control de orientación activo (rt/lowcmd {cfg['cuerpo']['hz']:.0f} Hz, IMU): "
        f"{'derecho' if derecho else 'NO derecho'}; {cuerpo.estado()}")
    if not derecho:
        raise RuntimeError("el control no endereza el torso con el arnés tenso")

    # ---- 4. aflojar el arnés: el control sostiene solo
    if sim:
        robot.grua("bajar_hasta_flojo", float(a["holgura_final"]), float(a["bajada_vel"]))
        t0, peor = time.monotonic(), 0.0
        while time.monotonic() - t0 < 30.0:
            peor = max(peor, abs(cabeceo(estado)))
            carga, holgura, _ = robot.grua("estado")
            if holgura >= float(a["holgura_final"]) - 1e-3 and carga <= float(a["carga_floja"]):
                break
            time.sleep(0.02)
        else:
            raise RuntimeError("la grúa no llegó a dejar el cable flojo")
        inf.update(carga_floja=round(carga, 3), holgura_cm=round(100 * holgura, 1), cabeceo_max_aflojando_deg=round(peor, 2))
        log(f"[4] arnés flojo: {100 * holgura:.1f} cm de cable de sobra, carga {100 * carga:.1f} %; "
            f"cabeceo máx. al aflojar {peor:.2f} grados")
    else:
        _operador(f"BAJA LA GRÚA hasta que el cable quede FLOJO ({100 * float(a['holgura_final']):.0f} cm), sin soltarlo",
                  estado, log)
    if not cuerpo.esperar_derecho():
        raise RuntimeError(f"sin el arnés el torso no queda derecho ({cuerpo.estado()})")
    inf["cabeceo_sin_arnes_deg"] = round(cabeceo(estado), 2)
    log(f"    sin el arnés: cabeceo {inf['cabeceo_sin_arnes_deg']:+.2f} grados; {cuerpo.estado()}")

    # ---- 5. brazos de colgando al reposo
    if not brazos:
        log("[5] (brazos colgando: esta prueba no los sube)")
        return inf
    cuerpo.subir_brazos()
    n = len(cfg["cuerpo"].get("brazos_subida", [])) + 2
    t0, peor = time.monotonic(), 0.0
    while cuerpo.brazos() != "ARRIBA":
        peor = max(peor, abs(cabeceo(estado)))
        if time.monotonic() - t0 > n * float(cfg["cuerpo"]["t_tramo_brazos"]) + 5.0 or cuerpo.fase() != "SENTADO":
            raise RuntimeError(f"los brazos no llegaron al reposo ({cuerpo.estado()})")
        time.sleep(0.02)
    inf["cabeceo_max_brazos_deg"] = round(peor, 2)
    cuerpo.esperar_derecho()
    log(f"[5] brazos en el reposo (cabeceo máx. al subirlos {peor:.2f} grados): listo para ir a la posición de tocar")
    return inf


def terminar(cuerpo, estado, cfg, robot=None, log=print):
    """El cierre, al revés que el arranque (con rt/arm_sdk ya fuera: Brazo.rampa_salida antes):
    cintura al centro, brazos de vuelta a colgando, el arnés TENSO otra vez y solo entonces
    amortiguar. Sentado y amortiguado sin el cable, el torso cae (en el sim, 9.5 grados en 1 s)."""
    a = cfg["arranque"]
    sim = robot is not None and getattr(robot, "arnes", False)
    if cuerpo.fase() != "SENTADO":
        log(f"[cierre] el cuerpo no está SENTADO ({cuerpo.fase()}): amortiguo ya")
        cuerpo.cerrar()
        return
    if abs(cuerpo.cintura()) > 0.005:
        cuerpo.girar_cintura(0.0)
        log("[cierre] cintura al centro")
    if cuerpo.brazos() == "ARRIBA":
        ok = cuerpo.bajar_brazos()
        log(f"[cierre] brazos {'abajo (colgando)' if ok else 'NO llegaron abajo'}")
    if sim:
        carga_obj = float(a.get("carga_cierre", 0.15))
        paso = float(a["enderezar_vel"]) * 0.02
        recogido = 0.0
        while robot.grua("estado")[0] < carga_obj and recogido < float(a["holgura_final"]) + float(a["enderezar_max"]):
            robot.grua("bajar", -paso)
            recogido += paso
            time.sleep(0.02)
        carga = robot.grua("estado")[0]
        log(f"[cierre] arnés tenso: la grúa recogió {100 * recogido:.1f} cm, el cable lleva el {100 * carga:.0f} %")
    else:
        _operador("SUBE LA GRÚA hasta que el cable quede TENSO y sostenga el torso", estado, log)
    cuerpo.cerrar()
    log(f"[cierre] amortiguado; cabeceo {cabeceo(estado):+.2f} grados")
