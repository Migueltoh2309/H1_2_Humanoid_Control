#!/usr/bin/env python3
"""PROGRAMA PRINCIPAL del pianista: el H1-2 sentado toca una canción en el teclado.

  1. carga la partitura (canciones/*.yaml) y la planifica entera (digitación, trayectorias de
     brazo, órdenes de dedo); si algo no se puede tocar, lo dice antes de mover nada;
  2. conecta con el robot: en el simulador, el H1-2 en MuJoCo en su propio proceso (de
     manipulación, sim/robot_mujoco.py) con la escena sim/escenas/piano.xml: los MISMOS LowCmd_
     de rt/arm_sdk y registros Modbus de las manos que en el robot real;
  3. rampa de peso de rt/arm_sdk, manos (FORCE_SET, pulgar recogido, dedos abiertos), brazos del
     reposo a la primera posición (primero por encima del teclado y luego bajando);
  4. toca (Interprete) mientras el oído registra las notas;
  5. vuelve al reposo, rampa de salida y guarda en datos/tiradas/<canción>_<fecha>/: informe.json
     (acierto, tiempos, seguimiento), notas.csv, tocado.wav y partitura.wav, registro.npz.

Cuerpo (--cuerpo, config cuerpo.modo): `debug` = como en el robot en modo debug (L2+R2): rt/lowcmd de
cuerpo entero a 500 Hz con la postura sentado y el torso derecho por la IMU (pianista/cuerpo_sentado.py,
pianista/postura.py), y rt/arm_sdk mezclado por ese bloque; `interno` = el PD del simulador (sin IMU).

Simulador y robot con los MISMOS mensajes (rt/lowstate, rt/lowcmd, rt/arm_sdk, Modbus de las manos); lo
único distinto es por dónde van (memoria del sim o DDS / Modbus TCP), la cámara (simulada o
pyrealsense2), la grúa (operador simulado o el de verdad, con Enter) y que en el robot no hay oído ni
verdad de terreno. Lanzador: scripts/tocar.sh sim|robot. Robot real: SIN PROBAR (ver README).

Uso:  python3 tocar.py --sim [--visor [--no-sonido]] [--cancion noche_de_paz] [--factor 0.8] [--solo-plan]
      python3 tocar.py --robot --iface eth0 [--cancion noche_de_paz]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from pianista import config as CF  # noqa: E402
from pianista import manos as MANOS  # noqa: E402
from pianista import partitura as P  # noqa: E402
from pianista.digitacion import nombre_pos, resumen  # noqa: E402
from pianista.oido import evaluar, sintetizar  # noqa: E402
from pianista.plan import Planificador  # noqa: E402
from pianista.teclado import Teclado, nombre  # noqa: E402

CF.usar_manipulacion()
from manip import cinematica as C  # noqa: E402

HASTA = ("arranque", "teclado", "mano", "pieza")


class Parada(Exception):
    """--hasta: el paso pedido ya está hecho (no es un error)."""


# cuerpos de las manos cuya pose se lee del sim (ángulo real de cada dedo)
CUERPOS_DEDOS = [f"{MANOS.ANCHO[l_]}_{b}" for l_ in ("izq", "der")
                 for b in ["hand_base_link"] + [f"{f}_1" for f in MANOS.DEDOS]]


def cuaternion_a_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def marco_sim(robot):
    """(Rk, tk) del marco del teclado (torso nominal) al torso de verdad, con la pelvis asentada."""
    with open(CF.ESCENA.replace(".xml", ".json")) as f:
        zn = json.load(f)["z_pelvis_nominal"]
    pos, quat = robot.verdad("pelvis")
    Rp = cuaternion_a_R(quat)
    return Rp.T, Rp.T @ (np.array([0.0, 0.0, zn]) - pos), (pos, quat)


def pausar_camara(robot, si=True):
    """Solo sim: la D435 simulada deja de renderizar (la física va más holgada)."""
    if robot is not None and hasattr(robot, "pausar_camara"):
        robot.pausar_camara(si)


def secuencia2(fuente, robot, cuerpo, cfg, a, part, log):
    """SECUENCIA 2 (pianista/orientar.py): localizar el teclado con la D435, orientar la cintura hacia él
    (lazo visual) y dar el marco del plan."""
    from manip import calibracion as CAL
    from pianista.orientar import Orientador
    from pianista.vision import verdad_sim
    calib = CAL.cargar(a.calib)
    log(f"[2] secuencia 2: teclado con la D435 (calibración cámara-torso {calib.get('fecha')})")
    try:
        marco, loc, info = Orientador(cfg, calib["T_torso_cam"], fuente, cuerpo=cuerpo, log=log)(part, a.una_mano)
    except RuntimeError as e:
        sys.exit(f"secuencia 2: {e}")
    with open(CF.ESCENA.replace(".xml", ".json")) as fh:
        escena = json.load(fh)
    if robot is not None and "verdad_teclado" in escena:   # solo sim: el error de la cámara
        v = verdad_sim(robot, cfg["teclado"], escena)
        e = 1000 * (loc["c_do4"] - v["c_do4"])
        info["error_mm"] = [round(float(x), 1) for x in e]
        info["error_guinada_deg"] = round(loc["guinada_deg"] - v["guinada_deg"], 3)
        log(f"  (verdad del sim: teclado desplazado {escena['verdad_teclado']}; error de la cámara x {e[0]:+.1f} "
            f"y {e[1]:+.1f} z {e[2]:+.1f} mm, guiñada {info['error_guinada_deg']:+.2f} grados)")
    info["Rk"], info["tk"] = marco
    return info


def secuencia3(fuente, robot, brazo, manos, estado, cfg, a, part, pl, plan, comp, log):
    """SECUENCIA 3 (pianista/medir_mano.py): medir dónde quedan los dedos (lateral con la D435, altura
    por toque con el táctil), replanificar con ese ajuste, volver a medir lo que queda y colocar las
    manos en su primera posición. Se mide SIEMPRE con la mano en una posición de BLANCAS (la entera
    más cercana): la cámara busca los dedos delante de las negras y el toque mide la altura de la
    blanca (sobre una negra daría 12 mm más y la mano subiría eso en todo)."""
    import math
    from manip import calibracion as CAL
    from pianista.medir_mano import MedidorMano
    from pianista.teclado import es_media
    calib = CAL.cargar(a.calib)
    cm = cfg["mano"]
    pm = {lado: (math.floor(p) if es_media(p) else p) for lado, p in plan.p_ini.items()}

    def colocar(pl_, poses):
        q = {lado: pl_.pose(lado, p)[0] for lado, p in poses.items()}
        if any(not np.allclose(q[lado], brazo.consigna(lado), atol=1e-3) for lado in q):
            brazo.mover({lado: pl_.pose(lado, p, dz=0.03)[0] for lado, p in poses.items()}, duracion=1.0)
            brazo.mover(q, duracion=1.0)
            if comp is not None:
                for lado in q:
                    brazo.asentar(lado, segundos=0.4, veces=3)

    pausar_camara(robot, False)
    colocar(pl, pm)
    time.sleep(0.5)
    med = MedidorMano(cfg, calib["T_torso_cam"], fuente, log=log)
    info = {"antes": {}, "toque": {}, "despues": {}, "posicion_medida": pm}
    try:
        lat, marco_m, r_m = med.lateral(pl, estado.q(), pm)
    except RuntimeError as e:
        sys.exit(f"secuencia 3: {e}")
    log(f"[3.0] teclado en esta imagen: Do4 en y {r_m['y_do4']:+.4f} (secuencia 2: "
        f"{float((pl.Rk @ med.loc.c_nom + pl.tk_)[1]):+.4f}), confianza {r_m['confianza_lateral']:.2f}")
    ajuste = {}
    for lado, p in pm.items():
        d = lat[lado]
        log(f"[3.1] {lado}: la cámara ve los dedos {1000 * d['error_lateral']:+.1f} mm de donde el modelo los pone "
            f"(quedan {1000 * d['residuo_teclas']:+.1f} mm del centro de sus teclas; {d['puntos']} puntos)")
        H, det = med.toque(manos[lado].mano, pl, lado, p, estado.q(), marco_m, k=1,
                           velocidad_normal=int(cm["velocidad"]), pulgar=cm["pulgar"])
        dz = H - cfg["teclado"]["z_teclas"]
        log(f"[3.2] {lado}: toque (táctil {det['tactil']}, dedo a {det['angulo_contacto']:.0f}): la tecla está donde el modelo "
            f"pone la yema {1000 * dz:+.1f} mm sobre la altura que dio la cámara")
        ajuste[lado] = np.array([0.0, -d["error_lateral"], dz])
        info["antes"][lado] = {k: (round(1000 * v, 2) if isinstance(v, float) else v) for k, v in d.items()}
        info["toque"][lado] = {"dz_mm": round(1000 * dz, 2), **det}
    pl = Planificador(cfg, marco=marco_m, ajuste=ajuste)
    plan = pl.planificar(part, una_mano=a.una_mano)
    colocar(pl, pm)
    lat, _, _ = med.lateral(pl, estado.q(), pm)
    for lado in pm:
        log(f"[3.3] {lado}: corregida; los dedos quedan {1000 * lat[lado]['residuo_teclas']:+.1f} mm del centro de sus teclas")
        info["despues"][lado] = {"residuo_teclas_mm": round(1000 * lat[lado]["residuo_teclas"], 2)}
    info["ajuste_mm"] = {lado: (1000 * v).round(2).tolist() for lado, v in ajuste.items()}
    pausar_camara(robot)
    colocar(pl, plan.p_ini)                 # a la primera posición de la pieza
    return pl, plan, info


class Muestreo:
    """Muestrea la postura a 100 Hz en un hilo: la IMU del rt/lowstate (los dos modos) y, en modo
    debug, el estado del control de cuerpo."""

    def __init__(self):
        self.imu, self.ctrl, self.marcas = [], [], {}
        self.vivo = False

    def empezar(self, estado, cuerpo):
        import threading
        self.estado, self.cuerpo, self.vivo = estado, cuerpo, True
        self.hilo = threading.Thread(target=self._bucle, daemon=True, name="postura")
        self.hilo.start()

    def _bucle(self):
        from pianista.postura import rpy_de_cuaternion
        while self.vivo:
            m, _ = self.estado.ultimo()
            t = time.monotonic()
            al, cab = rpy_de_cuaternion(*[float(x) for x in m.imu_state.quaternion])
            self.imu.append((t, cab, al, float(m.imu_state.gyroscope[1])))
            if self.cuerpo is not None and self.cuerpo.mem is not None:
                self.ctrl.append(self.cuerpo.muestra())
            time.sleep(0.01)

    def marca(self, k):
        self.marcas[k] = time.monotonic()

    def parar(self):
        if self.vivo:
            self.vivo = False
            self.hilo.join(timeout=1.0)

    def imu_array(self):
        return np.array(self.imu, float).reshape(-1, 4)

    def ctrl_array(self):
        return np.array(self.ctrl, float).reshape(len(self.ctrl), -1)

    def resumen(self):
        x = self.imu_array()
        t0, t1 = self.marcas.get("tocar", -np.inf), self.marcas.get("fin", np.inf)
        x = x[(x[:, 0] >= t0) & (x[:, 0] <= t1)]
        if not len(x):
            return {}
        g = np.degrees
        return {"cabeceo_medio_deg": round(float(g(x[:, 1].mean())), 3),
                "cabeceo_max_abs_deg": round(float(g(np.abs(x[:, 1]).max())), 3),
                "cabeceo_rango_deg": round(float(g(np.ptp(x[:, 1]))), 3),
                "alabeo_max_abs_deg": round(float(g(np.abs(x[:, 2]).max())), 3)}


def informe_plan(plan, part, pl, log):
    log(f"'{part.titulo}': {len(part.notas)} notas en {part.duracion:.1f} s "
        f"({part.tempo:.0f} {part.unidad}s/min), de {nombre(part.rango()[0])} a {nombre(part.rango()[1])}")
    log(resumen(plan.digitacion))
    for lado, p in plan.p_ini.items():
        log(f"  {lado} empieza en {nombre_pos(p)}; error lateral de las yemas "
            f"{[round(e, 1) for e in pl.error_dedos(lado, p)]} mm; velocidad articular máx. "
            f"{plan.v_max[lado]:.2f} rad/s")
    log(f"  consigna de pulsar por dedo [meñique, anular, medio, índice]: {pl.pulsar}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="en el simulador (MuJoCo, sin ROS)")
    ap.add_argument("--robot", action="store_true", help="en el H1-2 REAL: DDS en --iface, modo debug (L2+R2)")
    ap.add_argument("--iface", default="eth0", help="interfaz de red del robot (con --robot)")
    ap.add_argument("--visor", action="store_true",
                    help="al terminar, repite la tirada en el visor de MuJoCo con sonido (herramientas/repetir.py)")
    ap.add_argument("--visor-directo", action="store_true",
                    help="visor DURANTE la simulación: la física se retrasa y la tirada sale peor (solo para depurar)")
    ap.add_argument("--sonido", action=argparse.BooleanOptionalAction, default=None,
                    help="suena cada nota en vivo por los altavoces (por defecto: sí con --visor)")
    ap.add_argument("--cancion", default="peces_en_el_rio_izq8", help=f"una de {P.disponibles()} o un .yaml")
    ap.add_argument("--tempo", type=float, help="unidades por minuto (sustituye al de la canción)")
    ap.add_argument("--factor", type=float, default=1.0, help="multiplica el tempo (0.8 = más lento)")
    ap.add_argument("--una-mano", choices=C.LADOS)
    ap.add_argument("--teclado", choices=("camara", "nominal"), default="camara",
                    help="camara: localiza el teclado con la D435 (pianista/vision.py, secuencia 2); nominal: la "
                         "pose de config/piano.yaml (el robot tiene que estar sentado justo donde se espera)")
    ap.add_argument("--medir-mano", action=argparse.BooleanOptionalAction, default=True,
                    help="secuencia 3: medir con la cámara y por toque dónde quedan los dedos y corregir (con --teclado camara)")
    ap.add_argument("--calib", default=os.path.join(CF.MANIP, "datos", "calibracion"),
                    help="calibración cámara-torso (manipulación: herramientas/calibrar.py)")
    ap.add_argument("--escena", default=CF.ESCENA,
                    help="MJCF de la escena (p. ej. una con el teclado desplazado: sim/construir_escena.py --desplazar)")
    ap.add_argument("--cuerpo", choices=("debug", "interno"),
                    help="debug: rt/lowcmd de cuerpo entero con la postura por la IMU (pianista/cuerpo_sentado.py); "
                         "interno: el PD del control interno del simulador (sin IMU). Por defecto: config cuerpo.modo")
    ap.add_argument("--solo-plan", action="store_true", help="planifica y sale (no mueve nada)")
    ap.add_argument("--hasta", choices=HASTA, default="pieza",
                    help="PUESTA EN MARCHA: para después de ese paso y cierra (arranque = secuencia 1; teclado = + "
                         "secuencia 2; mano = + brazos al teclado y secuencia 3 (primer toque); pieza = todo)")
    ap.add_argument("--al-aire", type=float, default=0.0, metavar="M",
                    help="toca la pieza con las manos M metros MÁS ARRIBA (p. ej. 0.05): los dedos y los brazos hacen "
                         "todo pero no llegan a las teclas (primer ensayo en el robot)")
    ap.add_argument("--pasos", action=argparse.BooleanOptionalAction, default=None,
                    help="Enter entre un paso y el siguiente (por defecto: sí en el robot, no en el sim)")
    ap.add_argument("--salida", help="carpeta de la tirada")
    ap.add_argument("--grabar", action="store_true",
                    help="sim: graba TODO el estado a 30 Hz (simulacion.npz) para el vídeo de la secuencia entera "
                         "(herramientas/video_secuencia.py)")
    ap.add_argument("--fijar", action="append", default=[], metavar="SECCION.CLAVE=VALOR",
                    help="cambia un valor de config/piano.yaml solo para esta tirada (p. ej. tiempos.t_cambio_min=0.15)")
    a = ap.parse_args()
    CF.ESCENA_DEFECTO = CF.ESCENA
    CF.ESCENA = os.path.abspath(a.escena)
    if CF.ESCENA == os.path.abspath(CF.ESCENA_DEFECTO):
        a.escena = CF.ESCENA_DEFECTO
    cfg = CF.leer()
    for f in a.fijar:
        clave, valor = f.split("=", 1)
        sec, k = clave.split(".", 1)
        if k not in cfg.get(sec, {}):
            sys.exit(f"--fijar: no existe {clave} en config/piano.yaml")
        cfg[sec][k] = type(cfg[sec][k])(float(valor)) if not isinstance(cfg[sec][k], list) else cfg[sec][k]
    part = P.cargar(a.cancion, tempo=a.tempo, factor=a.factor)
    salida = a.salida or os.path.join(AQUI, "datos", "tiradas",
                                      f"{'robot_' if a.robot else ''}{os.path.basename(P.ruta(a.cancion))[:-5]}_"
                                      f"{time.strftime('%Y%m%d_%H%M%S')}")
    registro_log = []          # (instante monotonic, línea): subtítulos de los vídeos (herramientas/video_secuencia.py)

    def log(*args):
        texto = " ".join(str(x) for x in args)
        registro_log.append((time.monotonic(), texto))
        print(texto, flush=True)
    pasos = a.robot if a.pasos is None else a.pasos

    def punto(etapa, siguiente):
        """Fin de un paso: --hasta para aquí; si no, en el robot (--pasos) espera Enter (Ctrl+C cierra)."""
        if a.hasta == etapa:
            raise Parada(etapa)
        if pasos:
            log(f"  >>> {siguiente}. Enter para seguir, Ctrl+C para cerrar")
            sys.stdin.readline()
    if a.solo_plan:
        pl = Planificador(cfg)
        plan = pl.planificar(part, una_mano=a.una_mano)
        informe_plan(plan, part, pl, log)
        return
    if a.sim == a.robot:
        sys.exit("elige --sim (MuJoCo) o --robot (el H1-2 real por DDS en --iface)")
    if a.robot:
        if a.visor or a.visor_directo or a.escena != CF.ESCENA_DEFECTO:
            sys.exit("--visor, --visor-directo y --escena son del simulador")
        if (a.cuerpo or cfg["cuerpo"]["modo"]) != "debug":
            sys.exit("en el robot el cuerpo sentado es el nuestro (modo debug): --cuerpo debug")
        cfg["brazo"]["rampa_entrada"] = max(float(cfg["brazo"]["rampa_entrada"]), 12.0)   # como en manipulación

    from manip import robot_io as IO
    from manip.brazo import Brazo
    from manip.compensacion import Compensador
    from manip.mano import Mano
    from robot_mujoco import MASA_TORSO
    from pianista import arranque as ARR
    from pianista.interprete import Interprete, ManoAsincrona

    tk = Teclado(cfg["teclado"])
    if not os.path.isfile(CF.ESCENA):
        sys.exit("falta la escena (también es el modelo de la compensación de gravedad): python3 sim/construir_escena.py")
    modo = a.cuerpo or cfg["cuerpo"]["modo"]
    debug = modo == "debug"
    # ---- conexión: los MISMOS mensajes en los dos casos (rt/lowstate, rt/lowcmd, rt/arm_sdk, Modbus)
    robot, fuente = None, None
    if a.sim:
        from robot_mujoco import RobotMujoco
        arnes = None
        if debug:   # sentado, amortiguado, brazos colgando y el arnés enganchado (pianista/arranque.py)
            ar = cfg["arranque"]
            colg = np.array(ar["brazos_colgando"], float)
            arnes = {"brazos": np.concatenate([colg, colg * [1, -1, -1, 1, -1, 1, -1]]), "holgura": ar["holgura_inicial"]}
        os.makedirs(salida, exist_ok=True)
        robot = RobotMujoco(CF.ESCENA, camara=a.teclado == "camara", hz_camara=5.0, visor=a.visor_directo, log=log,
                            debug=debug, arnes_sentado=arnes,
                            grabar=os.path.join(salida, "simulacion.npz") if a.grabar else None,
                            cuerpos_extra=[tk.nombre_cuerpo(m) for m in tk.midis] + CUERPOS_DEDOS + ["teclado", "torso_link"])
        fuente = robot if a.teclado == "camara" else None
    else:
        IO.iniciar_dds(False, a.iface)
    cuerpo = None
    info_arranque = info_teclado = info_mano = None
    cintura_final = 0.0
    pel = (np.zeros(3), np.array([1.0, 0, 0, 0]))
    postura = Muestreo()
    fin_ok = cerrado = False
    parada = None
    brazo = None
    manos = {}
    try:
        estado = IO.Estado(robot)
        if not estado.esperar(5.0):
            sys.exit("no llega rt/lowstate (¿robot encendido? ¿interfaz?)")
        log(f"rt/lowstate: mode_machine {estado.mode_machine()}, rpy {[round(float(x), 3) for x in estado.rpy()]}")
        if a.robot and a.teclado == "camara":
            from manip.fuentes import FuenteRealsense
            try:
                fuente = FuenteRealsense(emisor=True)
            except Exception as e:      # noqa: BLE001
                sys.exit(f"la D435 no abre (pyrealsense2): {e}")
        if not IO.confirmar("PIANO", a.sim, log=log):
            sys.exit("cancelado")
        if debug:
            # modo debug: el cuerpo entero por rt/lowcmd; Brazo le manda a él su rt/arm_sdk
            from pianista.cuerpo_sentado import CuerpoSentado
            with open(CF.ESCENA.replace(".xml", ".json")) as f:
                reposo_cuerpo = json.load(f)["brazos_reposo"]
            # piernas sujetas donde las midió el robot (cualquier silla; ver espalda_recta.py)
            cuerpo = CuerpoSentado(cfg["cuerpo"], dict(cfg["sentado"], medido=True), reposo_cuerpo, CF.ESCENA, MASA_TORSO, robot=robot,
                                   iface=a.iface, log=log)
            estado.cuerpo = cuerpo
            if robot is not None:
                robot.cuerpo = cuerpo
            postura.empezar(estado, cuerpo)
            postura.marca("arranque")
            try:
                info_arranque = ARR.arrancar(cuerpo, estado, cfg, robot=robot, log=log)
            except RuntimeError as e:
                sys.exit(f"arranque: {e}")
            postura.marca("listo")
            punto("arranque", "secuencia 1 hecha (sentado, derecho, sin arnés, brazos en el reposo): sigue la cámara")
        else:
            postura.empezar(estado, None)
            time.sleep(2.0)                               # se asienta en el banco
        if a.sim:
            Rk, tk_, pel = marco_sim(robot)
            log(f"pelvis asentada en {np.round(pel[0], 3)} (cabeceo {np.degrees(np.arcsin(-Rk[0, 2])):.1f} grados)")
        else:
            Rk, tk_ = np.eye(3), np.zeros(3)            # nominal: el torso derecho donde dice la config
        if a.teclado == "camara":
            info_teclado = secuencia2(fuente, robot, cuerpo, cfg, a, part, log)
            Rk, tk_ = info_teclado.pop("Rk"), info_teclado.pop("tk")
            pausar_camara(robot)                        # sim: la pieza no la usa
        else:
            info_teclado = {"modo": "nominal"}
        punto("teclado", "teclado localizado y cintura orientada: siguen rt/arm_sdk y las manos sobre el teclado")
        pl = Planificador(cfg, marco=(Rk, tk_))
        plan = pl.planificar(part, una_mano=a.una_mano)
        informe_plan(plan, part, pl, log)

        cb = cfg["brazo"]
        comp = Compensador(CF.ESCENA, cb["kp"]) if cb.get("compensar_gravedad") else None
        brazo = Brazo(estado, cb, comp=comp, robot=robot)
        cm = cfg["mano"]
        inicial = [cm["abierto"]] * 4 + list(cm["pulgar"])
        for lado in C.LADOS:
            mano = Mano(lado, a.sim, velocidad=int(cm["velocidad"]),
                        cliente=robot.cliente_mano(lado) if robot is not None else None)
            mano.poner_force_set([cm["force_set"]] * 4 + [300, 300])
            mano.mover(inicial)
            manos[lado] = ManoAsincrona(mano, inicial)
        log("rampa de rt/arm_sdk...")
        brazo.rampa_entrada()
        # reposo -> MUY por encima de la primera posición -> 5 cm encima -> abajo. Del reposo directo a 5 cm
        # encima, las yemas pasaban por delante del canto del teclado a la altura de las teclas: 6 cm de
        # holgura en la consigna pero 11 mm de verdad (el brazo va por detrás y por debajo de la consigna
        # al moverse; herramientas/choques.py). Por `altura_paso` (15 cm): > 8 cm en la consigna
        reposo = {lado: brazo.consigna(lado) for lado in C.LADOS}
        h_paso = float(cfg["tiempos"].get("altura_paso", 0.15))
        alto = {lado: pl.pose(lado, p, dz=h_paso)[0] for lado, p in plan.p_ini.items()}
        arriba = {lado: pl.pose(lado, p, dz=0.05)[0] for lado, p in plan.p_ini.items()}
        brazo.mover(alto, duracion=cfg["tiempos"]["preparacion"])
        brazo.mover(arriba, duracion=1.0)
        if pasos:
            punto("", "manos 5 cm SOBRE su primera posición (mira que estén encima de las teclas que tocan): bajan")
        brazo.mover(plan.q_ini, duracion=1.0)
        if comp is not None:          # lazo de los encoders: quita el desvío estático (modelo de la mano)
            for lado in C.LADOS:
                e = brazo.asentar(lado, segundos=0.4, veces=3)
                log(f"  {lado}: asentado, error articular {1000 * e:.1f} mrad antes de la última corrección")
        if a.medir_mano and a.teclado == "camara":
            pl, plan, info_mano = secuencia3(fuente, robot, brazo, manos, estado, cfg, a, part, pl, plan, comp, log)
        punto("mano", "manos medidas y en su primera posición: sigue la pieza"
              + (f" AL AIRE ({100 * a.al_aire:.0f} cm por encima)" if a.al_aire else ""))
        if a.al_aire:          # todo igual, con las manos más arriba: no llegan a las teclas
            pl = Planificador(cfg, marco=(pl.Rk, pl.tk_),
                              ajuste={lado: pl.ajuste[lado] + [0.0, 0.0, a.al_aire] for lado in C.LADOS})
            plan = pl.planificar(part, una_mano=a.una_mano)
            brazo.mover(plan.q_ini, duracion=1.0)
            log(f"AL AIRE: las manos {100 * a.al_aire:.0f} cm por encima de las teclas (no tiene que sonar nada)")
        interp = Interprete(brazo, manos, estado, plan, hz=cb["hz"], log=log)
        altavoz = oido = None
        if a.sim:
            from pianista.oido import OidoSim
            if a.sonido if a.sonido is not None else a.visor_directo:
                from pianista.altavoz import Altavoz
                altavoz = Altavoz(tk.midis)
                log(f"sonido en vivo: {altavoz.cmd or 'no hay reproductor (paplay/aplay/pw-play)'}")
            oido = OidoSim(robot, tk, al_sonar=altavoz.sonar if altavoz and altavoz.activo else None,
                           dedos={lado: (MANOS.ANCHO[lado] + "_hand_base_link",
                                         [f"{MANOS.ANCHO[lado]}_{f}_1" for f in MANOS.DEDOS]) for lado in C.LADOS})
        t0 = time.monotonic() + cfg["tiempos"]["cuenta"]
        t0_pieza = t0
        if oido:
            oido.empezar(t0)
        log(f"tocando '{part.titulo}'...")
        postura.marca("tocar")
        reg = interp.tocar(t0)
        postura.marca("fin")
        time.sleep(0.3)
        sonadas = oido.parar() if oido else []
        if altavoz:
            altavoz.cerrar()
        for m in manos.values():
            m.poner(0, cm["abierto"])
        fin = {l_: plan.digitacion.de(l_)[-1].p for l_ in plan.tray}
        brazo.mover({lado: pl.pose(lado, p, dz=0.05)[0] for lado, p in fin.items()}, duracion=1.0)
        brazo.mover({lado: pl.pose(lado, p, dz=h_paso)[0] for lado, p in fin.items()}, duracion=1.0)   # la ida al revés
        brazo.mover(reposo, duracion=cfg["tiempos"]["preparacion"])
        brazo.rampa_salida(1.0)
        brazo.parar()
        for m in manos.values():
            m.parar()
        if cuerpo is not None:          # cierre: cintura al centro, brazos abajo, arnés tenso, amortiguar
            cintura_final = cuerpo.cintura()
            postura.parar()
            ARR.terminar(cuerpo, estado, cfg, robot=robot, log=log)
            cerrado = True
        fin_ok = True
    except Parada as p:
        # --hasta: retirada ordenada (dedos abiertos, manos arriba, reposo, sin rt/arm_sdk) y cierre
        log(f"--hasta {p}: paso hecho; retiro y cierro")
        if brazo is not None:
            for m in manos.values():
                m.poner(0, cfg["mano"]["abierto"])
            brazo.mover({lado: pl.pose(lado, x, dz=0.05)[0] for lado, x in plan.p_ini.items()}, duracion=1.0)
            brazo.mover({lado: pl.pose(lado, x, dz=h_paso)[0] for lado, x in plan.p_ini.items()}, duracion=1.0)
            brazo.mover(reposo, duracion=cfg["tiempos"]["preparacion"])
            brazo.rampa_salida(1.0)
            brazo.parar()
            for m in manos.values():
                m.parar()
        if cuerpo is not None:
            cintura_final = cuerpo.cintura()
            postura.parar()
            ARR.terminar(cuerpo, estado, cfg, robot=robot, log=log)
            cerrado = True
        parada = str(p)
    finally:
        postura.parar()
        retraso = getattr(robot, "retraso_max", None)
        if cuerpo is not None and not cerrado:
            # algo falló: lo más seguro posible. Sin rt/arm_sdk, el cuerpo sostiene los brazos; el cierre
            # pide tensar el arnés antes de amortiguar (en el robot, al operador)
            log(f"cuerpo al cortar: {cuerpo.estado()}")
            try:
                if brazo is not None:
                    brazo.rampa_salida(1.0)
                    brazo.parar()
                ARR.terminar(cuerpo, estado, cfg, robot=robot, log=log)
            except Exception as e:      # noqa: BLE001
                log(f"cierre: {e}; amortiguo")
                cuerpo.cerrar()
        if fuente is not None and robot is None:
            fuente.cerrar()
        if robot is not None:
            robot.cerrar()
    if parada:
        os.makedirs(salida, exist_ok=True)
        with open(os.path.join(salida, "informe.json"), "w") as f:
            json.dump({"cancion": part.titulo, "robot": bool(a.robot), "hasta": parada, "arranque": info_arranque,
                       "teclado": info_teclado, "mano": info_mano, "postura": postura.resumen() or None},
                      f, indent=1, ensure_ascii=False, default=float)
        log(f"PUESTA EN MARCHA: hecho hasta '{parada}' -> {salida}")
        return
    if not fin_ok:
        return

    err = reg["q_cmd"] - reg["q_med"]
    seg = {"error_articular_max_rad": float(np.nanmax(np.abs(err))),
           "error_articular_medio_rad": float(np.nanmean(np.abs(err)))}
    retrasos = {lado: (float(np.median(m.retrasos)) if m.retrasos else None) for lado, m in manos.items()}
    pst = postura.resumen()
    if pst:
        log(f"\nPOSTURA ({modo}): cabeceo del torso (IMU) tocando: medio {pst['cabeceo_medio_deg']:+.2f}, "
            f"máx |{pst['cabeceo_max_abs_deg']:.2f}| grados; alabeo máx |{pst['alabeo_max_abs_deg']:.2f}|")
    ev = None
    if oido:
        ev = evaluar(part, sonadas)
        log(f"RESULTADO: {ev['a_tiempo']}/{ev['notas']} notas a tiempo (±0.25 s), tocadas {ev['tocadas']}; "
            f"error de tiempo mediana {ev['error_tiempo_mediana_ms']} ms, máx {ev['error_tiempo_max_ms']} ms; "
            f"desfase {1000 * ev['desfase_s']:.0f} ms")
        if ev["faltan"]:
            log(f"  faltan: {ev['faltan']}")
        if ev["sobran"]:
            log(f"  sobran: {ev['sobran']}")
    else:
        log("RESULTADO: robot real, sin oído (el teclado no se escucha): mira el vídeo / escúchalo")
    os.makedirs(salida, exist_ok=True)
    with open(os.path.join(salida, "log.json"), "w") as f:
        json.dump({"t0_pieza": t0_pieza, "lineas": registro_log}, f, ensure_ascii=False)
    with open(os.path.join(salida, "informe.json"), "w") as f:
        json.dump({"cancion": part.titulo, "tempo": part.tempo, "fijar": a.fijar, "robot": bool(a.robot),
                   "evaluacion": ev, "seguimiento": seg,
                   "retraso_escritura_mano_s": retrasos, "cuerpo": modo, "postura": pst, "arranque": info_arranque,
                   "teclado": info_teclado, "mano": info_mano, "retraso_sim_s": retraso,
                   "digitacion": [[x.i, nombre(x.midi), x.lado, x.p, x.k] for x in plan.digitacion.notas()],
                   "apartar": [[x.i, x.lado, x.p] for x in plan.digitacion.asignaciones if x.fantasma],
                   "cambios": plan.digitacion.cambios}, f, indent=1, ensure_ascii=False, default=float)
    extra = {}
    if oido:
        with open(os.path.join(salida, "notas.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["nota", "midi", "t_ini", "t_fin", "hundimiento_mm"])
            for s in sonadas:
                w.writerow([nombre(s.midi), s.midi, f"{s.t:.4f}", f"{s.fin:.4f}", f"{1000 * s.hondo:.1f}"])
        sintetizar([(s.midi, s.t, s.fin) for s in sonadas], os.path.join(salida, "tocado.wav"))
        # lo REAL del sim a 250 Hz, para repetir la tirada tal cual (herramientas/repetir.py): ángulo de
        # cada dedo [izq meñique..índice, der meñique..índice] y hundimiento de cada tecla
        extra = dict(dedos_t=np.array([t for t, _ in oido.serie_dedos]),
                     dedos_q=np.array([a_ for _, a_ in oido.serie_dedos]),
                     teclas_t=np.array([t for t, _ in oido.serie]), teclas_h=np.array([h for _, h in oido.serie]),
                     teclas_midi=np.array(list(tk.midis)), escena=np.array(CF.ESCENA))
    sintetizar([(n.midi, n.t, n.t + n.dur) for n in part.notas], os.path.join(salida, "partitura.wav"))
    np.savez_compressed(os.path.join(salida, "registro.npz"), **reg, **extra,
                        # (t enviada, t del plan, lado 0 izq / 1 der, registro, valor)
                        ordenes=np.array([(o[0], o[1], 0 if o[2] == "izq" else 1, o[3], o[4])
                                          for o in interp.enviadas], float),
                        pelvis=np.concatenate(pel), t_preparacion=float(cfg["tiempos"]["preparacion"]),
                        cintura=np.array(cintura_final),
                        # postura: IMU del rt/lowstate (t, cabeceo, alabeo, giro y) y, en modo debug, el
                        # control (cuerpo_sentado.muestra)
                        postura_imu=postura.imu_array(), postura_ctrl=postura.ctrl_array(),
                        postura_marcas=np.array([postura.marcas.get(k, np.nan) for k in ("arranque", "listo", "tocar", "fin")]))
    log(f"-> {salida}")
    if a.visor:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "herramientas"))
        from repetir import Repeticion
        Repeticion(salida).ver(sonido=a.sonido is not False)


if __name__ == "__main__":
    main()
