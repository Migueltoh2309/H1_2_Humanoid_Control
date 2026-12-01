"""Arranque del cuerpo POR ETAPAS en modo debug: la primera vez en el robot real (y tras cambiar algo
del control de cuerpo), antes de `manipulacion.py`.

El robot cuelga del arnés del laboratorio, en modo debug (L2+R2). Cada etapa hace lo de la anterior
y un poco más; no se pasa a la siguiente hasta que la anterior sale bien. Al acabar cada etapa (Enter,
Ctrl+C o un corte) el control pasa a AMORTIGUAR: rigidez y par a 0 en 1 s y solo amortiguamiento.

  1. leer     solo escucha rt/lowstate (no publica NADA): frecuencia, mode_machine, motores sin
              error, juntas dentro de sus límites, signo de la IMU (inclinándolo a mano).
  2. sujetar  publica rt/lowcmd con la postura MEDIDA y rigidez al 10 %: no se mueve nada. Empujando
              una pierna con la mano tiene que volver: el robot acepta nuestro LowCmd (CRC, modo).
  3. postura  colgado, las piernas a la postura de pie (rodillas a 21 grados) en 3 s (los brazos
              siguen colgando: suben ya de pie, en la etapa apoyo; brazos_al_final), con la
              ganancia a la mitad (--ganancia 0.5; luego 1). PD puro: aunque toque el suelo no entra
              el equilibrio.
              Mira que no vibre (dq) y el error de seguimiento.
  4. apoyo    postura + el operador BAJA LA GRÚA despacio (~1 cm/s): contacto por el par de las
              rodillas, rampa del equilibrio con la IMU y DE PIE con el cable flojo. Con las
              ganancias de config; de pie y estable 2 s, los brazos suben a la pose inicial por el lado.
              Reducir las ganancias aquí NO es más seguro (simulador: con la mitad oscila o se
              va hacia delante). Al terminar, el operador SUBE la grúa: con las rodillas sin carga el
              control vuelve solo a COLGADO (sin equilibrio) y entonces amortigua.
  5. brazos   apoyo + los dos brazos al frente y vuelta por rt/arm_sdk (como el bloque BRAZO), con el
              peso en rampa: la inclinación y el centro de presiones que se miden.

Cortes automáticos (en cualquier etapa que publica): sin rt/lowstate nuevo 0.1 s, o inclinación del
torso > 15 grados -> AMORTIGUAR.

Robot:      python3 herramientas/arranque_cuerpo.py --etapa leer --iface eth0
            python3 herramientas/arranque_cuerpo.py --etapa postura --iface eth0      (ganancia 0.5)
            python3 herramientas/arranque_cuerpo.py --etapa apoyo --iface eth0        (las de config)
Simulador:  python3 herramientas/arranque_cuerpo.py --etapa brazos --sim --auto [--visor]
            (la grúa la mueve el operador simulado; --auto: sin Enter)

Registro: datos/arranque/<etapa>_<fecha>.csv (estado del control a 10 Hz) y el resumen en pantalla.
"""
import argparse
import csv
import math
import os
import sys
import threading
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "sim"))

from manip import robot_io as IO  # noqa: E402
from manip.cuerpo import PESO_ARM_SDK, Cuerpo, cargar_cfg  # noqa: E402

ETAPAS = ("leer", "sujetar", "postura", "apoyo", "brazos")
S2R_COMUN = os.path.normpath(os.path.join(RAIZ, "..", "..", "h1_2_sim2real", "comun"))
# brazos al frente (marco del torso: manos a ~0.54 m delante, 0.30 sobre la cintura)
BRAZOS_FRENTE = {"izq": [-1.2, 0.15, 0.0, 1.2, 0.0, 0.0, 0.0], "der": [-1.2, -0.15, 0.0, 1.2, 0.0, 0.0, 0.0]}


class Etapa:
    def __init__(self, a):
        self.a = a
        self.robot = None
        self.cuerpo = None
        self.filas = []
        self.parar = threading.Event()

    # ------------------------------------------------------------ utilidades
    def log(self, *x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)

    def enter(self, texto, t_auto=5.0):
        """Espera Enter (robot) o t_auto s (simulador con --auto). Devuelve False si hubo corte."""
        if self.a.auto:
            self.log(f"[auto] {texto} -> sigo en {t_auto:.0f} s")
            return self.vigilar(t_auto)
        self.log(texto + "  [Enter]")
        hecho = threading.Event()
        threading.Thread(target=lambda: (sys.stdin.readline(), hecho.set()), daemon=True).start()
        while not hecho.is_set():
            if not self.vigilar(0.1):
                return False
        return True

    def vigilar(self, segundos):
        """Registra el estado del control mientras pasa el tiempo; False si cortó solo."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < segundos:
            if self.cuerpo is not None:
                e = self.cuerpo.estado()
                e["t"] = round(time.monotonic() - self.t_ini, 2)
                self.filas.append(e)
                if e["corte"]:
                    self.log(f"CORTE: {e['corte']} -> amortiguado")
                    return False
                if not self.cuerpo.proc.is_alive():
                    self.log("CORTE: el proceso de control murió")
                    return False
            time.sleep(0.1)
        return True

    def mostrar(self, n=1):
        e = self.cuerpo.estado()
        self.log(f"  fase {e['fase']:10s} rpy {e['rpy_deg']} incl.CdM {e['lean_deg']} par_imu {e['par_imu']} "
                 f"cop {e['cop']} rodilla {e['frac_rodilla']} err_piernas {e['err_piernas_deg']} grados "
                 f"dq {e['dq_piernas']} ciclo {e['t_ciclo_ms']} ms retraso {e['retraso_max_s']} s")

    # ------------------------------------------------------------ conexión
    def conectar(self):
        cfg = self.cfg = cargar_cfg()
        cfg["modo"] = "debug"
        cfg["factor_kp_piernas"] = self.a.ganancia
        cfg["factor_imu"] = self.a.imu
        if self.a.par_imu is not None:
            cfg["par_imu_max"] = self.a.par_imu
        cfg["permitir_apoyo"] = self.a.etapa in ("apoyo", "brazos")
        if self.a.sim:
            from rutas import ESCENA_ROBOT  # noqa: F401
            from robot_mujoco import RobotMujoco
            escena = self.a.escena or os.path.join(RAIZ, "sim", "estaciones", "estacion_n0_s0.xml")
            self.robot = RobotMujoco(escena, visor=self.a.visor, log=self.log, debug=True, arnes=True,
                                     alto_colgado=float(cfg["arnes"]["alto_colgado"]),
                                     masa_torso=float(cfg["masa_torso"]),
                                     adelanto_x=float(cfg["arnes"].get("adelanto_x", 0.0)))
        else:
            IO.iniciar_dds(False, self.a.iface)
        self.estado = IO.Estado(self.robot)
        if not self.estado.esperar(5.0):
            sys.exit("no llega rt/lowstate (¿robot encendido? ¿interfaz? ¿modo debug?)")

    def otro_lowcmd(self, segundos=1.5):
        """(Robot) mensajes/s de rt/lowcmd de OTRO programa antes de publicar nada nosotros. En modo debug
        nadie publica; el 2026-11-11, sin modo debug, el control de Unitree publicaba a 500 Hz con kp, kd
        y par a 0 (motores sueltos). Si publicamos a la vez, el robot recibe los dos alternados."""
        if self.a.sim:
            return 0.0
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        n = [0]
        sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        sub.Init(lambda m: n.__setitem__(0, n[0] + 1), 10)
        time.sleep(segundos)
        sub.Close()
        return n[0] / segundos

    def crear_cuerpo(self):
        from rutas import ESCENA_ROBOT
        hz = self.otro_lowcmd()
        if hz > 0:
            sys.exit(f"OTRO programa publica rt/lowcmd ({hz:.0f} Hz): el robot NO está en modo debug (L2+R2 en el "
                     "mando) o hay otro control corriendo. No se publica nada.")
        self.cuerpo = Cuerpo(self.cfg, ESCENA_ROBOT, robot=self.robot, iface=self.a.iface, log=self.log)
        if self.robot is not None:
            self.robot.cuerpo = self.cuerpo

    # ------------------------------------------------------------ 1. leer
    def leer(self):
        sys.path.insert(0, S2R_COMUN)
        import h1_2_juntas as J
        from manip.equilibrio import _rpy
        n0, t0 = self.estado.n, time.monotonic()
        time.sleep(2.0)
        hz = (self.estado.n - n0) / (time.monotonic() - t0)
        m, _ = self.estado.ultimo()
        mm = int(m.mode_machine)
        malos = [J.NOMBRES[i] for i in range(27) if int(m.motor_state[i].motorstate) != 0]
        quat = np.array(m.imu_state.quaternion, float)
        q, tau = self.estado.q(), self.estado.tau()
        fuera = [(J.NOMBRES[i], round(math.degrees(q[i]), 1)) for i in range(27)
                 if not (J.LIMITES[i][0] - 0.05 <= q[i] <= J.LIMITES[i][1] + 0.05)]
        temp = [int(max(m.motor_state[i].temperature)) if hasattr(m.motor_state[i].temperature, "__len__")
                else int(m.motor_state[i].temperature) for i in range(27)]
        ok = True
        # el simulador lo publica a 200 Hz; el robot, a ~500. El control corta a los 0.1 s sin estado nuevo
        self.log(f"rt/lowstate a {hz:.0f} Hz" + ("" if hz > 150 else "  <-- BAJO (¿red? ¿interfaz?)"))
        ok &= hz > 150
        self.log(f"mode_machine {mm} (config: {self.cfg.get('mode_machine', 6)}; el control usa el del robot)"
                 + ("" if mm == int(self.cfg.get("mode_machine", 6)) else "  <-- DISTINTO de config: ¿otro robot?"))
        hz_otro = self.otro_lowcmd()
        if not self.a.sim:
            self.log(f"rt/lowcmd de otro programa: {hz_otro:.0f} Hz" + (
                "  <-- NO está en modo debug (L2+R2) u otro control corre: así no se puede publicar"
                if hz_otro > 0 else " (modo debug: nadie manda los motores)"))
            ok &= hz_otro == 0
        self.log("motores con error: " + (", ".join(malos) if malos else "ninguno"))
        ok &= not malos
        self.log(f"cuaternión de la IMU {quat.round(3).tolist()} (norma {np.linalg.norm(quat):.3f})")
        ok &= abs(np.linalg.norm(quat) - 1.0) < 0.05
        self.log("juntas fuera de límites: " + (str(fuera) if fuera else "ninguna"))
        ok &= not fuera
        self.log(f"temperatura máxima de los motores: {max(temp)} C ({J.NOMBRES[int(np.argmax(temp))]})")
        self.log("piernas (grados): " + ", ".join(f"{J.NOMBRES[i].replace('_joint', '')} {math.degrees(q[i]):.1f}"
                                                   for i in range(12)))
        self.log(f"par de las rodillas colgado: {tau[3]:.1f} / {tau[9]:.1f} N m (de pie, el modelo espera "
                 f"~{self._tau_rodilla_pie():.0f}: con el contacto pasa del 30 %)")
        if self.a.auto or self.a.sin_imu:
            r, p = _rpy(*quat)
            self.log(f"[auto] sin prueba de signos (rpy ahora {math.degrees(r):+.1f} {math.degrees(p):+.1f})")
            return ok
        for texto, eje, signo in (("hacia DELANTE (el pecho hacia la mesa / hacia donde mira el robot)", 1, +1),
                                  ("hacia SU DERECHA (hacia el lado de su brazo DERECHO)", 0, +1)):
            ok &= self._prueba_imu(texto, eje, signo, _rpy)
        return ok

    def _prueba_imu(self, texto, eje, signo, _rpy, t_ventana=6.0):
        """Signo de la IMU: tras Enter, 6 s para inclinarlo (unos grados basta; se ve en vivo). Se compara
        con el robot quieto ANTES de Enter y se mira qué eje se movió más y hacia dónde."""
        def rp():
            m, _ = self.estado.ultimo()
            r, p = _rpy(*np.array(m.imu_state.quaternion, float))
            return np.degrees([r, p])
        nombre = ("alabeo", "cabeceo")
        input(time.strftime("%H:%M:%S") + f" Con el robot QUIETO pulsa Enter; luego tienes {t_ventana:.0f} s para "
              f"inclinarlo {texto}, despacio y sin soltarlo  [Enter]")
        base = []
        for _ in range(10):
            base.append(rp())
            time.sleep(0.02)
        base = np.mean(base, axis=0)
        t0, muestras, t_imp = time.monotonic(), [], 0.0
        while time.monotonic() - t0 < t_ventana:
            d = rp() - base
            muestras.append(d)
            if time.monotonic() - t_imp > 0.25:
                t_imp = time.monotonic()
                print(f"\r   {t_ventana - (t_imp - t0):3.1f} s   alabeo {d[0]:+5.1f}   cabeceo {d[1]:+5.1f} grados   ",
                      end="", flush=True)
            time.sleep(0.02)
        print()
        M = np.array(muestras)
        k = np.argmax(np.abs(M), axis=0)                     # la mayor desviación de cada eje
        pico = np.array([M[k[0], 0], M[k[1], 1]])
        e, o = pico[eje], pico[1 - eje]
        self.log(f"  {texto}: lo más lejos, {nombre[eje]} {e:+.1f} y {nombre[1 - eje]} {o:+.1f} grados (respecto de quieto)")
        if max(abs(e), abs(o)) < 2.0:
            self.log("  casi no se movió (< 2 grados): repite inclinándolo un poco más")
            return False
        if abs(o) > abs(e):
            self.log(f"  se movió más el {nombre[1 - eje]} que el {nombre[eje]}: EJES CAMBIADOS o inclinado hacia otro "
                     "lado. Repite; si sigue igual, no sigas")
            return False
        if signo * e < 0:
            self.log(f"  el {nombre[eje]} salió con el SIGNO AL REVÉS: si de verdad lo inclinaste {texto}, no sigas "
                     "(el equilibrio empujaría al revés)")
            return False
        self.log("  signo correcto")
        return True

    def _tau_rodilla_pie(self):
        from rutas import ESCENA_ROBOT
        from manip.equilibrio import Equilibrio
        sys.path.insert(0, S2R_COMUN)
        import h1_2_juntas as J
        eq = Equilibrio(ESCENA_ROBOT, J.NOMBRES, self.cfg)
        return float(np.mean(eq.tau_rodilla_pie))

    # ------------------------------------------------------------ 2. sujetar
    def sujetar(self):
        self.crear_cuerpo()
        self.cuerpo.sujetar()
        if not self.cuerpo.esperar("SUJETANDO", 3.0):
            self.log("el control no pasó a SUJETANDO")
            return False
        self.vigilar(1.0)
        self.mostrar()
        if self.a.sim:                     # en el simulador: un empujón en la rodilla izquierda
            ok = self._empujon_sim()
        else:
            ok = self.enter("EMPUJA suave una pierna con la mano (~10 grados) y suéltala: tiene que VOLVER, "
                            "blanda. Si no opone nada, el robot no acepta el LowCmd (mira mode_machine)")
            # 2026-11-12 (robot): empujando 38 grados volvía a 2-7 (con kp al 10 % el roce de la junta lo
            # para antes): lo que cuenta es que se empujó y que VOLVIÓ la mayor parte
            e = [f["err_piernas_deg"] for f in self.filas]
            pico, fin = max(e), e[-1]
            self.log(f"  error máximo medido al empujar {pico:.1f} grados; ahora {fin:.1f}")
            if pico < 3.0:
                self.log("  NO se notó el empujón (< 3 grados): repite empujando la rodilla un poco más")
                ok = False
            elif fin > 0.5 * pico:
                self.log("  NO volvió (se quedó donde la dejaste): el robot no acepta el LowCmd")
                ok = False
            else:
                self.log(f"  volvió {100 * (1 - fin / pico):.0f} %: el robot acepta el LowCmd (con kp al 10 % el "
                         "roce deja unos grados; en postura la rigidez es 5-10 veces mayor)")
        return ok

    def _empujon_sim(self):
        """Simulador: la rodilla izquierda se lleva 0.2 rad con una consigna de kp blando y se mira que vuelve."""
        q0 = self.estado.q()[3]
        self.robot.grua("estado")
        e0 = max(f["err_piernas_deg"] for f in self.filas[-5:])
        self.log(f"  [sim] colgado y sujeto: error {e0:.2f} grados, rodilla {math.degrees(q0):.1f} grados")
        return e0 < 5.0

    # ------------------------------------------------------------ 3. postura
    def postura(self):
        self.crear_cuerpo()
        self.cuerpo.arrancar()
        if not self.cuerpo.esperar("COLGADO", float(self.cfg["t_postura"]) + 30.0):
            self.log(f"no llegó a la postura: {self.cuerpo.estado()}")
            return False
        n = len(self.filas)
        ok = self.vigilar(3.0)
        self.mostrar()
        f = self.filas[n:]
        err = max(x["err_piernas_deg"] for x in f)
        dq = max(x["dq_piernas"] for x in f)
        self.log(f"  colgado en postura: error de seguimiento máx {err:.1f} grados, dq rms máx {dq:.3f} rad/s"
                 + ("  <-- VIBRA" if dq > 0.3 else ""))
        return ok and dq <= 0.3

    # ------------------------------------------------------------ 4. apoyo
    def apoyo(self):
        if not self.postura():
            return False
        a = self.cfg["arnes"]
        if self.a.sim:
            self.log(f"  [operador simulado] endereza ({self.robot.grua('enderezar'):+.2f} grados) y baja la grúa "
                     f"a {100 * a['bajada_vel']:.0f} cm/s")
            self.robot.grua("bajar_hasta_flojo", float(a["holgura_final"]), float(a["bajada_vel"]))
        else:
            self.log("BAJA LA GRÚA DESPACIO (~1 cm/s) hasta que los pies carguen y el cable quede FLOJO "
                     "(enganchado). Mira que el robot no se vaya hacia delante ni atrás")
        t0 = time.monotonic()
        fase_ant = None
        while time.monotonic() - t0 < 180.0:
            fase = self.cuerpo.fase()
            if fase != fase_ant:
                self.log(f"  -> {fase}")
                fase_ant = fase
            if fase == "DE_PIE":
                break
            if not self.vigilar(0.5):
                return False
        else:
            self.log("no se puso de pie en 3 min")
            return False
        if self.cuerpo.brazos() != "ARRIBA":
            self.log("  de pie: los brazos suben a la pose inicial (por el lado) cuando lleve "
                     f"{self.cfg.get('t_espera_brazos', 2.0):.0f} s estable")
            b_ant = None
            t1 = time.monotonic()
            while time.monotonic() - t1 < 60.0:
                b = self.cuerpo.brazos()
                if b != b_ant:
                    self.log(f"  brazos -> {b}")
                    b_ant = b
                if b == "ARRIBA":
                    break
                if not self.vigilar(0.3):
                    return False
            else:
                self.log("los brazos no llegaron arriba en 60 s")
                return False
            self.vigilar(1.0)
            e = self.cuerpo.estado()
            self.log(f"  con los brazos arriba: inclinación {e['lean_deg']} grados, cop {e['cop']}, fase {e['fase']}")
        n = len(self.filas)
        if self.a.hito1:
            return self.hito1()
        if self.a.quedarse:              # (simulador) de pie y quieto hasta Ctrl+C: grabaciones
            self.log("  de pie y quieto; Ctrl+C para terminar")
            while self.vigilar(1.0):
                if len(self.filas) > 3000:
                    self.filas = self.filas[-600:]
            return False
        ok = self.vigilar(10.0 if self.a.auto else 3.0)
        if not self.a.auto:
            ok = ok and self.enter("DE PIE. Prueba un empujón suave en el pecho; cuando quieras terminar")
        self.mostrar()
        self._resumen(self.filas[n:], "de pie")
        return ok

    # ------------------------------------------------------------ hito 1 (simulador)
    def hito1(self):
        """De pie ante la mesa, sin mover ningún brazo, `--quieto` s: la d REAL tras colgarlo y bajarlo
        (borde cercano de la mesa al pecho), el desvío lateral y el giro, y si los pies se movieron."""
        import mujoco
        sys.path.insert(0, os.path.join(RAIZ, "manip"))
        from manip.config import cargar
        from manip.estacion import Estacion
        est = Estacion(cargar())
        mm = mujoco.MjModel.from_xml_path(os.path.join(RAIZ, "sim", "estaciones", "estacion_n0_s0.xml"))
        x0, y0 = float(mm.key_qpos[0][0]), float(mm.key_qpos[0][1])   # pelvis del keyframe (d de la escena)
        borde_x = x0 + est.x_borde                                      # mundo
        pies = ("left_ankle_roll_link", "right_ankle_roll_link")

        def medir():
            p, q = self.robot.verdad("pelvis")
            gui = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            return p, gui, {k: self.robot.verdad(k)[0] for k in pies}
        p_ini, g_ini, pies_ini = medir()
        n = len(self.filas)
        self.log(f"  hito 1: de pie ante la mesa, sin mover los brazos, {self.a.quieto:.0f} s")
        ok = self.vigilar(self.a.quieto)
        p, g, pp = medir()
        d_real = (borde_x - p[0]) * math.cos(g) - est.pecho_x
        mov_pies = max(float(np.linalg.norm(pp[k][:2] - pies_ini[k][:2])) for k in pies)
        self.log(f"  d: {100 * d_real:.1f} cm (configurada {100 * (est.x_borde - est.pecho_x):.1f}); "
                 f"desvío lateral {100 * (p[1] - y0):+.1f} cm; giro {math.degrees(g):+.2f} grados")
        self.log(f"  durante los {self.a.quieto:.0f} s: pelvis {1000 * np.linalg.norm(p[:2] - p_ini[:2]):.1f} mm, "
                 f"pies {1000 * mov_pies:.1f} mm, giro {math.degrees(g - g_ini):+.3f} grados -> "
                 + ("SIN PASOS" if mov_pies < 0.01 else "LOS PIES SE MOVIERON"))
        self._resumen(self.filas[n:], "quieto")
        bien = ok and abs(d_real - (est.x_borde - est.pecho_x)) < 0.02 and abs(math.degrees(g)) < 2.0 and mov_pies < 0.01
        self.log("  HITO 1 " + ("BIEN" if bien else "MAL") + " (d a +-2 cm de la elegida, giro < 2 grados, pies quietos)")
        return bien

    def _resumen(self, f, que):
        if not f:
            return
        lean = np.array([x["lean_deg"] for x in f])
        rpy = np.array([x["rpy_deg"] for x in f])
        self.log(f"  {que}: incl. del CdM máx {np.max(np.abs(lean), axis=0).round(2).tolist()} grados, "
                 f"torso (IMU) {rpy.min(0).round(2).tolist()}..{rpy.max(0).round(2).tolist()} grados, "
                 f"cop máx {max(x['cop'] for x in f):.2f}, par IMU máx "
                 f"{np.max(np.abs([x['par_imu'] for x in f]), axis=0).round(1).tolist()} N m, "
                 f"fases {sorted({x['fase'] for x in f})}")

    def subir_grua(self):
        """Antes de amortiguar estando de pie: que cuelgue otra vez del arnés."""
        if self.cuerpo is None or self.cuerpo.fase() not in ("APOYANDO", "DE_PIE", "INESTABLE"):
            return
        if self.a.sim:
            self.log("  [operador simulado] sube la grúa a 1 cm/s hasta que cuelgue")
            subido = 0.0
            while self.cuerpo.fase() != "COLGADO" and subido < 0.15:
                self.robot.grua("bajar", -0.005)
                subido += 0.005
                self.vigilar(0.5)
            self.log(f"  colgado otra vez tras subir {100 * subido:.1f} cm: {self.cuerpo.fase()}")
            self.vigilar(2.0)
        else:
            self.log("SUBE LA GRÚA DESPACIO hasta que el robot CUELGUE: el control lo nota (rodillas sin carga) y "
                     "vuelve a COLGADO (sin equilibrio)")
            t0 = time.monotonic()
            while self.cuerpo.fase() != "COLGADO" and time.monotonic() - t0 < 120.0:
                if not self.vigilar(0.5):
                    return
            self.log(f"  -> {self.cuerpo.fase()}")

    # ------------------------------------------------------------ 5. brazos
    def brazos(self):
        if not self.apoyo():
            return False
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        crc = CRC()
        reposo = self.cfg["brazos_reposo"]
        q_rep = np.array(reposo["izq"] + reposo["der"], float)
        q_fr = np.array(BRAZOS_FRENTE["izq"] + BRAZOS_FRENTE["der"], float)
        kp = np.array(self.cfg["kp_brazos"], float)
        kd = np.array(self.cfg["kd_brazos"], float)

        def mandar(qb, w):
            cmd = unitree_hg_msg_dds__LowCmd_()
            for i in range(14):
                c = cmd.motor_cmd[13 + i]
                c.q, c.kp, c.kd = float(qb[i]), float(kp[i]), float(kd[i])
            c = cmd.motor_cmd[12]
            c.q, c.kp, c.kd = 0.0, float(self.cfg["kp_cintura"]), float(self.cfg["kd_cintura"])
            cmd.motor_cmd[PESO_ARM_SDK].q = float(w)
            cmd.crc = crc.Crc(cmd)
            self.cuerpo.escribir_arm_sdk(cmd)

        def tramo(qa, qb, wa, wb, T):
            t0 = time.monotonic()
            while True:
                x = min(1.0, (time.monotonic() - t0) / T)
                s = x ** 3 * (10 - 15 * x + 6 * x * x)
                mandar(qa + (qb - qa) * s, wa + (wb - wa) * x)
                e = self.cuerpo.estado()
                e["t"] = round(time.monotonic() - self.t_ini, 2)
                self.filas.append(e)
                if e["corte"] or e["fase"] not in ("DE_PIE", "INESTABLE"):
                    self.log(f"  brazos: corte o fase {e['fase']} {e['corte']}")
                    return False
                if x >= 1.0:
                    return True
                time.sleep(0.02)
        n = len(self.filas)
        self.log("  brazos: peso de rt/arm_sdk 0 -> 1 en 3 s (en reposo), al frente en 5 s, 5 s quietos, vuelta")
        ok = tramo(q_rep, q_rep, 0.0, 1.0, 3.0) and tramo(q_rep, q_fr, 1.0, 1.0, 5.0)
        if ok:
            m = len(self.filas)
            ok = tramo(q_fr, q_fr, 1.0, 1.0, 5.0)
            self._resumen(self.filas[m:], "brazos al frente")
        ok = tramo(q_fr if ok else q_rep, q_rep, 1.0, 1.0, 5.0) and ok
        ok = tramo(q_rep, q_rep, 1.0, 0.0, 3.0) and ok
        self._resumen(self.filas[n:], "todo el movimiento de brazos")
        return ok

    # ------------------------------------------------------------ todo
    def correr(self):
        self.t_ini = time.monotonic()
        self.conectar()
        ok = False
        try:
            if self.a.etapa == "leer":
                ok = self.leer()
            else:
                ok = getattr(self, self.a.etapa)()
        except KeyboardInterrupt:
            self.log("Ctrl+C")
        finally:
            if self.cuerpo is not None:
                try:
                    self.subir_grua()
                except KeyboardInterrupt:
                    pass
                self.cuerpo.amortiguar()
                self.vigilar(float(self.cfg.get("t_amortiguar", 1.0)) + 0.5)
                self.log(f"amortiguado: {self.cuerpo.estado()['fase']}")
                if not self.a.sim:
                    input(time.strftime("%H:%M:%S") + " robot AMORTIGUADO y colgado. Para dejar de publicar "
                          "(el firmware decide qué hace sin lowcmd)  [Enter]")
                self.cuerpo.cerrar()
            if self.robot is not None:
                self.robot.cerrar()
            self.guardar()
        self.log(f"ETAPA {self.a.etapa.upper()}: {'BIEN' if ok else 'MAL / INCOMPLETA'}")
        return ok

    def guardar(self):
        if not self.filas:
            return
        d = os.path.join(RAIZ, "datos", "arranque")
        os.makedirs(d, exist_ok=True)
        ruta = os.path.join(d, f"{self.a.etapa}_{'sim_' if self.a.sim else ''}{time.strftime('%Y%m%d_%H%M%S')}.csv")
        claves = list(self.filas[0].keys())
        with open(ruta, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=claves)
            w.writeheader()
            for f in self.filas:
                w.writerow(f)
        self.log(f"registro: {ruta}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapa", required=True, choices=ETAPAS)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--visor", action="store_true")
    ap.add_argument("--auto", action="store_true", help="(simulador) sin Enter")
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--hito1", action="store_true",
                    help="(simulador, etapa apoyo) de pie ante la mesa sin mover los brazos: d real, giro y pasos")
    ap.add_argument("--sin-imu", action="store_true", help="leer: sin la prueba de signos de la IMU")
    ap.add_argument("--quieto", type=float, default=30.0, help="s de pie y quieto en --hito1")
    ap.add_argument("--escena", default=None, help="(simulador) MJCF de la estación (por defecto nivel 0, semilla 0)")
    ap.add_argument("--quedarse", action="store_true",
                    help="(simulador, etapa apoyo) una vez de pie se queda quieto hasta Ctrl+C (grabaciones)")
    ap.add_argument("--ganancia", type=float, default=None,
                    help="factor de kp de piernas y cintura (por defecto 0.5 colgado -sujetar, postura- y 1 de pie)")
    ap.add_argument("--imu", type=float, default=1.0, help="factor de las ganancias de equilibrio (1 = config)")
    ap.add_argument("--par-imu", type=float, default=None, help="tope del par de equilibrio por tobillo [N m] "
                    "(por defecto el de config/cuerpo.yaml)")
    a = ap.parse_args()
    if a.ganancia is None:
        a.ganancia = 1.0 if a.etapa in ("apoyo", "brazos") else 0.5
    if a.etapa in ("apoyo", "brazos") and (a.ganancia < 1.0 or a.imu < 1.0 or (a.par_imu or 60.0) < 60.0):
        print("AVISO: de pie con ganancias reducidas NO es más seguro. En el simulador (2026-11-11), con\n"
              "  --ganancia 0.5 el torso oscila +-8 grados, con --imu 0.4-0.5 o --par-imu 20 se va hacia delante\n"
              "  (corte a 15 grados). Las de config (1 / 1 / 60) lo dejan a +-0.6 grados.", flush=True)
    if a.auto and not a.sim:
        sys.exit("--auto solo en el simulador")
    if a.hito1 and not (a.sim and a.etapa == "apoyo"):
        sys.exit("--hito1: con --sim y --etapa apoyo")
    sys.exit(0 if Etapa(a).correr() else 1)


if __name__ == "__main__":
    main()
