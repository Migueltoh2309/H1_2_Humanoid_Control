"""El H1-2 en MuJoCo sin ROS ni DDS, visto desde el programa IGUAL que el robot real (decisión del
2026-11-10: "todo MuJoCo, con los comandos propios del robot"):

  * rt/arm_sdk: `escribir_arm_sdk(cmd)` recibe el MISMO LowCmd_ de unitree_hg que el bloque
    BRAZO publicaría en el robot (q, dq, kp, kd, tau por motor y el peso de mezcla en
    motor_cmd[27].q), comprueba su CRC como el robot y lo mezcla con el control interno según
    el peso (RobotSimulado de h1_2_sim2real: la misma lógica que el simulador por DDS);
  * rt/lowstate: `suscribir_lowstate(cb)` entrega LowState_ de unitree_hg (motor_state q, dq,
    tau_est; imu_state quaternion, rpy, gyroscope, accelerometer) a `hz_lowstate`;
  * manos Inspire: `cliente_mano(lado)` devuelve un cliente con la interfaz de
    modbus_mini.Cliente (leer / escribir registros: ANGLE_SET, FORCE_SET, ANGLE_ACT 1546,
    FORCE_ACT 1582...) contra el mapa de registros de la mano simulada (ManoSim);
  * D435: `fotograma()` da color (cámara del MJCF con los intrínsecos del reto), profundidad
    NATIVA en el marco de IR1 e IR1, renderizados offscreen (EGL, GPU) a `hz_camara`;
  * FSM: 201 (de pie con el control interno sosteniendo la postura). Las piernas las sostiene
    un PD rígido: la política de marcha de Unitree no existe en MuJoCo.

EL ROBOT VA EN SU PROPIO PROCESO, como el robot real es otra máquina: la física a 500 Hz, la cámara
y las manos no comparten el GIL con el programa. En un solo proceso la planificación (RRT, IK)
frenaba la física hasta 0.55 s y el vigilante paraba por "rt/lowstate parado" (2026-11-10). El
programa y el robot se hablan por memoria compartida (órdenes, estado, imágenes, verdad) y por una
tubería (registros de las manos, como el Modbus TCP del robot).

Solo simulador (no se usa en el robot): `verdad()` / `poner_cuerpo()` (verdad de terreno para las
métricas y el instructor del nivel 3) y `tapar_camara()` (hito 3). La física va a TIEMPO REAL.
"""
import math
import multiprocessing as mp
import os
import sys
import threading
import time
from multiprocessing import shared_memory

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
_S2R = os.path.normpath(os.path.join(AQUI, "..", "..", "..", "h1_2_sim2real"))
for _p in (os.path.join(_S2R, "src", "h1_2_sim2real"), os.path.join(_S2R, "comun")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("H12_S2R_COMUN", os.path.join(_S2R, "comun"))

N = 27                   # motores
PESO_ARM_SDK = 27        # motor_cmd[27].q = peso de mezcla de rt/arm_sdk
FSM_DE_PIE = 201
PIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def _campos(nb):
    return [("arm_t", 1), ("arm_q", N), ("arm_dq", N), ("arm_kp", N), ("arm_kd", N), ("arm_tau", N), ("arm_w", 1),
            ("est_n", 1), ("q", N), ("dq", N), ("tau", N), ("quat", 4), ("rpy", 3), ("gyro", 3), ("acc", 3),
            ("verdad", 7 * nb), ("t_sim", 1), ("retraso", 1),
            ("vivo", 1), ("listo", 1), ("tapada", 1), ("cam_n", 1), ("cam_t", 1), ("cam_K", 18),
            ("lc_t", 1), ("lc_q", N), ("lc_dq", N), ("lc_kp", N), ("lc_kd", N), ("lc_tau", N), ("lc_mode", N),
            ("arnes_carga", 1), ("arnes_holgura", 1), ("arnes_on", 1), ("cam_pausa", 1)]

LC = ("lc_t", "lc_q", "lc_dq", "lc_kp", "lc_kd", "lc_tau", "lc_mode")
AMORT_FIRMWARE = 8.0       # modo debug sin rt/lowcmd: motores amortiguados [N m s/rad] (referencia h1_2_sim_mujoco)
MASA_TORSO = 27.789        # torso_link con las dos baterías [kg] (URDF de Unitree: 17.789; referencia h1_2_sim_mujoco)


class _Memoria:
    """Bloques de memoria compartida: un vector float64 con los campos y las tres imágenes."""

    def __init__(self, nb, w, h, nombres=None):
        self.campos = _campos(nb)
        n = sum(k for _, k in self.campos)
        tam = {"f": 8 * n, "color": h * w * 3, "prof": 4 * h * w, "ir": h * w}
        crear = nombres is None
        self.shm = {k: (shared_memory.SharedMemory(create=True, size=v) if crear else
                        shared_memory.SharedMemory(name=nombres[k])) for k, v in tam.items()}
        self.f = np.ndarray((n,), np.float64, self.shm["f"].buf)
        if crear:
            self.f[:] = 0.0
        self.v, o = {}, 0
        for nombre, k in self.campos:
            self.v[nombre] = self.f[o:o + k]
            o += k
        self.color = np.ndarray((h, w, 3), np.uint8, self.shm["color"].buf)
        self.prof = np.ndarray((h, w), np.float32, self.shm["prof"].buf)
        self.ir = np.ndarray((h, w), np.uint8, self.shm["ir"].buf)

    def nombres(self):
        return {k: s.name for k, s in self.shm.items()}

    def cerrar(self, borrar=False):
        self.v = self.f = self.color = self.prof = self.ir = None
        for s in self.shm.values():
            s.close()
            if borrar:
                try:
                    s.unlink()
                except FileNotFoundError:
                    pass


def escribir_lowcmd_mem(v, cerrojo, cmd):
    """Copia un LowCmd_ (ya con el CRC comprobado) a la memoria del robot simulado."""
    mc = cmd.motor_cmd
    vals = {"lc_q": [mc[i].q for i in range(N)], "lc_dq": [mc[i].dq for i in range(N)],
            "lc_kp": [mc[i].kp for i in range(N)], "lc_kd": [mc[i].kd for i in range(N)],
            "lc_tau": [mc[i].tau for i in range(N)], "lc_mode": [mc[i].mode for i in range(N)]}
    with cerrojo:
        for k, x in vals.items():
            v[k][:] = x
        v["lc_t"][0] = time.monotonic()


# ====================================================================== proceso del robot
def _hijo(modelo, nombres, cuerpos, w, h, cerrojo, conn, hz_camara, camara, visor, debug, arnes, alto_colgado,
          masa_torso, sostener_inicio=False, arnes_sentado=None, grabar=None):
    import mujoco
    from h1_2_sim2real.robot_simulado import RobotSimulado, info_camara
    sys.path.insert(0, AQUI)
    from arnes import Arnes, VELOCIDAD

    class RobotDebug(RobotSimulado):
        """El robot en modo debug (L2+R2): solo rt/lowcmd de cuerpo entero; mientras no llega (o si
        deja de llegar 100 ms), el firmware deja los motores amortiguados."""

        recibido = False

        def _comando(self, ahora, c):
            r = super()._comando(ahora, c)
            if r is not None:
                self.recibido = True
            elif sostener_inicio and not self.recibido:
                # los operadores (grúa) lo sostienen en la postura de arranque hasta el PRIMER
                # rt/lowcmd; desde entonces, debug de verdad (sin órdenes: amortiguado)
                self.modo_robot = "ai"
                r = super()._comando(ahora, c)
                self.modo_robot = "debug"
                self.fuente = "sostenido"
                return r
            if r is None:
                self.fuente = "amortiguado"
                return (self.data.qpos[self.qadr].copy(), np.zeros(N), np.zeros(N), np.full(N, AMORT_FIRMWARE),
                        np.zeros(N), np.ones(N, dtype=bool))
            return r

    mem = _Memoria(len(cuerpos), w, h, nombres)
    v = mem.v
    sim = (RobotDebug(modelo, modo_robot="debug", log=lambda *a: None) if debug
           else RobotSimulado(modelo, log=lambda *a: None))
    m, d = sim.model, sim.data
    if masa_torso:
        m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")] = masa_torso
    arn = None
    if arnes_sentado is not None:
        # SENTADO en el banco (la postura del keyframe), como al encender en modo debug: brazos
        # colgando (amortiguados) y el arnés enganchado al cuello con el cable algo flojo; la grúa
        # lo endereza recogiendo cable (grua('bajar', -m))
        arn = Arnes(mujoco, m, d)
        with sim.cerrojo:
            d.qpos[np.asarray(sim.qadr)[13:]] = np.asarray(arnes_sentado["brazos"], float)
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            arn.enganchar(-float(arnes_sentado.get("holgura", 0.0)))
    elif arnes:
        arn = Arnes(mujoco, m, d)
        with sim.cerrojo:
            d.qpos[2] += alto_colgado[0]       # colgado de la grúa, los pies por encima del suelo
            d.qpos[0] += alto_colgado[1]       # adelantado lo que retrocede al colgar y aterrizar
            # como el robot real al encender en modo debug: los brazos colgando (amortiguados)
            colg = np.array([0.0, 0.15, 0.0, 1.5, 0.0, 0.0, 0.0])
            d.qpos[np.asarray(sim.qadr)[13:]] = np.concatenate([colg, colg * [1, -1, -1, 1, -1, 1, -1]])
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            arn.colgar()
    bajada = {"objetivo": None}                # la grúa bajando (operador): holgura final [m]
    # empujones con el ratón desde el visor (que dibuja SU copia de mjData): se suman en la física
    empuje = {"nuevo": np.zeros((m.nbody, 6)), "puesto": np.zeros((m.nbody, 6))}
    bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, c) for c in cuerpos]

    def publicar_estado():
        q, dq, tau = sim.estado_motores()
        quat, rpy, gyro, acc = sim.imu()
        v["est_n"][0] += 1                     # impar: escribiendo (seqlock)
        v["q"][:], v["dq"][:], v["tau"][:] = q, dq, tau
        v["quat"][:], v["rpy"][:], v["gyro"][:], v["acc"][:] = quat, rpy, gyro, acc
        ver = v["verdad"].reshape(-1, 7)
        for i, b in enumerate(bid):
            if b >= 0:
                ver[i, :3] = d.xpos[b]
                ver[i, 3:] = d.xquat[b]
        v["est_n"][0] += 1

    graba = {"t": [], "qpos": [], "arnes": []}      # grabar: para los vídeos (herramientas de cada tarea)
    paso_graba = max(1, int(round(1.0 / (30.0 * sim.dt))))

    def fisica():
        dt = sim.dt
        c = {"lc_t": np.array([-1e9])}
        for k in ("lc_q", "lc_dq", "lc_kp", "lc_kd", "lc_tau", "lc_mode"):
            c[k] = np.zeros(N)
        # rt/lowcmd: el instante de llegada en el reloj del robot (monotonic, como el de arm_sdk)
        t0 = time.monotonic()
        k = 0
        while v["vivo"][0] > 0:
            with cerrojo:
                for kk in ("arm_t", "arm_q", "arm_dq", "arm_kp", "arm_kd", "arm_tau", "arm_w") + (LC if debug else ()):
                    c[kk] = v[kk].copy()
            if visor:
                with sim.cerrojo:
                    nuevo = empuje["nuevo"].copy()
                    delta = nuevo - empuje["puesto"]
                    d.xfrc_applied[:] += delta
                    empuje["puesto"] = nuevo
                    if arn is not None and arn._total is not None:
                        arn._total = arn._total + delta[arn.torso]   # sigue reconociendo su fuerza
            if arn is not None:
                # con el cerrojo de mj_step: mj_objectVelocity usa la pila de mjData y el visor
                # (mj_copyDataVisual) se caía si coincidían ("stack is in use")
                with sim.cerrojo:
                    if bajada["objetivo"] is not None:          # el operador baja la grúa
                        if arn.holgura() < bajada["objetivo"]:
                            arn.bajar(bajada["vel"] * dt)
                        else:
                            bajada["objetivo"] = None
                    arn.aplicar(dt)
                v["arnes_carga"][0], v["arnes_holgura"][0] = arn.carga(), min(arn.holgura(), 9.0)
                v["arnes_on"][0] = 1.0 if (arn.enganchado and bajada["objetivo"] is None) else (2.0 if arn.enganchado else 0.0)
            sim.paso(time.monotonic(), c)
            k += 1
            if grabar and k % paso_graba == 0:
                graba["t"].append(time.monotonic())
                graba["qpos"].append(d.qpos.copy())
                graba["arnes"].append([*arn.pulley, arn.largo, float(arn.enganchado), arn.tension]
                                      if arn is not None and arn.pulley is not None else [np.nan] * 6)
            v["t_sim"][0] = k * dt
            if k % 2 == 0:
                publicar_estado()
            adelanto = (t0 + k * dt) - time.monotonic()
            if adelanto > 0:
                time.sleep(adelanto)
            elif adelanto < -0.05:            # retrasada: no recupera de golpe
                v["retraso"][0] = max(v["retraso"][0], -adelanto)
                t0 = time.monotonic() - k * dt

    def d435():
        dc = mujoco.MjData(m)
        cams = {n: info_camara(m, n) for n in ("robot_rgbd_camera", "robot_ir_left")}
        rend = {}
        for cc in cams.values():
            if (cc["w"], cc["h"]) not in rend:
                rend[(cc["w"], cc["h"])] = mujoco.Renderer(m, height=cc["h"], width=cc["w"])

        def K(cc):
            f = cc["h"] / 2 / math.tan(math.radians(cc["fovy"]) / 2)
            return [f, 0, cc["w"] / 2, 0, f, cc["h"] / 2, 0, 0, 1.0]
        v["cam_K"][:] = K(cams["robot_rgbd_camera"]) + K(cams["robot_ir_left"])
        cc, ci = cams["robot_rgbd_camera"], cams["robot_ir_left"]
        periodo = 1.0 / hz_camara
        t_sig = time.monotonic()
        while v["vivo"][0] > 0:
            if v["cam_pausa"][0] > 0:         # sin renderizar (no quita CPU a la física)
                time.sleep(0.05)
                t_sig = time.monotonic()
                continue
            with sim.cerrojo:
                dc.qpos[:] = d.qpos
            mujoco.mj_forward(m, dc)
            r = rend[(cc["w"], cc["h"])]
            r.disable_depth_rendering()
            r.update_scene(dc, camera=cc["id"])
            color = r.render()
            r = rend[(ci["w"], ci["h"])]
            r.update_scene(dc, camera=ci["id"])
            rgb_ir = r.render()
            ir = ((rgb_ir[..., 0].astype(np.uint16) * 77 + rgb_ir[..., 1].astype(np.uint16) * 150
                   + rgb_ir[..., 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)
            r.enable_depth_rendering()
            r.update_scene(dc, camera=ci["id"])
            prof = r.render().astype(np.float32)
            r.disable_depth_rendering()
            if v["tapada"][0] > 0:      # una mano sobre el objetivo: casi negro y sin profundidad
                color = np.clip(12 + 3 * np.random.randn(*color.shape), 0, 255).astype(np.uint8)
                ir = np.clip(12 + 3 * np.random.randn(*ir.shape), 0, 255).astype(np.uint8)
                prof = np.zeros_like(prof)
            v["cam_n"][0] += 1                  # impar: escribiendo
            mem.color[:], mem.prof[:], mem.ir[:] = color, prof, ir
            v["cam_t"][0] = time.monotonic()
            v["cam_n"][0] += 1
            t_sig += periodo
            time.sleep(max(0.0, t_sig - time.monotonic()))
        for r in rend.values():
            r.close()

    def ver():
        """El visor dibuja una COPIA de mjData: con la de la física, sync() (mj_copyDataVisual) se caía
        a veces con "stack is in use" y además ponía xfrc_applied a 0 (el arnés empujaba al revés)."""
        import mujoco.viewer
        dv = mujoco.MjData(m)
        with sim.cerrojo:
            dv.qpos[:], dv.qvel[:], dv.time = d.qpos, d.qvel, d.time
        mujoco.mj_forward(m, dv)
        try:
            vw = mujoco.viewer.launch_passive(m, dv, show_left_ui=False, show_right_ui=False)
        except Exception as e:
            print(f"sin visor de MuJoCo: {e}", flush=True)
            return
        with vw.lock():
            vw.cam.lookat[:] = [0.30, 0.0, 1.0]
            vw.cam.distance, vw.cam.azimuth, vw.cam.elevation = 2.1, 215.0, -24.0
        while v["vivo"][0] > 0 and vw.is_running():
            with sim.cerrojo:
                dv.qpos[:], dv.qvel[:], dv.time = d.qpos, d.qvel, d.time
                dv.ctrl[:] = d.ctrl
                if arn is not None:
                    vw.user_scn.ngeom = 0
                    arn.dibujar(vw.user_scn)
            mujoco.mj_forward(m, dv)               # contactos y fuerzas para dibujar, en la copia
            dv.xfrc_applied[:] = 0.0
            vw.sync()                              # aplica el empujón del ratón a dv.xfrc_applied
            empuje["nuevo"] = dv.xfrc_applied.copy()
            time.sleep(1 / 30)
        vw.close()

    publicar_estado()
    hilos = [threading.Thread(target=fisica, daemon=True)]
    if camara:
        hilos.append(threading.Thread(target=d435, daemon=True))
    if visor:
        hilos.append(threading.Thread(target=ver, daemon=True))
    for t in hilos:
        t.start()
    v["listo"][0] = 1
    # registros de las manos y órdenes de la verdad de terreno (solo sim), por la tubería
    while v["vivo"][0] > 0:
        if not conn.poll(0.2):
            continue
        try:
            op, *args = conn.recv()
        except (EOFError, OSError):
            break
        try:
            if op == "leer":
                r = sim.manos[args[0]].leer(args[1], args[2])
            elif op == "escribir":
                sim.manos[args[0]].escribir(args[1], args[2])
                r = True
            elif op == "poner":
                r = sim.poner_cuerpo(*args)
            elif op == "grua":
                sub = args[0]
                if arn is None:
                    r = None
                elif sub == "bajar_hasta_flojo":          # holgura final [m], velocidad [m/s]
                    bajada["vel"] = float(args[2]) if len(args) > 2 else VELOCIDAD
                    bajada["objetivo"] = float(args[1])
                    r = True
                elif sub == "bajar":
                    arn.bajar(float(args[1]))
                    r = True
                elif sub == "enderezar":
                    # el operador gira el robot colgado para que los pies caigan sobre sus marcas: la
                    # guiñada de la base a 0 (al llevar las piernas a la postura de pie colgado, la
                    # reacción lo gira 0.1-2.5 grados sobre el cable)
                    with sim.cerrojo:
                        w, x, y, z = d.qpos[3:7]
                        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                        c, s_ = math.cos(-yaw / 2), math.sin(-yaw / 2)
                        qz = np.array([c, 0.0, 0.0, s_])
                        q = np.array([w, x, y, z])
                        d.qpos[3:7] = [qz[0] * q[0] - qz[3] * q[3], qz[0] * q[1] - qz[3] * q[2],
                                       qz[0] * q[2] + qz[3] * q[1], qz[0] * q[3] + qz[3] * q[0]]
                        d.qvel[3:6] = 0.0
                        mujoco.mj_forward(m, d)
                    r = math.degrees(yaw)
                elif sub == "desplazar_polea":          # (dx, dy) m: la grúa no está justo encima del robot
                    with sim.cerrojo:
                        arn.pulley = arn.pulley + np.array([float(args[1]), float(args[2]), 0.0])
                    r = arn.pulley.tolist()
                elif sub == "soltar":
                    arn.soltar()
                    r = True
                else:
                    r = (arn.carga(), arn.holgura(), arn.enganchado)
            elif op == "contactos":
                r = [(p.tolist(), f, b1, b2) for p, f, b1, b2 in sim.contactos(*args)]
            else:
                r = None
            conn.send(("ok", r))
        except Exception as e:      # noqa: BLE001
            conn.send(("error", repr(e)))
    for t in hilos:
        t.join(timeout=2.0)
    if grabar and graba["t"]:
        np.savez_compressed(grabar, t=np.array(graba["t"]), qpos=np.array(graba["qpos"]),
                            arnes=np.array(graba["arnes"], float))
    mem.cerrar()


# ====================================================================== lado del programa
class ClienteManoLocal:
    """La interfaz de modbus_mini.Cliente contra la mano simulada (en el proceso del robot): los
    valores pasan por 16 bits como en el cable (con o sin signo)."""

    def __init__(self, robot, lado):
        self.robot, self.lado = robot, lado

    def conectar(self):
        pass

    def cerrar(self):
        pass

    def leer(self, direccion, n, con_signo=True):
        vals = [int(x) & 0xFFFF for x in self.robot._rpc("leer", self.lado, direccion, n)]
        return [x - 0x10000 if (con_signo and x >= 0x8000) else x for x in vals]

    def escribir(self, direccion, valores):
        self.robot._rpc("escribir", self.lado, direccion, [int(x) & 0xFFFF for x in valores])


class RobotMujoco:
    def __init__(self, modelo, hz_lowstate=200.0, hz_camara=15.0, camara=True, visor=False, log=print, debug=False,
                 arnes=False, alto_colgado=0.05, masa_torso=MASA_TORSO, adelanto_x=0.0, cuerpos_extra=(),
                 sostener_inicio=False, arnes_sentado=None, grabar=None):
        """`cuerpos_extra`: más cuerpos con verdad de terreno (p. ej. las teclas del piano).
        `sostener_inicio` (modo debug): hasta el primer rt/lowcmd, el robot se sostiene en la postura
        de arranque (los operadores con la grúa) en vez de quedar amortiguado (p. ej. sentado).
        `arnes_sentado` = {"brazos": 14 ángulos, "holgura": m}: el robot sentado (keyframe) con los
        brazos colgando y el arnés enganchado al cuello con esa holgura (sin colgarlo).
        `grabar` = ruta .npz: al cerrar, el qpos entero a 30 Hz (con el instante, reloj monotonic) y el
        estado del arnés (polea xyz, largo, enganchado, tensión), para hacer vídeos."""
        import mujoco
        self.log = log
        mm = mujoco.MjModel.from_xml_path(modelo)
        cid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_CAMERA, "robot_rgbd_camera")
        w, h = (int(x) for x in mm.cam_resolution[cid])
        libres = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, int(mm.jnt_bodyid[j])) for j in range(mm.njnt)
                  if mm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.cuerpos = list(dict.fromkeys(libres + ["pelvis", *PIES] + list(cuerpos_extra)))
        self._libres = [c for c in libres if c != "pelvis"]
        self.idx = {c: i for i, c in enumerate(self.cuerpos)}
        self.mem = _Memoria(len(self.cuerpos), w, h)
        v = self.mem.v
        v["vivo"][0] = 1
        v["arm_t"][0] = -1e9
        ctx = mp.get_context("spawn")
        self.cerrojo = ctx.Lock()
        self.conn, hijo = ctx.Pipe()
        self.cerrojo_rpc = threading.Lock()
        self.proc = ctx.Process(target=_hijo, name="robot_mujoco", daemon=True,
                                args=(modelo, self.mem.nombres(), self.cuerpos, w, h, self.cerrojo, hijo,
                                      hz_camara, camara, visor, debug, arnes, (alto_colgado, adelanto_x), masa_torso,
                                      sostener_inicio, arnes_sentado, grabar))
        self.debug, self.arnes = debug, arnes or arnes_sentado is not None
        self.cuerpo = None              # modo debug: el control de cuerpo (manip/cuerpo.py) que recibe arm_sdk
        self.proc.start()
        t0 = time.monotonic()
        while v["listo"][0] == 0:
            if not self.proc.is_alive() or time.monotonic() - t0 > 60:
                raise RuntimeError("el proceso del robot simulado no arranca")
            time.sleep(0.05)
        self.vivo = True
        self.n_arm_sdk = self.n_crc_mal = 0
        self.subs = []
        self.hz_lowstate = float(hz_lowstate)
        self.tick = 0
        try:
            from unitree_sdk2py.utils.crc import CRC
            self.crc = CRC()
        except Exception:           # sin el SDK no se comprueba el CRC
            self.crc = None
        self.hilo = threading.Thread(target=self._lowstate_bucle, daemon=True, name="lowstate")
        self.hilo.start()

    # ------------------------------------------------------------------ rt/arm_sdk
    def escribir_lowcmd(self, cmd):
        """Un LowCmd_ de unitree_hg, como ChannelPublisher('rt/lowcmd').Write(cmd) (modo debug)."""
        if self.crc is not None and int(cmd.crc) != int(self.crc.Crc(cmd)):
            self.n_crc_mal += 1
            return
        escribir_lowcmd_mem(self.mem.v, self.cerrojo, cmd)

    def nombres_memoria(self):
        """Para que otro proceso (el control de cuerpo) lea rt/lowstate y escriba rt/lowcmd."""
        return self.mem.nombres(), len(self.cuerpos), self.mem.color.shape[1], self.mem.color.shape[0]

    def grua(self, *args):
        """Solo simulador: el operador de la grúa ('bajar_hasta_flojo', holgura, vel) / ('bajar', m) /
        ('soltar',) / ('estado',) -> (carga, holgura, enganchada)."""
        return self._rpc("grua", *args)

    def escribir_arm_sdk(self, cmd):
        """Un LowCmd_ de unitree_hg, como ChannelPublisher('rt/arm_sdk').Write(cmd). En modo debug no
        hay control interno de Unitree: lo recibe nuestro control de cuerpo (manip/cuerpo.py)."""
        if self.cuerpo is not None:
            return self.cuerpo.escribir_arm_sdk(cmd)
        if self.crc is not None and int(cmd.crc) != int(self.crc.Crc(cmd)):
            self.n_crc_mal += 1          # el robot descarta los mensajes con el CRC mal
            return
        mc = cmd.motor_cmd
        q = [mc[i].q for i in range(N)]
        dq = [mc[i].dq for i in range(N)]
        kp = [mc[i].kp for i in range(N)]
        kd = [mc[i].kd for i in range(N)]
        tau = [mc[i].tau for i in range(N)]
        v = self.mem.v
        with self.cerrojo:
            v["arm_q"][:], v["arm_dq"][:], v["arm_kp"][:], v["arm_kd"][:], v["arm_tau"][:] = q, dq, kp, kd, tau
            v["arm_w"][0] = float(mc[PESO_ARM_SDK].q)
            v["arm_t"][0] = time.monotonic()
        self.n_arm_sdk += 1

    # ------------------------------------------------------------------ rt/lowstate
    def suscribir_lowstate(self, cb):
        self.subs.append(cb)

    def _leer_estado(self):
        v = self.mem.v
        while True:
            n0 = v["est_n"][0]
            if int(n0) % 2:
                time.sleep(0.0002)
                continue
            out = {k: v[k].copy() for k in ("q", "dq", "tau", "quat", "rpy", "gyro", "acc")}
            if v["est_n"][0] == n0:
                return out

    def _lowstate_bucle(self):
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
        periodo = 1.0 / self.hz_lowstate
        t_sig = time.monotonic()
        while self.vivo:
            if not self.proc.is_alive():
                self.log("el proceso del robot simulado ha terminado")
                break
            e = self._leer_estado()
            s = unitree_hg_msg_dds__LowState_()
            for i in range(N):
                ms = s.motor_state[i]
                ms.q, ms.dq, ms.tau_est, ms.motorstate = float(e["q"][i]), float(e["dq"][i]), float(e["tau"][i]), 0
            s.imu_state.quaternion = [float(x) for x in e["quat"]]
            s.imu_state.rpy = [float(x) for x in e["rpy"]]
            s.imu_state.gyroscope = [float(x) for x in e["gyro"]]
            s.imu_state.accelerometer = [float(x) for x in e["acc"]]
            s.mode_machine = 6          # H1-2 del laboratorio (rt/lowstate real, 2026-11-11)
            self.tick += 1
            s.tick = self.tick
            for cb in self.subs:
                cb(s)
            t_sig += periodo
            time.sleep(max(0.0, t_sig - time.monotonic()))

    def fsm(self):
        if self.cuerpo is not None:
            return self.cuerpo.fsm()
        return None if self.debug else FSM_DE_PIE

    @property
    def t_sim(self):
        return float(self.mem.v["t_sim"][0])

    @property
    def retraso_max(self):
        return float(self.mem.v["retraso"][0])

    # ------------------------------------------------------------------ D435
    def fotograma(self, timeout=3.0, despues_de=None):
        """El último fotograma renderizado después de `despues_de` (Fotograma de manip.tipos)."""
        from manip.tipos import Fotograma
        v = self.mem.v
        t0 = time.monotonic()
        despues_de = t0 if despues_de is None else despues_de
        while time.monotonic() - t0 < timeout:
            n0 = v["cam_n"][0]
            if int(n0) % 2 == 0 and n0 > 0 and v["cam_t"][0] > despues_de:
                t = float(v["cam_t"][0])
                color, prof, ir = self.mem.color.copy(), self.mem.prof.copy(), self.mem.ir.copy()
                K = v["cam_K"].copy()
                if v["cam_n"][0] == n0:
                    return Fotograma(t=t, color=color, prof=prof, K_color=K[:9].reshape(3, 3),
                                     K_prof=K[9:].reshape(3, 3), ir=ir)
            time.sleep(0.003)
        return None

    def edad_camara(self):
        return time.monotonic() - float(self.mem.v["cam_t"][0])

    edad = edad_camara          # interfaz de las fuentes de imagen (manip/fuentes.py)

    def pausar_camara(self, si=True):
        """Solo simulador: deja de renderizar la D435 (cuando no hace falta, la física va más holgada)."""
        self.mem.v["cam_pausa"][0] = 1.0 if si else 0.0

    def tapar_camara(self, si=True):
        self.mem.v["tapada"][0] = 1.0 if si else 0.0

    # ------------------------------------------------------------------ manos
    def _rpc(self, op, *args):
        with self.cerrojo_rpc:
            self.conn.send((op, *args))
            if not self.conn.poll(5.0):
                raise TimeoutError(f"el robot simulado no responde ({op})")
            est, r = self.conn.recv()
        if est != "ok":
            raise RuntimeError(r)
        return r

    def cliente_mano(self, lado):
        return ClienteManoLocal(self, lado)

    # ------------------------------------------------------------------ verdad (solo sim)
    def verdad(self, cuerpo):
        """(pos, quat wxyz) de un cuerpo en el mundo (marco suelo)."""
        i = self.idx.get(cuerpo)
        if i is None:
            return None
        v = self.mem.v
        while True:
            n0 = v["est_n"][0]
            if int(n0) % 2:
                time.sleep(0.0002)
                continue
            x = v["verdad"][7 * i:7 * i + 7].copy()
            if v["est_n"][0] == n0:
                return x[:3], x[3:]

    def verdades(self):
        """(N, 7) pos + quat wxyz de todos los cuerpos de `self.cuerpos`, de una vez (seqlock)."""
        v = self.mem.v
        while True:
            n0 = v["est_n"][0]
            if int(n0) % 2:
                time.sleep(0.0002)
                continue
            x = v["verdad"].reshape(-1, 7).copy()
            if v["est_n"][0] == n0:
                return x

    def poner_cuerpo(self, nombre, pos, quat_wxyz):
        return self._rpc("poner", nombre, [float(x) for x in pos], [float(x) for x in quat_wxyz])

    def cuerpos_libres(self):
        return list(self._libres)

    def contactos(self, f_min=1e-3):
        return [(np.array(p), f, b1, b2) for p, f, b1, b2 in self._rpc("contactos", f_min)]

    def cerrar(self):
        if not self.vivo:
            return
        if self.cuerpo is not None:
            self.cuerpo.cerrar()
            self.cuerpo = None
        self.vivo = False
        self.mem.v["vivo"][0] = 0
        self.hilo.join(timeout=2.0)
        self.proc.join(timeout=15.0)
        if self.proc.is_alive():
            self.proc.terminate()
        self.mem.cerrar(borrar=True)
