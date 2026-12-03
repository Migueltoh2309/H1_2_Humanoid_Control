"""LiDAR Livox MID-360 simulado: nube de puntos por trazado de rayos en MuJoCo.

Lo mismo que ve el PC con el robot real (Codigos/rviz_h1_2: driver livox_ros_driver2 en
el robot + puente UDP): sensor_msgs/PointCloud2 en /lidar/nube, campos x y z intensity
(float32), marco lidar_link.

Montaje MEDIDO en el robot (Codigos/rviz_h1_2/README.md, 2026-09-23): BOCA ABAJO e
inclinado 17.2 grados, torso_link + [0.04874, 0, 0.67980], rpy (pi, 0.300, 0). El URDF
de Unitree (rpy 0 0.24 0) esta mal. Asi el suelo queda a ~1.68 m del sensor.

Campo de vision del MID-360 en su marco: 360 grados en horizontal, de -7 a +52 grados en
vertical. Como va boca abajo, en el robot mira de +7 grados sobre el horizonte hasta
52 grados por debajo, cabeceado 17 grados hacia delante. Patron no repetitivo: aqui,
direcciones al azar en cada barrido. Alcance 0.1-40 m, ruido de distancia 2 cm (1 sigma).
No ve la cabeza ni el torso (torso_link excluido); SI ve brazos, manos y piernas, como el real.
"""
import numpy as np

MONTAJE_POS = np.array([0.04874, 0.0, 0.67980])
MONTAJE_RPY = (np.pi, 0.300, 0.0)
ELEV_MIN, ELEV_MAX = np.radians(-7.0), np.radians(52.0)
ALCANCE_MIN, ALCANCE_MAX = 0.1, 40.0
RUIDO = 0.02


def rot_rpy(r, p, y):
    """Como el URDF: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


class LidarSimulado:
    def __init__(self, m, puntos=8000, semilla=0):
        import mujoco
        self.mj, self.m, self.n = mujoco, m, int(puntos)
        self.torso = m.body("torso_link").id
        self.r_montaje = rot_rpy(*MONTAJE_RPY)
        self.rng = np.random.default_rng(semilla)
        # grupos 0 (mundo, objetos) y 1 (mallas visuales del robot); el 3 son las colisiones (duplicadas)
        self.grupos = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
        self.geomid = np.zeros(self.n, dtype=np.int32)
        self.dist = np.zeros(self.n)

    def barrido(self, d):
        """Una nube en el marco lidar_link: (N, 3) float32. d ya con mj_kinematics hecho."""
        n = self.n
        az = self.rng.uniform(0.0, 2 * np.pi, n)
        el = self.rng.uniform(ELEV_MIN, ELEV_MAX, n)
        u = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)   # marco sensor
        r_torso = d.xmat[self.torso].reshape(3, 3)
        r_mundo = r_torso @ self.r_montaje
        origen = d.xpos[self.torso] + r_torso @ MONTAJE_POS
        vec = (u @ r_mundo.T).ravel()
        self.mj.mj_multiRay(self.m, d, origen, vec, self.grupos, 1, self.torso,
                            self.geomid, self.dist, None, n, ALCANCE_MAX)
        ok = (self.geomid >= 0) & (self.dist >= ALCANCE_MIN) & (self.dist <= ALCANCE_MAX)   # el plano del suelo es infinito
        r = self.dist[ok] + RUIDO * self.rng.standard_normal(int(ok.sum()))
        return (u[ok] * r[:, None]).astype(np.float32)


def nube_ros(xyz, frame, stamp):
    from sensor_msgs.msg import PointCloud2, PointField
    pts = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])
    pts["x"], pts["y"], pts["z"], pts["intensity"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], 100.0
    msg = PointCloud2()
    msg.header.stamp, msg.header.frame_id = stamp, frame
    msg.height, msg.width = 1, len(pts)
    msg.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, k in enumerate(("x", "y", "z", "intensity"))]
    msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 16, 16 * len(pts), True
    msg.data = pts.tobytes()
    return msg


def proceso_lidar(nombre_shm, nq, cerrojo, modelo, hz, puntos):
    """Proceso hijo: copia el qpos de la fisica (memoria compartida), traza los rayos y
    publica /lidar/nube. Como el de las camaras: su propio MjData."""
    import time

    import mujoco
    import rclpy
    from sensor_msgs.msg import PointCloud2

    from .compartido import Compartido
    from .procesos import _preparar_hijo, _ritmo

    _preparar_hijo()
    sh = Compartido(nombre_shm, nq)
    v = sh.v
    m = mujoco.MjModel.from_xml_path(modelo)
    d = mujoco.MjData(m)
    rclpy.init()
    nodo = rclpy.create_node("h1_2_sim_lidar")
    log = nodo.get_logger()
    pub = nodo.create_publisher(PointCloud2, "/lidar/nube", 2)
    lidar = LidarSimulado(m, puntos)
    log.info(f"MID-360 simulado: /lidar/nube (lidar_link, boca abajo, pitch 0.300) a {hz} Hz, "
             f"{puntos} rayos por barrido")
    n, t_log = 0, time.monotonic()
    for _ in _ritmo(1.0 / hz):
        if not rclpy.ok():
            break
        with cerrojo:
            if v["parar"][0]:
                break
            if v["qpos_n"][0] == 0:
                continue
            d.qpos[:] = v["qpos"]
        mujoco.mj_kinematics(m, d)
        pub.publish(nube_ros(lidar.barrido(d), "lidar_link", nodo.get_clock().now().to_msg()))
        n += 1
        if time.monotonic() - t_log > 30.0:
            log.info(f"lidar a {n / (time.monotonic() - t_log):.1f} Hz")
            n, t_log = 0, time.monotonic()
    nodo.destroy_node()
    sh.cerrar()
