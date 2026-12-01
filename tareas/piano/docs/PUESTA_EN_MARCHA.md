# Puesta en marcha del pianista en el H1-2 real

Once etapas. Cada una añade **una sola cosa** a lo que ya se probó. **No pases a la siguiente hasta que la anterior diga `BIEN`.**

Las 11 se ensayan antes en el simulador con los mismos mensajes del robot. Las 11 dan `BIEN`/resultado completo en MuJoCo (2026-11-17).

```
./scripts/puesta_en_marcha.sh robot ETAPA [CANCION] --iface eth0
./scripts/puesta_en_marcha.sh sim   ETAPA [CANCION]                # ensayo, sin Enter
```

| # | etapa | qué se prueba | publica | criterio de BIEN |
|---|---|---|---|---|
| 1 | `leer` | rt/lowstate, modo debug, motores, IMU y su signo | nada | todo `OK`; cabeceo + amortiguado, → 0 al subir la grúa |
| 2 | `manos` | Modbus de las dos RH56DFTP | Modbus | cada dedo llega a 500 ±40 y vuelve; pulgar en `[0, 1000]`; el táctil del índice pasa de 25 al apretarlo |
| 3 | `camara` | D435 + calibración cámara-torso: localiza el PSR-E323 | nada | confianza > 0.05; inclinación vista − cabeceo IMU < 1.5° |
| 4 | `sujetar` | primer rt/lowcmd: postura medida al 10 %, sin IMU | rt/lowcmd | no se mueve (< 5°); empujada, la rodilla vuelve |
| 5 | `postura` | secuencia 1 sin brazos: grúa, IMU, aflojar | rt/lowcmd | \|cabeceo\| < 1° sentado sin arnés. Primero `--ganancia 0.5`, luego 1 |
| 6 | `brazos` | secuencia 1 completa: brazos al reposo y vuelta | rt/lowcmd | cabeceo máx. < 2° al subirlos |
| 7 | `teclado` | + secuencia 2: cámara y giro de cintura | + cintura | `[2.2]` la pieza se puede tocar; el giro es ≤ 12° |
| 8 | `mano` | + rt/arm_sdk, manos sobre el teclado, secuencia 3: **primer toque** | + brazos, dedos | `[3.0]` el Do4 a ≤ 2 mm de la secuencia 2; `[3.3]` dedos a ≤ 3 mm del centro |
| 9 | `aire` | la pieza entera **5 cm por encima** de las teclas | todo | no suena nada; los dedos se mueven con la pieza; postura < 1° |
| 10 | `lenta` | la pieza a la mitad de tempo | todo | suenan todas las notas (escúchalo / grábalo) |
| 11 | `pieza` | la pieza | todo | = `scripts/tocar.sh robot CANCION` |

Las etapas 7–11 son `tocar.py` con `--hasta teclado|mano`, `--al-aire 0.05` o `--factor 0.5`. Cada etapa deja su registro:
- Etapas 1–6: `datos/puesta_en_marcha/<etapa>_<fecha>/resumen.json`. La etapa 3 guarda además `d435.npz` e `ir.png`.
- Etapas 7–11: `datos/tiradas/robot_<canción>_<fecha>/`.

## Antes de empezar (cada día)

- [ ] **Robot y mando.** H1-2 sentado en el banco, con los muslos apoyados hasta la rodilla y los pies en el suelo. Modo debug (**L2+R2**): los motores quedan amortiguados. Brazos colgando.
- [ ] **Arnés.** Enganchado al cuello y **tenso**. Hay un operador en la grúa y otra persona con la **parada de emergencia** en la mano.
- [ ] **Nada más publica.** Nadie más publica `rt/lowcmd`, `rt/arm_sdk` ni a las manos. La etapa 1 lo comprueba.
- [ ] **Teclado.** El PSR-E323 está horizontal y con el canto delantero a unos 45 cm del torso. Medir y apuntar la altura de las teclas. Encendido, volumen medio y un sonido de piano.
- [ ] **Manos y cámara.** Las RH56 responden por Modbus TCP (las IP de `h1_2_juntas`) y la D435 está por USB (`pyrealsense2`).
- [ ] **Calibración.** La calibración cámara-torso está al día (`manipulacion/herramientas/calibrar.py`). Si alguien tocó la cabeza o la cámara, recalibrar.
- [ ] **Entorno.** `source scripts/entorno.sh` y la interfaz de red correcta (`--iface`).

## Qué hacer en cada etapa

**1 · leer**: solo escucha.
- Si dice `rt/lowcmd de OTRO programa: N Hz` con N > 0, el robot **no** está en modo debug, o hay otro control corriendo. No sigas.
- `sentado medido` tiene que estar a menos de 15° de la config. Si no, el robot no está sentado como se espera: revisa el banco.
- Cuando lo pida, el operador sube la grúa hasta enderezar el torso. El cabeceo tiene que pasar de + (hacia delante) a ~0. Si va al revés, el signo de la IMU está mal: **no sigas**.

**2 · manos**: solo Modbus, con el cuerpo amortiguado y la mano libre (que no toque nada).
- Cada dedo cierra a medias y abre.
- El pulgar queda recogido y sin oponer (`pulgar: [0, 1000]`): es la pose de tocar.
- Cuando lo pida, aprieta con tu dedo la yema del índice. El táctil tiene que subir de 25 (`medir_mano.umbral_tactil`). Si no sube, la secuencia 3 no detecta el toque: **no sigas**.

**3 · camara**: el torso tiene que estar derecho (la grúa lo endereza al empezar).
- Revisa `ir.png`: se tiene que ver el teclado entero.
- La comparación inclinación–IMU comprueba la calibración. Si falla, primero comprueba con un nivel que el teclado está horizontal, y luego recalibra.
- Apunta `x_frente`, `y_do4` y `z_teclas`: dicen dónde quedó el teclado. Si el canto está a menos de 0.42 m, el codo choca con el torso: aleja el teclado.

**4 · sujetar**: primer `rt/lowcmd`, con el arnés tenso.
- Empuja suavemente una rodilla: tiene que resistir poco y volver.
- Si algo se mueve de golpe, para (Ctrl+C) y revisa `mode_machine` y el CRC.

**5 · postura**:
- Primero con `--ganancia 0.5` y vigilando el cabeceo. El programa enseña el cabeceo en cada paso de la grúa.
- Orden: el operador endereza el torso → Enter → el control queda activo con el cable tenso → el operador **baja** la grúa hasta dejar el cable flojo, sin soltarlo → Enter.
- Que se quede **sentado y derecho** unos 30 s, y Enter para terminar.
- Luego, con la ganancia 1.
- Si oscila (más de ±1° a 1–2 Hz): baja `imu_kd` o sube `rampa_imu`, en `config/piano.yaml` → `cuerpo`.
- Si se va hacia delante despacio: mira `integral` y `tau_gravedad` en el registro.

**6 · brazos**: igual que la 5, y además los brazos suben al reposo por los puntos de paso y luego bajan.
- Mira que no rocen los muslos.

**7 · teclado**: la secuencia 1 y después la cámara.
- Si el teclado está girado o corrido, la cintura gira hacia él (lazo visual, máximo 12°).
- El programa para y cierra.

**8 · mano**: la primera vez que las manos van al teclado.
- Las manos van primero **5 cm por encima** de su primera posición. **Mira que estén encima de las teclas que tocan** (en el sim, `G4-C5` la derecha) y da Enter.
- Después bajan, y la cámara mide los dedos `[3.1]`.
- Luego un dedo baja **despacio** sobre su tecla hasta que lo detecta el táctil `[3.2]`. **Este es el primer contacto.**
- `[3.0]` tiene que dar el Do4 a ≤ 2 mm de la secuencia 2. Si no, la cámara se confundió con las manos encima: no sigas.

**9 · aire**: la pieza entera, pero 5 cm por encima.
- Comprueba que no suena nada, que no hay choques entre manos, que la postura aguanta y que los dedos llevan el ritmo. **Grábalo en vídeo.**

**10 · lenta**: la pieza a la mitad de tempo.
- Escucha o graba con el móvil, o mejor con el MIDI del PSR-E323 (ver más abajo).
- Si una mano toca la tecla de al lado siempre igual, el `ajuste` de la secuencia 3 no basta: revisa `[3.1]`.

**11 · pieza**: a tempo.

## Choques con el teclado

`herramientas/choques.py <tirada grabada con --grabar>` recorre la tirada fotograma a fotograma y da, por fase, la distancia mínima de los brazos y las manos a dos cosas:
- **el mueble**, que no se toca nunca;
- **las teclas, desde lo que no es yema**: palma, pulgar, falange de abajo y muñeca.

Si algo queda por debajo de 0, dice `HAY CHOQUES`. Pásalo en el sim después de cambiar la posición del teclado, la config de la mano o las trayectorias.

**Lo encontrado (2026-11-17).** Del reposo directo a "5 cm encima", las yemas pasaban por delante del canto del teclado, a la altura de las teclas:
- En la consigna había 6 cm de holgura.
- En el movimiento real quedaban 11 mm, porque el brazo va por detrás y por debajo de lo comandado mientras se mueve.

La ida y la vuelta pasan ahora por 15 cm encima de la primera posición (`tiempos.altura_paso`). Con eso, lo mínimo al mueble es ≥ 22 mm, y lo que no es yema queda a ≥ 21 mm de las teclas, en las tres canciones. **En la etapa 8 (`mano`), mira esa bajada en el robot.**

## Si algo va mal

- **Ctrl+C, en cualquier etapa.** El programa retira los brazos (si estaban en `rt/arm_sdk`), pide tensar el arnés y amortigua.
- **Cortes automáticos.** Sin `rt/lowstate` durante 0.1 s, o con el torso a más de 15°, el control amortigua solo, aunque el arnés esté flojo. Por eso el cable **nunca se suelta**: queda flojo, a 5 cm.
- **Parada de emergencia.** Siempre a mano. Amortiguado sin arnés, el torso cae unos 10° hacia delante en 1 s (en el sim).

## Sin probar en el robot real (aún)

- El control de cuerpo sentado: las ganancias son las del sim, y el robot real es más blando y tiene retardo.
- El seguimiento de los brazos. En la etapa 9 mira el error articular del informe.
- La latencia real de los dedos RH56. Puede hacer falta ajustar `tiempos.anticipo_pulsar`.
- Las medidas del PSR-E323 que son estimadas: la altura de las teclas sobre el mueble, el labio, las mejillas y el largo de tecla. Mídelas y ponlas en `config/piano.yaml` → `teclado`.
- **Oído.** En el robot no hay oído. El PSR-E323 tiene **USB TO HOST (MIDI)**: con él se podría registrar qué tecla sonó y cuándo, solo para evaluar, no para corregir.
