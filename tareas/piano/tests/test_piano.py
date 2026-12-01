"""Pruebas sin simulador: notas, partituras, digitación y plan (cinemática de la tesis)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pianista import config as CF  # noqa: E402
from pianista import partitura as P  # noqa: E402
from pianista.digitacion import digitar  # noqa: E402
from pianista.teclado import Teclado, blanca_a_midi, es_media, es_negra, indice, indice_blanca, midi, nombre  # noqa: E402


def test_nombres():
    assert midi("C4") == midi("Do4") == 60
    assert midi("F#4") == midi("Fa#4") == 66
    assert midi("Bb3") == midi("Sib3") == 58
    assert nombre(69) == "A4"
    assert es_negra(61) and not es_negra(64)
    for w in range(-14, 22):
        assert indice_blanca(blanca_a_midi(w)) == w


def test_teclado_61():
    tk = Teclado(CF.leer()["teclado"])
    assert len(tk.midis) == 61 and len(tk.blancas()) == 36
    assert tk.y(60) > tk.y(62) > tk.y(64)                 # agudos a la derecha
    assert abs((tk.y(60) - tk.y(62)) - tk.paso_blanca) < 1e-12
    assert tk.y(62) < tk.y(61) < tk.y(60)


@pytest.mark.parametrize("cancion", P.disponibles())
def test_partituras_cuadran(cancion):
    p = P.cargar(cancion)                                 # comprueba que cada compás suma lo que debe
    assert p.notas and p.duracion > 0
    assert all(b.t > a.t for a, b in zip(p.notas, p.notas[1:]))


def test_compas_mal_sumado(tmp_path):
    f = tmp_path / "mal.yaml"
    f.write_text("titulo: x\ncompas: [3, 4]\nunidad: negra\ntempo: 60\nnotas: C4:1 D4:1 | E4:3\n")
    with pytest.raises(ValueError):
        P.cargar(str(f))


@pytest.fixture(scope="module")
def planificador():
    from pianista.plan import Planificador
    return Planificador()


@pytest.mark.parametrize("cancion", P.disponibles())
def test_digitacion(planificador, cancion):
    cfg = CF.leer()
    p = P.cargar(cancion)
    d = digitar(p, cfg["tiempos"], cfg["teclado"]["paso_blanca"], planificador.alcanzable,
                adelante=planificador.adelante)
    assert [a.midi for a in d.notas()] == [n.midi for n in p.notas]
    pos = {"izq": None, "der": None}
    for a in d.asignaciones:                                 # con las de apartarse (fantasma)
        if not a.fantasma:
            assert 0 <= a.k <= 3 and a.p + a.k == indice(a.midi)
            assert es_media(a.p) == es_negra(a.midi)        # negras: con la mano adelantada
        pos[a.lado] = a.p
        if pos["izq"] is not None and pos["der"] is not None:
            assert pos["izq"] + 3 < pos["der"] - 1           # las manos no se cruzan


def test_yemas_sobre_sus_teclas(planificador):
    for lado, ps in (("izq", range(-6, 2)), ("der", range(5, 12))):
        for p in ps:
            if planificador.alcanzable(lado, p):
                err = planificador.error_dedos(lado, p)
                assert max(abs(e) for e in err) < 4.0, (lado, p, err)


def test_plan_completo(planificador):
    plan = planificador.planificar(P.cargar("noche_de_paz"))
    assert max(plan.v_max.values()) < CF.leer()["brazo"]["v_pieza_max"]
    pulsas = [o for o in plan.ordenes if o.pulsa]
    assert len(pulsas) == len(P.cargar("noche_de_paz").notas)
    # cada dedo: pulsar y soltar alternados
    for lado in ("izq", "der"):
        for reg in range(4):
            seq = [o.pulsa for o in plan.ordenes if o.lado == lado and o.reg == reg]
            assert all(a != b for a, b in zip(seq, seq[1:]))
    for lado, v in planificador.pulsar.items():
        assert all(700 < x < 1000 for x in v)
    assert np.all(np.isfinite(plan.tray["der"]))
