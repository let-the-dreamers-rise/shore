import json
import zipfile

import numpy as np
import pytest
import trimesh

from shore.cli import compile_mesh, main
from shore.voxelize import voxelize

CAT = json.load(open("shore/catalogue.json"))


def test_graded_bar_puts_stiff_material_where_asked(tmp_path):
    stl = tmp_path / "bar.stl"
    trimesh.creation.box((40, 10, 10)).export(stl)
    spec = {"base": 15.0, "zones": [{"type": "gradient", "axis": "x", "from": 15.0, "to": 3000.0}]}
    out = tmp_path / "bar.3mf"
    rep = compile_mesh(str(stl), spec, ["TPU 85A", "TPU 95A", "PLA"], str(out), CAT)
    names = [p["material"] for p in rep["parts"]]
    assert names == ["TPU 85A", "TPU 95A", "PLA"]
    with zipfile.ZipFile(out) as z:
        cfg = z.read("Metadata/model_settings.config").decode()
        assert cfg.count('key="extruder"') == 4  # object + three parts
        assert "3D/3dmodel.model" in z.namelist()


def test_field_sphere_softens_its_zone():
    from shore.field import evaluate
    x, y, z = np.meshgrid(np.arange(-5, 6.0), np.arange(-5, 6.0), np.arange(-5, 6.0), indexing="ij", sparse=True)
    e = evaluate({"base": 1000.0, "zones": [{"type": "sphere", "center": [0, 0, 0], "radius": 2, "E": 10.0}]}, (x, y, z))
    assert np.isclose(e[5, 5, 5], 10.0) and np.isclose(e[0, 0, 0], 1000.0)


def test_skin_closes_a_lattice_and_leaves_the_inside_open():
    from shore.compiler import apply_skin
    solid = np.zeros((8, 8, 8), bool)
    solid[1:7, 1:7, 1:7] = True
    labels = np.zeros((8, 8, 8), np.int8)  # all air: the softest possible lattice
    out = apply_skin(labels, solid)
    shell = solid.copy()
    shell[2:6, 2:6, 2:6] = False
    assert (out[shell] == 1).all()
    assert (out[2:6, 2:6, 2:6] == 0).all()
    assert (out[~solid] == 0).all()


SPEC = {"base": 15.0, "zones": [{"type": "gradient", "axis": "x", "from": 15.0, "to": 3000.0}]}


def test_materials_go_to_the_toolheads_they_were_named_for(tmp_path):
    stl = tmp_path / "bar.stl"
    trimesh.creation.box((40, 10, 10)).export(stl)
    rep = compile_mesh(str(stl), SPEC, ["PLA", "PETG", "TPU 95A", "air"], str(tmp_path / "o.3mf"), CAT)
    assert {p["material"]: p["toolhead"] for p in rep["parts"]} == {"PLA": "T0", "PETG": "T1", "TPU 95A": "T2"}


def test_the_object_lands_on_the_middle_of_the_bed(tmp_path):
    mesh = trimesh.creation.box((40, 10, 10))
    mesh.apply_translation((-300, 55, -20))
    mesh.export(tmp_path / "bar.stl")
    compile_mesh(str(tmp_path / "bar.stl"), SPEC, ["TPU 85A", "TPU 95A", "PLA"], str(tmp_path / "o.3mf"), CAT)
    lo, hi = trimesh.load(tmp_path / "o.3mf").bounds
    assert np.allclose((lo + hi)[:2] / 2, (135.5, 136), atol=0.3)
    assert abs(lo[2]) < 0.01


def test_bad_input_gets_a_message_not_a_traceback(tmp_path):
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps(SPEC))
    broken, big, good = tmp_path / "broken.stl", tmp_path / "big.stl", tmp_path / "good.stl"
    trimesh.creation.box((400, 10, 10)).export(big)
    trimesh.creation.box((10, 10, 10)).export(good)
    broken.write_bytes(good.read_bytes()[:200])
    for stl, materials, message in ((broken, "TPU 85A,PLA", "cut short"), (big, "TPU 85A,PLA", "up to 270"),
                                    (good, "TPU 85A,ABS", "Unknown: ABS"), (good, "PLA", "at least two")):
        with pytest.raises(SystemExit, match=message):
            main([str(stl), str(spec), "-m", materials, "-o", str(tmp_path / "o.3mf")])


def test_a_wrong_zone_is_named(tmp_path):
    stl, spec = tmp_path / "s.stl", tmp_path / "s.json"
    trimesh.creation.box((10, 10, 10)).export(stl)
    box = {"type": "box", "min": [0, 0, 0], "max": [1, 1, 1], "E": 5}
    for bad, message in ((None, "zones file"), ({"zones": []}, "base"), ({"base": 5, "zones": [box, {**box, "E": 0}]}, "Zone 2"),
                         ({"base": 5, "zones": [{**box, "min": [2, 0, 0]}]}, "above"), ({"base": 5, "zones": [{"type": "cone"}]}, "gradient, sphere or box"),
                         ({"base": 5, "zones": [{**box, "blnd": 2}]}, 'Zone 1 has an entry "blnd"')):
        spec.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match=message):
            main([str(stl), str(spec), "-o", str(tmp_path / "o.3mf")])


def test_overlapping_shells_stay_solid():
    a, b = trimesh.creation.box((10, 10, 10)), trimesh.creation.box((10, 10, 10))
    b.apply_translation((4, 0, 0))
    both = trimesh.util.concatenate([a, b])
    solid, _ = voxelize(np.asarray(both.vertices), np.asarray(both.faces), 0.5)
    assert solid.all() and solid.shape == (28, 20, 20)


def test_a_target_out_of_reach_is_said(tmp_path, capsys):
    stl, spec = tmp_path / "s.stl", tmp_path / "s.json"
    trimesh.creation.box((10, 10, 10)).export(stl)
    for base, words in ((0.2, "softer than these filaments reach"), (9000, "stiffer than these filaments reach"), (200, "")):
        spec.write_text(json.dumps({"base": base}))
        main([str(stl), str(spec), "-m", "TPU 85A,PLA", "-o", str(tmp_path / "o.3mf")])
        said = capsys.readouterr().err
        assert words in said if words else said == ""


def test_damaged_numbers_and_catalogues_get_a_message(tmp_path):
    stl, spec, bad, cat = tmp_path / "s.stl", tmp_path / "s.json", tmp_path / "bad.obj", tmp_path / "cat.json"
    trimesh.creation.box((10, 10, 10)).export(stl)
    spec.write_text(json.dumps(SPEC))
    bad.write_text("v 0 0 zero\nf 1 2 3\n")
    cat.write_text("[]")
    for args, message in (([str(bad), str(spec)], "numbers can't be read"), ([str(stl), str(spec), "--catalogue", str(cat)], "isn't a SHORE catalogue")):
        with pytest.raises(SystemExit, match=message):
            main([*args, "-o", str(tmp_path / "o.3mf")])
