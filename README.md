# <img src="web/logo.svg" width="30" alt=""> SHORE

![A tool grip compiled by SHORE, cut open: soft lattice outside, stiff core inside](figures/cover.jpg)

**[Open the web app](https://shore-stiffness.vercel.app)**. It runs in your browser, and your files stay on your computer.

**Paint stiffness, not colour.** SHORE turns a stiffness map into a multi-material part for the Snapmaker U1. You say where a part should be soft and where it should be stiff. SHORE fills it with graded gyroid sheets of the filaments loaded on the U1's four toolheads, and writes a 3MF for Snapmaker Orca with every part already on its toolhead.

The U1 swaps toolheads instead of purging one nozzle, so a part can change material in every layer for the cost of time and a small prime tower. Full Spectrum uses that to mix colours. SHORE uses it to mix stiffness: from a 1 MPa open TPU lattice to solid PLA at 3,500 MPa.

## What it does

- **Any model.** Load an STL, an OBJ or a 3MF (from Orca, Bambu Studio, MakerWorld or CAD), place stiffness zones (gradients, spheres, boxes, in MPa) with the zone editor or as JSON, and SHORE compiles it. Presets fit themselves to your model's size: a tool handle with a soft skin and stiff core, a soft robot finger with a stiff back, a stiffness gradient, a bumper with soft ends.
- **Offloading insole.** From a plantar pressure map (a greyscale or rainbow picture from a pressure mat) to a total-contact insole whose stiffness is graded to even out pressure. On the built-in sample map, the simulated peak drops from 798 kPa (flat insole) to 411 kPa (shaped, one stiffness) and 389 kPa (shaped and graded). The Python package solves it on a finer 0.4 mm grid and gets 804, 417 and 395 kPa.
- **Your filament, not a datasheet's.** Print one bar per filament, hang a weight on it, type how far it sags. SHORE turns the sag into a modulus and rescales the whole catalogue, so the part still comes out at the MPa you asked for. The rescaled values stay within 2% of a new simulation.
- **Fits the tools you have.** Besides the 3MF for Snapmaker Orca, it saves one STL per filament for any other slicer, and the stiffness field as VTK for ParaView or an FE check. A project file keeps the model, zones, filaments and measurements. A share link carries the settings to WhatsApp, Telegram or a forum post.
- **Runs in the browser.** The web app does everything on your device: voxelizing, material placement, meshing and the 3MF. Nothing is uploaded. The insole builds in about 9 seconds on a laptop.

![The web app with the compiled grip](figures/app.jpg)

## How it works

1. **Catalogue.** For every pair of materials (air < TPU 85A < TPU 95A < PETG < PLA), periodic voxel finite-element homogenization computes the full 6×6 stiffness of a gyroid cell at 15 sheet levels: 8-node hexahedra, six unit strains, periodic boundaries. `shore/catalogue.json` holds all 182 results: 150 gyroids, and 32 plate, pillar and random-dither cells for comparison.
2. **Curves.** Each material pair gives a monotone curve from sheet level to modulus along the build axis. SHORE never makes a sheet thinner than two line widths (0.8 mm): levels below that snap to zero or to the thinnest printable sheet.
3. **Assignment.** Every voxel (0.4 mm) of the part gets a target modulus from the zones. SHORE picks the pair of materials that brackets it and the sheet level that hits it, and the gyroid field decides which voxel gets which material.
4. **Skin.** In Any model and the command line, when air is allowed, boundary voxels take the softest printed material, so the lattice stays closed. The insole is closed on top and open underneath and at the sides.
5. **Export.** One mesh per material, one object made of parts, each part on its extruder and set to 100% infill (the lattice is in the geometry), placed on the middle of the U1's bed.
6. **Your moduli.** At one sheet level, a cell's stiffness divided by its softer material's depends only on the ratio of the two moduli. `shore/contrast.json` holds that curve for each material pair at five ratios, so a measured filament needs no new simulation.

![Stiffness of one third PLA in TPU 95A in three arrangements](figures/why.jpg)

Why gyroids: at one third PLA in TPU 95A, the stiffness along z is about 400 MPa as horizontal plates, 710 MPa as a random dither and 1,190 MPa as vertical pillars. The mix alone does not set the stiffness; the arrangement does. Gyroid sheets interlace the two materials, which helps at the interfaces where multi-material prints usually fail, and their stiffness rises smoothly with a single number.

A target between the stiffest TPU and the thinnest printable PLA sheet (about 44 to 530 MPa with PLA in TPU 95A, 44 to 340 MPa with PETG) snaps to the nearer end, because thinner sheets don't print.

## Use it

Web app:

```bash
cd web
npm install
npm run build
python3 -m http.server 8765   # then open http://localhost:8765
```

Python package and command line (Python 3.10+, numpy, scipy, scikit-image):

```bash
pip install -e .
shore part.stl zones.json -m "TPU 85A,TPU 95A,PLA,air" -o part.3mf
```

`part.stl` can also be an OBJ or a 3MF. Add `--measured "TPU 85A=17.2"` to build with your own filament's modulus in MPa, and `--vtk field.vtk` to save the stiffness field.

Name the filaments in toolhead order, from T0. `air` allows open lattices and takes no toolhead.

Try it on the sample grip in this repository, the one in the picture above:

```bash
shore web/sample-grip.stl examples/grip.json -m "TPU 85A,TPU 95A,PLA,air" -o grip.3mf
```

`zones.json` example, a soft skin around a stiff core:

```json
{"base": 8, "zones": [{"type": "box", "min": [-1000, -4, 6], "max": [1000, 4, 14], "E": 3000, "blend": 2.5}]}
```

Rebuild the catalogue and the contrast table (a few minutes each on four cores): `python -m shore.catalogue` and `python -m shore.calibrate`.

## Printing on the U1

1. Load the filaments on the toolheads you chose (insole: TPU 85A on T0, TPU 95A on T1).
2. Open the 3MF in Snapmaker Orca. It is one object made of parts, each on its toolhead.
3. Keep infill at 100% and two walls. Use the stock U1 TPU profiles, slow outer walls for TPU 85A, and the prime tower on.

## Tests

```bash
pip install -e ".[dev]"
pytest                          # homogenization bounds, compiler, skin, toolheads, bad input
node web/test/parity.mjs        # browser core matches Python exactly
node web/test/zip.mjs           # 3MF writer produces a valid archive on the bed
node web/test/input.mjs         # STL reading, size limits, zone checks, every filament pair
node web/test/formats.mjs       # 3MF and OBJ in, STL set and VTK out, read back by Python
node web/test/calibrate.mjs     # measured filaments match Python, project files, links
```

Slicing check, in PrusaSlicer 2.7.2 (the slicer Orca descends from): the sample tool handle's 3MF loads as manifold volumes, and each material on its own, at 0.2 mm layers and 100% infill, slices to within 5% of its designed volume (TPU 85A 11.8 of 11.2 cm³, TPU 95A 4.7 of 4.8, PLA 6.6 of 6.4). So the 0.8 mm sheets are not dropped. We have not opened it in Snapmaker Orca itself.

## Limits

- Moduli come from simulation with datasheet constants; TPU from Shore hardness via the Gent relation. Printed parts vary by brand and settings, so measure yours with the bend test under My filaments. SHORE keeps its built-in Poisson ratios and does not model how the printing direction changes a filament.
- The insole pressures come from a simple contact model (plantar tissue in series with the insole, lattice densification at 50% strain). The model shows how shape and grading move load. It is not a clinical tool, and SHORE is not a medical device.
- Nothing has been printed on a physical U1 yet. A graded test bar and a press test come first.

## Sources

- Interfaces decide multi-polymer FFF parts: [Virtual and Physical Prototyping, 2026](https://doi.org/10.1080/17452759.2026.2743940)
- Interlacing infills for multi-material FFF: [Micromachines, 2022](https://doi.org/10.3390/mi13050773)
- Graded-stiffness insoles redistribute heel pressure in diabetic neuropathic feet: [Gait & Posture, 2023](https://doi.org/10.1016/j.gaitpost.2023.01.013)
- Continuously variable stiffness insole optimisation: [Medical Engineering & Physics, 2021](https://doi.org/10.1016/j.medengphy.2021.10.008)

## Licence

MIT, see [LICENSE](LICENSE). The web app bundles [three.js](https://github.com/mrdoob/three.js) (MIT).
