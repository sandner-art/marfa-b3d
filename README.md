# marfa-b3d

A scripting harness for Blender, made for language models. One Python script becomes a game-ready model: shapes, UVs, baked textures, markings, bones and motions. The harness exports a GLB file and compares it with a reference picture.

It runs headless: Blender comes as the `bpy` Python package, so no Blender installation or window is needed. An add-on for the normal Blender window does not exist yet; you can open the `model.blend` that each run saves.

## Set up

Needs Python 3.13.

    python3.13 -m venv env
    env/bin/pip install -r requirements.txt

## Try it

    env/bin/python forge.py jobs/sample --quick     # shape only, seconds
    env/bin/python forge.py jobs/sample --again     # with textures and all pictures, a few minutes

The results are written to the job folder: `model.glb`, `model.blend`, `tex/`, and numbered pictures, where `v` shows four sides, `c` the view through the picture's camera, `d` close-ups, `a` the motions and `k` the color versions.

## Build your own

Make a folder in `jobs/` with a reference picture `ref.jpg`, a `job.json` and a build script `s1.py`. [GUIDE.md](GUIDE.md) explains all three and is written so that a language model can work from it alone.

    env/bin/python picture.py study jobs/NAME       # what is in the picture
    env/bin/python forge.py jobs/NAME

| | |
| --- | --- |
| `kit/` | shapes, materials, markings, bones and baking, used by the build scripts |
| `forge.py` | runs a build script, exports and checks |
| `picture.py`, `check.py` | the picture step and the checks |
| `tools/glb.py` | lists the materials, motions and joints of a GLB file |
| `jobs/sample/` | a small example that shows the materials |

A build script is Python code and runs with your rights. Read a script from someone else before you run it.

## License

[GNU General Public License, version 3](LICENSE). The harness uses Blender's Python API, and the `bpy` package is under the same license. [Blender's FAQ](https://www.blender.org/support/faq/) explains what this means for scripts and for the models you make.
