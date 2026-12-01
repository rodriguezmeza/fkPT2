#!/usr/bin/env python3
"""Build an sdist, install its wheel and editable source, and run outside the checkout."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SMOKE = r'''
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import fkpt2
import fkpt2_class
import fkpt2_cli
import fkpt2_emulator
import fkpt2_observation
import fkpt2_survey_data

runtime = Path(fkpt2_cli.__file__).resolve().parent / "_runtime"
assert not (runtime / "docs/reports").exists(), "Local reports must not ship in wheels"
if sys.platform == "darwin":
    from importlib.metadata import distribution
    tags = distribution("fkpt2").read_text("WHEEL")
    required_archs = set()
    for line in tags.splitlines():
        if line.startswith("Tag:"):
            if "universal2" in line:
                required_archs.update(("arm64", "x86_64"))
            else:
                required_archs.update(arch for arch in ("arm64", "x86_64") if line.endswith("_" + arch))
    assert required_archs, tags
    for binary in (Path(fkpt2.__file__), runtime / "bin/fkpt2", runtime / "bin/fkpt2-emulate"):
        archs = set(subprocess.check_output(["/usr/bin/lipo", "-archs", str(binary)], text=True).split())
        assert required_archs <= archs, (binary, tags, archs)
    # An extension can contain both slices yet leave one solver slice unlinked:
    # macOS permits undefined Python symbols, which also hid missing fkPT2 APIs.
    for arch in required_archs:
        undefined = subprocess.check_output(
            ["/usr/bin/nm", "-arch", arch, "-u", fkpt2.__file__], text=True)
        missing = [line for line in undefined.splitlines()
                   if line.split() and line.split()[-1].startswith("_fkpt2_")]
        assert not missing, (arch, missing)
    print("macOS wheel architectures and linked solver symbols passed:", sorted(required_archs))
assert {"LCDM", "HS", "DGP", "Symmetron", "SymmetronFull"} <= set(fkpt2.available_models())
assert {"clpt", "gsm", "emulator"} <= set(fkpt2.available_addons())

def command(name, *args, **kwargs):
    return subprocess.run([str(Path(sys.executable).parent / name), *args],
                          text=True, capture_output=True, check=True, **kwargs)

assert "HS" in command("fkpt2", "options=print-models").stdout
assert "HS" in subprocess.run([sys.executable, "-m", "fkpt2_cli", "options=print-models"],
                               text=True, capture_output=True, check=True).stdout
command("fkpt2", "model=HS", "fR0=1e-5", "Nk=4", "nquadSteps=36", "rootDir=outputs with spaces")
k, pk = np.loadtxt(runtime / "tests/fkpt/Input/pkl_z05.dat", unpack=True)
result = fkpt2.compute(k, pk, model="HS", fR0=1e-5, Nk=4, nquadSteps=36)
np.testing.assert_allclose(result.multipoles,
    np.loadtxt("outputs with spaces/rsd_multipoles.txt"), rtol=1e-6, atol=1e-10)
command("fkpt2", "model=Symmetron", "modelOptions=beta0=0.7,m0=0.4,a_ssb=0.5",
        "Nk=4", "nquadSteps=36", "rootDir=symmetron")
symmetron = fkpt2.compute(k, pk, model="Symmetron",
                         modelOptions="beta0=0.7,m0=0.4,a_ssb=0.5", Nk=4, nquadSteps=36)
np.testing.assert_allclose(symmetron.multipoles,
    np.loadtxt("symmetron/rsd_multipoles.txt"), rtol=1e-6, atol=1e-10)
command("fkpt2", "model=SymmetronFull", "modelOptions=beta0=0.7,m0=0.4,a_ssb=0.5",
        "Nk=4", "nquadSteps=36", "rootDir=symmetron-full")
full = fkpt2.compute(k, pk, model="SymmetronFull",
                    modelOptions="beta0=0.7,m0=0.4,a_ssb=0.5", Nk=4, nquadSteps=36)
np.testing.assert_allclose(full.multipoles,
    np.loadtxt("symmetron-full/rsd_multipoles.txt"), rtol=1e-6, atol=1e-10)

# An explicit missing spectrum must not silently use the bundled default.
bad = subprocess.run([str(Path(sys.executable).parent / "fkpt2"), "fnamePS=./missing.dat"],
                     text=True, capture_output=True)
assert bad.returncode != 0

sources = json.loads(command("fkpt2", "options=AI-tutor", "--backend", "offline",
                             "--list-sources", "--json").stdout)
assert {"README.md", "docs/installation.rst", "include/run_parameters.def",
        "CITATION.cff", "CITATION.bib", "docs/references.rst"} <= set(sources["sources"])
assert not sources["warnings"], sources["warnings"]
citations = json.loads(command("fkpt2", "options=AI-tutor", "--backend", "offline", "--no-chats",
                              "--ask", "Which papers should I cite?", "--json").stdout)
assert citations["sources"][0]["source"] == "docs/references.rst"
assert "MGPT" in citations["sources"][0]["text"] and "fkPT" in citations["sources"][0]["text"]
answer = json.loads(command("fkpt2", "options=AI-tutor", "--backend", "offline",
                            "--ask", "How do I install fkPT2 with pip?", "--json").stdout)
assert answer["answer"]
Path("private-chat.md").write_text("User: How do I compute GSM?\nAssistant: Set gsm=true.\n")
command("fkpt2", "options=AI-tutor", "--import-chat", str(Path("private-chat.md").resolve()))
import os
assert list((Path(os.environ["XDG_STATE_HOME"]) / "fkpt2/tutor/chats").glob("*.json"))
assert not (runtime / ".fkpt2-tutor").exists()

# Export a tiny affine network and compare the installed inference CLI and extension.
state = dict(param_columns=["theta"], bounds=[[-1, 1]], param_mean=[0], param_std=[1],
             target_mean=[0, 0], target_std=[1, 1], target_transform="linear",
             coefs=[[[2, -1]]], intercepts=[[.5, .25]])
fkpt2_emulator.export_model(state, "model.fkem")
prediction = command("fkpt2-emulate", "model.fkem", ".4").stdout
np.testing.assert_allclose(np.fromstring(prediction, sep=" "), [1.3, -.15])
np.testing.assert_allclose(fkpt2.Emulator("model.fkem").predict([.4]), [1.3, -.15])
print("Installed Python API, native commands, bundled spectrum, tutor, and emulator passed")
'''


def run(command, cwd, env):
    result = subprocess.run([str(part) for part in command], cwd=cwd, env=env,
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed: {command}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build-isolation", action="store_true",
                        help="reuse installed setuptools, wheel and Cython for offline checks")
    args = parser.parse_args()
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("FKPT2_") or key in {"PYTHONPATH", "MAKEFLAGS", "MAKEOVERRIDES", "MFLAGS"}:
            env.pop(key)
    with tempfile.TemporaryDirectory(prefix="fkpt2-packaging-") as directory:
        scratch = Path(directory).resolve()
        dist = scratch / "dist"
        dist.mkdir()
        print("Building source distribution", flush=True)
        run([sys.executable, "-c", "from setuptools.build_meta import build_sdist; "
             "import sys; build_sdist(sys.argv[1])", dist], ROOT, env)
        archive = next(dist.glob("*.tar.gz"))
        with tarfile.open(archive) as source:
            members = source.getnames()
            assert any(name.endswith('/tests/test_power_conventions.py') for name in members)
            assert any(name.endswith('/CITATION.bib') for name in members)
            assert not any("/.fkpt2-tutor/" in name or "/fkpt2_cli/_runtime/" in name
                           or "/docs/reports/" in name or "/output/" in name
                           or name.endswith((".so", ".o", ".a", ".dylib")) for name in members)
            source.extractall(scratch / "source", **({"filter": "data"}
                              if hasattr(tarfile, "data_filter") else {}))
        source_dir = next((scratch / "source").iterdir())
        flags = ["--no-build-isolation"] if args.no_build_isolation else []
        print("Building a wheel from the unpacked source distribution", flush=True)
        run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir",
             *flags, "--wheel-dir", dist, source_dir], scratch, env)
        shutil.rmtree(source_dir)
        venv = scratch / "venv"
        run([sys.executable, "-m", "venv", "--system-site-packages", venv], scratch, env)
        python = venv / "bin" / "python"
        wheel = next(dist.glob("*.whl"))
        run([python, "-m", "pip", "install", "--no-deps", "--ignore-installed", wheel], scratch, env)
        env["XDG_STATE_HOME"] = str(scratch / "state")
        installed = scratch / "installed"
        installed.mkdir()
        print("Checking the wheel after deleting its build source", flush=True)
        run([python, "-c", "import fkpt2,sys; "
             "assert fkpt2.__file__.startswith(sys.prefix), fkpt2.__file__"], installed, env)
        print(run([python, "-c", SMOKE], installed, env), end="", flush=True)

        # PEP 660 must build native commands alongside the editable extension.
        with tarfile.open(archive) as source:
            source.extractall(scratch / "source", **({"filter": "data"}
                              if hasattr(tarfile, "data_filter") else {}))
        print("Checking an editable installation", flush=True)
        run([python, "-m", "pip", "install", "--no-deps", "--no-cache-dir", *flags,
             "--editable", source_dir], scratch, env)
        editable = scratch / "editable"
        editable.mkdir()
        run([python, "-c", "import fkpt2; "
             f"assert fkpt2.__file__.startswith({str(source_dir)!r}), fkpt2.__file__"], editable, env)
        print(run([python, "-c", SMOKE], editable, env), end="", flush=True)


if __name__ == "__main__":
    main()
