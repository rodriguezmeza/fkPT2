"""Build the Cython interface against the same native library as the CLI."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT = Path(__file__).resolve().parent


def runtime_sources():
    """Public resources needed without the source checkout."""
    paths = [
        "README.md", "LICENSE", "CITATION.cff", "CITATION.bib",
        "THIRD_PARTY_NOTICES.md", "include/run_parameters.def",
        "scripts/ai_tutor.py", "tests/fkpt/Input/pkl_z05.dat",
        "tests/fkpt/Input/pklin_F5z045.dat",
    ]
    for directory in ("docs", "tutor"):
        paths.extend(
            str(path.relative_to(ROOT)) for path in (ROOT / directory).rglob("*")
            if path.is_file() and not path.is_symlink()
            and not {"_build", "__pycache__", "reports"}.intersection(path.parts)
            and path.suffix in {".md", ".rst", ".txt", ".tex", ".1", ".m"}
        )
    return paths


class BuildNativeExtension(build_ext):
    def run(self):
        super().run()
        # Wheels and editable installs carry their own commands and resources.
        package_dir = (ROOT / "python" if self.inplace else Path(self.build_lib)) / "fkpt2_cli"
        runtime = package_dir / "_runtime"
        if runtime.exists():
            shutil.rmtree(runtime)
        self.runtime_outputs = []
        workdir = Path(self.build_temp).resolve() / "fkpt2-native"
        for name in ("fkpt2", "fkpt2-emulate"):
            target = runtime / "bin" / name
            self.mkpath(str(target.parent))
            self.copy_file(str(workdir / f"{name}-exe"), str(target))
            self.runtime_outputs.append(str(target))
        for relative in runtime_sources():
            target = runtime / relative
            self.mkpath(str(target.parent))
            self.copy_file(str(ROOT / relative), str(target))
            self.runtime_outputs.append(str(target))

    def get_outputs(self):
        return super().get_outputs() + getattr(self, "runtime_outputs", [])

    def build_extensions(self):
        workdir = Path(self.build_temp).resolve() / "fkpt2-native"
        library = workdir / "libfkpt2.a"
        platform_options = []
        arch_flags = []
        if sys.platform == "darwin":
            target = (os.environ.get("MACOSX_DEPLOYMENT_TARGET")
                      or sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET"))
            if target:
                platform_options.append(f"MACOSX_DEPLOYMENT_TARGET={target}")
            compiler = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
            platform_options.append(f"CC={compiler}")
            # setuptools may build both slices with a universal2 interpreter.
            # Use its configured compiler flags, including ARCHFLAGS overrides,
            # for the native archive and bundled commands as well.
            compiler_flags = self.compiler.compiler_so
            for i, flag in enumerate(compiler_flags):
                if flag == "-arch":
                    arch_flags.extend((flag, compiler_flags[i + 1]))
            if arch_flags:
                platform_options.append(f"FKPT2_ARCH_FLAGS={shlex.join(arch_flags)}")
        command = [
            *shlex.split(os.environ.get("MAKE", "make")),
            "-s", "--no-print-directory", *platform_options,
            *shlex.split(os.environ.get("FKPT2_MAKE_ARGS", "")),
            f"WRKDIR={workdir}", "FKPT2_PYTHON_BUILD=1",
            "python-build-env",
        ]
        # The nested make can use the parent make's jobserver when present.
        proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                              close_fds=False)
        if proc.returncode != 0:
            print(proc.stdout)
            proc.check_returncode()

        if sys.platform == "darwin" and arch_flags:
            required = set(arch_flags[1::2])
            for binary in (library, workdir / "fkpt2-exe", workdir / "fkpt2-emulate-exe"):
                actual = set(subprocess.check_output(
                    ["/usr/bin/lipo", "-archs", str(binary)], text=True).split())
                if not required <= actual:
                    raise RuntimeError(
                        f"Native binary {binary.name} has architectures {sorted(actual)}, "
                        f"but Python requires {sorted(required)}. Select a compiler and "
                        "external libraries that support every requested architecture.")

        marker = "FKPT2_LINK_FLAGS="
        link_flags = next(line[len(marker):] for line in proc.stdout.splitlines()
                          if line.startswith(marker))
        for extension in self.extensions:
            extension.extra_objects = [str(library)]
            extension.extra_link_args = shlex.split(link_flags)
            extension.depends = [*extension.depends, str(library)]

        super().build_extensions()


setup(
    package_dir={"": "python"},
    packages=["fkpt2_cli"],
    include_package_data=False,
    py_modules=["fkpt2_class", "fkpt2_emulator", "fkpt2_observation", "fkpt2_survey_data", "fkpt2_hmc",
                "fkpt2_inference", "fkpt2_cobaya"],
    ext_modules=cythonize(
        [Extension("fkpt2", ["python/fkpt2.pyx"], include_dirs=["include"],
                   depends=["include/fkpt2.h", "include/fkpt2_class_provider.h", "include/fkpt2_emulator.h",
                            "python/emulator.pxi"])],
        build_dir="build/cython",
        compiler_directives={"language_level": 3},
    ),
    cmdclass={"build_ext": BuildNativeExtension},
)
