"""tests/q6k_ref/build.py - builds main.c with Visual Studio Build Tools 2022 into q6k_ref.exe.

    python tests/q6k_ref/build.py            build (or report why it is not possible)
    from Python: from build import build    -> Path to the exe, or None with the reason

The exe is a build product, not a committed file: test_quants_q6k.py calls build() and
skips the comparison with the reason when no compiler exists. Float math stays at the default
precision so the bytes follow the C code's own operation order, as the reference does.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXE = HERE / "q6k_ref.exe"

# the documented Build Tools 2022 location; a plain cl.exe already on PATH is used first
VS_BAT = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")


def find_cl() -> str | None:
    from shutil import which
    return which("cl.exe")


def _run(args) -> subprocess.CompletedProcess:
    """run a build command; MSVC messages can be in any codepage, so decode leniently"""
    return subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace")


def build() -> tuple[Path | None, str | None]:
    """-> (exe path, None) on success, (None, reason) when no compiler can build it"""
    cl = find_cl()
    if cl is None:
        if not VS_BAT.is_file():
            return None, "cl.exe is not on PATH and Visual Studio Build Tools 2022 was not found at %s" % VS_BAT
        # vcvars64.bat only sets the environment of the cmd it starts, so compile inside one cmd call;
        # the whole command must travel as one pre-quoted string, because Python re-quotes list arguments
        # in a way cmd.exe on this machine mis-parses (it loses the quotes around the .bat path)
        obj = HERE / "main.obj"
        inner = '"%s" >nul && cl /nologo /O2 /W3 /std:c11 /Fo"%s" /Fe"%s" "%s" & if exist "%s" del /q "%s"' % (
            VS_BAT, obj, EXE, HERE / "main.c", obj, obj)
        proc = _run('cmd.exe /c "%s"' % inner)
        if proc.returncode != 0 or not EXE.is_file():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            return None, "compilation failed (exit %s): %s" % (proc.returncode, " | ".join(tail[-5:]) or "no output")
    else:
        obj = HERE / "main.obj"
        proc = _run([cl, "/nologo", "/O2", "/W3", "/std:c11", "/Fo%s" % obj, "/Fe%s" % EXE, str(HERE / "main.c")])
        if obj.exists():
            obj.unlink()  # the obj is only needed while linking
        if proc.returncode != 0 or not EXE.is_file():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            return None, "compilation failed (exit %s): %s" % (proc.returncode, " | ".join(tail[-5:]) or "no output")
    return EXE, None


if __name__ == "__main__":
    exe, why = build()
    if exe is None:
        print("SKIP: %s" % why)
        sys.exit(1)
    print("built %s" % exe)