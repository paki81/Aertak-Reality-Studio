"""Build the Windows installers in dist/:

    Aertak-Reality-Studio-Setup-<version>.exe              everything, for a new install
    Aertak-Reality-Studio-Update-<version>-r<runtime>.exe  the app's code only, for a copy whose
                                                           runtime\\python has that runtime ID

    runtime\\python\\python.exe installer\\build.py            build both
    runtime\\python\\python.exe installer\\build.py --lock     write requirements.lock from this runtime
    runtime/python/bin/python3 installer/build.py --lock       the same for Linux: requirements-linux.lock

Needs the installed runtime (install.bat) and Windows' own .NET Framework compiler; nothing to download.
The installer is a small C# program (Setup.cs) with the app appended to it as a zip: the committed
files that the app runs from, and runtime\\python with only the packages the app needs.
"""
from __future__ import annotations

import compileall
import hashlib
import importlib.metadata as md
import os
import py_compile
import re
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = ROOT / "runtime" / "python"
DIST = ROOT / "dist"
CSC = Path(os.environ.get("WINDIR", r"C:\Windows")) / r"Microsoft.NET\Framework64\v4.0.30319\csc.exe"
MAGIC = b"AERTAK-PAYLOAD-1"
LOCK = HERE / ("requirements.lock" if os.name == "nt" else "requirements-linux.lock")
RUNTIME_FORMAT = 1  # raise when the staged runtime changes in a way the package list does not show
# Committed files the installed app does not run from.
LEFT_OUT = ("tests/", "scripts/", "installer/", "site/", "docs/images/", ".github/", ".claude/", ".gitignore",
            "MANIFEST.in", "setup.py", "install.bat", "install.ps1", "install.sh", "start-aertak.sh",
            "start-studio.sh", "aertak.sh", ".gitattributes", "CONTRIBUTING.md", "AGENTS.md", "patches/",
            "mkdocs.yml", "docs/CNAME", "docs/index.md")  # The documentation site's own files.
PYTHON_EXES = ("python.exe", "pythonw.exe")
# Parts of CPython the app never uses.
PYTHON_LEFT_OUT = ("Doc", "include", "libs", "Tools", "Scripts", "Lib/site-packages", "Lib/test", "Lib/idlelib",
                   "Lib/ensurepip", "Lib/turtledemo", "Lib/lib2to3", "tcl/tix8.4.3")


def version() -> str:
    text = (ROOT / "src" / "aertak" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__ = "([^"]+)"', text).group(1)


def app_files() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, check=True).stdout
    names = [n for n in listed.decode().split("\0") if n]
    return [n for n in names if not n.startswith(LEFT_OUT) and (ROOT / n).is_file()]


def needed(name: str = "aertak-reality-studio") -> set[str]:
    """The distributions the app needs, following their requirements (no extras)."""
    seen: set[str] = set()
    todo = [name]
    while todo:
        dist = md.distribution(todo.pop())
        key = dist.metadata["Name"].lower().replace("_", "-")
        if key in seen:
            continue
        seen.add(key)
        for req in dist.requires or []:
            if "extra ==" in req:
                continue
            if ";" in req and not _marker_holds(req.split(";", 1)[1]):
                continue
            todo.append(re.match(r"[A-Za-z0-9_.\-]+", req).group(0))
    seen.discard(name)
    return seen


def _marker_holds(marker: str) -> bool:
    try:
        from packaging.markers import Marker
    except ImportError:
        from pip._vendor.packaging.markers import Marker
    return Marker(marker).evaluate()


def stage_runtime(stage: Path) -> None:
    target = stage / "runtime" / "python"
    skip = {(RUNTIME / p).resolve() for p in PYTHON_LEFT_OUT}

    def ignore(folder, names):
        here = Path(folder).resolve()
        return [n for n in names if (here / n).resolve() in skip or n == "__pycache__"
                # CPython's own setup program, in some copies (GitHub's runners)
                or (here == RUNTIME.resolve() and n.lower().endswith(".exe") and n.lower() not in PYTHON_EXES)]
    shutil.copytree(RUNTIME, target, ignore=ignore)
    site = RUNTIME / "Lib" / "site-packages"
    out = target / "Lib" / "site-packages"
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted(needed()):
        dist = md.distribution(name)
        for f in dist.files or []:
            source = Path(dist.locate_file(f)).resolve()
            if "__pycache__" in f.parts or not source.is_file() or site.resolve() not in source.parents:
                continue
            copy = out / source.relative_to(site.resolve())
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, copy)
    # The app runs from src/ next to runtime/, wherever it is installed.
    (out / "aertak.pth").write_text("../../../../src\n", encoding="utf-8")


def pinned() -> list[str]:
    return sorted(f"{md.distribution(n).metadata['Name']}=={md.distribution(n).version}" for n in needed())


def runtime_id() -> str:
    """Changes only when the bundled Python or a package in it changes."""
    what = "\n".join([f"format {RUNTIME_FORMAT}", f"python {sys.version.split()[0]}", *PYTHON_LEFT_OUT, *pinned()])
    return hashlib.sha256(what.encode()).hexdigest()[:10]


def stage(at: Path) -> None:
    if at.exists():
        shutil.rmtree(at)
    for name in app_files():
        copy = at / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, copy)
    stage_runtime(at)
    (at / "runtime" / "id.txt").write_text(runtime_id(), encoding="ascii")
    # Unchecked: the zip does not keep file times exactly, and an update replaces whole folders.
    compileall.compile_dir(str(at), quiet=1, workers=0, rx=re.compile(r"[\\/](test|tests)[\\/]"),
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    python = at / "runtime" / "python" / "python.exe"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    probe = ("import aertak, aertak.start, aertak.studio, aertak.update, engine, slangpy, cv2, scipy, imgui_bundle, "
             "fastapi, uvicorn, tkinter; from engine.backend.compute.device import SHADERS_DIR; "
             "assert SHADERS_DIR.is_dir(), SHADERS_DIR; print('staged app imports:', aertak.__version__)")
    subprocess.run([str(python), "-s", "-c", probe], cwd=str(at), env=env, check=True)


def icon(path: Path) -> None:
    """The logo in white on the app's blue, as a Windows icon (src/aertak/aertak.ico is made by this)."""
    from PIL import Image, ImageDraw
    big = 1024
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((40, 40, big - 40, big - 40), radius=200, fill=(0x3d, 0x7c, 0xf0, 255))
    # The mark: "M50 0 L0 100 H30 L50 20 L70 100 H100 Z" in a 100-unit box.
    s, ox, oy = 6.2, big / 2 - 310, big / 2 - 300
    mark = [(50, 0), (0, 100), (30, 100), (50, 20), (70, 100), (100, 100)]
    d.polygon([(ox + x * s, oy + y * s) for x, y in mark], fill=(255, 255, 255, 255))
    im.save(path, sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])


def compile_cs(source: Path, out: Path, ico: Path, defines: dict[str, str] | None = None, admin: bool = False) -> None:
    text = source.read_text(encoding="utf-8")
    for k, v in (defines or {}).items():
        text = text.replace(k, v)
    work = DIST / "build" / source.name
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_text(text, encoding="utf-8")
    manifest = work.with_suffix(".manifest")
    level = "requireAdministrator" if admin else "asInvoker"
    manifest.write_text((HERE / "app.manifest").read_text(encoding="utf-8").replace('"asInvoker"', f'"{level}"'),
                        encoding="utf-8")
    subprocess.run([str(CSC), "/nologo", "/target:winexe", "/optimize+", "/platform:anycpu",
                    f"/out:{out}", f"/win32icon:{ico}", f"/win32manifest:{manifest}",
                    "/r:System.IO.Compression.dll", "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.Web.Extensions.dll",
                    str(work)], check=True)


def pack(folder: Path, out: Path, code_only: bool = False) -> None:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for path in sorted(folder.rglob("*")):
            name = path.relative_to(folder).as_posix()
            if path.is_file() and not (code_only and name.startswith("runtime/")):
                z.write(path, name)
        if code_only:
            # Setup.cs refuses it unless the installed runtime/id.txt matches.
            z.writestr("needs-runtime.txt", (folder / "runtime" / "id.txt").read_text(encoding="ascii"))


def installer(stub: bytes, payload: Path, out: Path) -> None:
    with open(out, "wb") as f:
        f.write(stub)
        with open(payload, "rb") as z:
            shutil.copyfileobj(z, f, 1 << 24)
        f.write(struct.pack("<q", len(stub)) + MAGIC)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB, sha256 {digest}")


def main() -> None:
    if not RUNTIME.is_dir():
        sys.exit("Run install.bat first: the installer bundles runtime\\python.")
    if "--lock" in sys.argv:
        LOCK.write_text("# The runtime's packages, pinned: installer/build.py --lock\n" + "\n".join(pinned()) + "\n",
                        encoding="utf-8")
        print(f"wrote {LOCK}")
        return
    if not CSC.is_file():
        sys.exit(f"Windows' C# compiler is missing: {CSC}")
    t0 = time.perf_counter()
    v = version()
    DIST.mkdir(exist_ok=True)
    for old in DIST.glob("Aertak-Reality-Studio-*.exe"):
        old.unlink()
    app = DIST / "stage"
    stage(app)
    rid = (app / "runtime" / "id.txt").read_text(encoding="ascii")
    ico = ROOT / "src" / "aertak" / "aertak.ico"
    compile_cs(HERE / "Launcher.cs", app / "Aertak Reality Studio.exe", ico)
    stub = DIST / "build" / "Setup.exe"
    compile_cs(HERE / "Setup.cs", stub, ico, {"@VERSION@": v}, admin=True)
    head = stub.read_bytes()
    for code_only, name in ((False, f"Setup-{v}"), (True, f"Update-{v}-r{rid}")):
        payload = DIST / "build" / ("code.zip" if code_only else "app.zip")
        pack(app, payload, code_only)
        installer(head, payload, DIST / f"Aertak-Reality-Studio-{name}.exe")
    unpacked = sum(p.stat().st_size for p in app.rglob("*") if p.is_file())
    print(f"runtime {rid}, {unpacked / 1e6:.0f} MB installed, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
