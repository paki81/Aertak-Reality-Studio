"""Check this computer's alignment and training against the Charlie baseline (docs/baseline.md).

    python scripts/baseline.py align   PHOTOS OUT [--api vulkan|d3d12|metal]
    python scripts/baseline.py compare REFERENCE RUN [--json FILE]
    python scripts/baseline.py train   SCENE OUT [--api ...]

REFERENCE and RUN are COLMAP models, text or binary, from any program: photos are paired by name and the two
frames fitted by a similarity (seven numbers), so neither the origin, the axes nor the scale have to agree."""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from engine.data.colmap import _parse_images, _parse_images_bin, _quat_wxyz_to_rotmat  # noqa: E402
from engine.survey.align import umeyama  # noqa: E402


def model_folder(path: Path) -> Path:
    """The folder under ``path`` that holds images.bin or images.txt."""
    for sub in ("", "sparse/0", "sparse", "0", "scene/sparse/0", "_survey/scene/sparse/0"):
        if any((path / sub / name).is_file() for name in ("images.bin", "images.txt")):
            return path / sub
    raise SystemExit(f"no COLMAP model (images.bin or images.txt) in {path}")


def read_poses(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each photo's rotation (world to camera) and centre, by its file name without folder and suffix."""
    folder = model_folder(Path(path))
    binary = folder / "images.bin"
    records = _parse_images_bin(binary) if binary.is_file() else _parse_images(folder / "images.txt")
    poses = {}
    for r in records:
        rotation = _quat_wxyz_to_rotmat(np.array([r["qw"], r["qx"], r["qy"], r["qz"]], float))
        centre = -rotation.T @ np.array([r["tx"], r["ty"], r["tz"]], float)
        key = Path(r["name"].replace("\\", "/")).stem.lower()
        if key in poses:
            raise SystemExit(f"two photos are called {key} in {folder}")
        poses[key] = rotation, centre
    return poses


def angles(turns: np.ndarray) -> np.ndarray:
    """Each rotation's angle in degrees, from its sine and cosine: the cosine alone cannot tell small ones from none."""
    sine = np.linalg.norm(turns - turns.transpose(0, 2, 1), axis=(1, 2)) / np.sqrt(8.0)
    return np.degrees(np.arctan2(sine, (np.trace(turns, axis1=1, axis2=2) - 1.0) / 2.0))


def compare(reference: Path, run: Path) -> dict:
    """How far the run's cameras are from the reference's, in the reference's units and in degrees."""
    ref, got = read_poses(reference), read_poses(run)
    names = sorted(ref.keys() & got.keys())
    if len(names) < 3:
        raise SystemExit(f"only {len(names)} photos are in both models")
    target, source = (np.array([p[n][1] for n in names]) for p in (ref, got))
    scale, rotation, shift = umeyama(source, target, np.ones(len(names)))
    apart = np.linalg.norm(scale * source @ rotation.T + shift - target, axis=1)
    turned = np.array([got[n][0] @ rotation.T @ ref[n][0].T for n in names])
    # What every photo has in common is the lens, not the alignment: a program that puts the lens's centre a
    # few pixels aside turns all its cameras by the same angle.
    u, _, vt = np.linalg.svd(turned.mean(axis=0))
    common = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt

    def spread(values: np.ndarray) -> dict:
        return {"median": float(np.median(values)), "rms": float(np.sqrt(np.mean(values ** 2))),
                "max": float(values.max()), "worst": names[int(values.argmax())]}
    return {"photos_reference": len(ref), "photos_run": len(got), "photos_compared": len(names),
            "missing": sorted(ref.keys() - got.keys()), "scale": float(scale),
            "position": spread(apart), "rotation_deg": spread(angles(turned)),
            "rotation_common_deg": float(angles(common[None])[0]),
            "rotation_rest_deg": spread(angles(turned @ common.T))}


def show(result: dict) -> str:
    p, r = result["position"], result["rotation_deg"]
    lines = [f"photos    {result['photos_compared']} of {result['photos_reference']} compared"
             + (f", missing: {', '.join(result['missing'])}" if result["missing"] else ""),
             f"position  median {p['median']:.4f}  rms {p['rms']:.4f}  max {p['max']:.4f} ({p['worst']})"
             "  in the reference's units",
             f"rotation  median {r['median']:.5f}  rms {r['rms']:.5f}  max {r['max']:.5f} ({r['worst']})  degrees",
             f"          the same turn in every photo (the lens) {result['rotation_common_deg']:.5f}, "
             f"without it median {result['rotation_rest_deg']['median']:.5f}",
             f"scale     {result['scale']:.6f}"]
    return "\n".join(lines)


def setup(api: str) -> dict:
    import slangpy

    from aertak import __version__
    return {"aertak": __version__, "slangpy": slangpy.__version__, "api": api, "system": platform.platform()}


def align(photos: Path, out: Path, api: str) -> dict:
    """The GPS-guided alignment with its default settings, from nothing: an older run in ``out`` is refused."""
    from engine.survey.engine import SurveyEngine, SurveyOptions
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: use a new folder, so that nothing is reused")
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        lines.append(message)
    engine = SurveyEngine([photos], out, SurveyOptions(backend=api), log)
    engine.run()
    (out / "log.txt").write_text("\n".join(lines), encoding="utf-8")
    if engine.error is not None:
        raise SystemExit(f"the alignment failed: {engine.error}")
    keep = ("registered", "photos", "points", "pairs", "aligner", "frame", "sites", "timings")
    result = {**setup(api), **{k: engine.result[k] for k in keep}}
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train(scene: Path, out: Path, api: str) -> dict:
    """Balanced training on a ready scene, scored on every 8th photo, which it never trains on."""
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "engine.frontend.app", "--scene", str(scene), "--backend", api,
               "--preset", "balanced", "--downsample", "1", "--eval", "1", "--eval-holdout-stride", "8",
               "--seed", "0", "--stbn-source", "white", "--no-viewer", "--run-report"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace") as process:
        lines = []
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    text = "".join(lines)
    (out / "log.txt").write_text(text, encoding="utf-8")
    found = re.search(r"^\[run-report\].*-> (.+)$", text, re.MULTILINE)
    if process.returncode or not found:
        raise SystemExit(f"the training failed (exit code {process.returncode}): see {out / 'log.txt'}")
    report = json.loads(Path(found[1].strip()).read_text(encoding="utf-8"))
    (out / "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="do", required=True)
    for name, first in (("align", "photos"), ("train", "scene")):
        c = sub.add_parser(name)
        c.add_argument(first, type=Path)
        c.add_argument("out", type=Path)
        c.add_argument("--api", choices=("vulkan", "d3d12", "metal"),
                       default="metal" if sys.platform == "darwin" else "vulkan")
    c = sub.add_parser("compare")
    c.add_argument("reference", type=Path)
    c.add_argument("run", type=Path)
    c.add_argument("--json", type=Path, help="also write the numbers here")
    a = parser.parse_args()
    if a.do == "align":
        result = align(a.photos, a.out, a.api)
        print(f"{result['registered']} of {result['photos']} photos aligned, {result['points']:,} points: {a.out}")
    elif a.do == "train":
        train(a.scene, a.out, a.api)
    else:
        result = compare(a.reference, a.run)
        print(show(result))
        if a.json:
            a.json.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
