# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The survey engine: photos to one undistorted COLMAP scene, georeferenced when they are geotagged.

All photos are aligned together in one pass: working copies at the feature size, SIFT features
and matching of the pairs chosen from the photos' GPS look points (:mod:`engine.survey.pairs`)
on the GPU (:mod:`engine.sfm.correspondences`, into COLMAP's database), then the GPU
adjustment from the photos' own poses (:mod:`engine.survey.aligner`), or from poses found from the
matches alone (:mod:`engine.sfm.mapper`) where the photos lack them. Undistortion is
:mod:`engine.sfm.undistort`. The GPU work is Slang on Vulkan or D3D12. When the photos
cover separate sites there is one model per site; each is placed in the site frame
by its GPS (:mod:`engine.survey.align`) and they are merged into one scene. Photos without GPS
are aligned from the matches alone and levelled, in a frame with no coordinate system.

360 panoramas are photos like the others, with one pose each, until the scene is written: there each
becomes the six faces of a cube (:mod:`engine.sfm.cube`)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from engine.sfm import cube
from engine.sfm.correspondences import FEATURE_SIZE, Correspondences
from engine.sfm.gpu import Gpu
from engine.sfm.cutting import Cut, cut_all
from engine.sfm.undistort import undistort_model
from engine.survey import align as A
from engine.survey import colmap_io as io
from engine.survey import aligner as K
from engine.survey.frame import SiteFrame
from engine.survey.pairs import ALL_PAIRS_UP_TO, PhotoSet
from engine.survey.photos import labelled, list_photos, read_photo
from engine.survey.retrieval import matched_with, pairs_between, similar_pairs

Log = Callable[[str], None]

def aligner_of(name: str) -> str:
    """``gps`` (from the photos' GPS and gimbal) or ``global`` (from the matches alone); older
    projects call them ``keystone`` and ``colmap``."""
    return "global" if name in ("global", "colmap") else "gps"


STAGES = ("reading photos", "preparing photos", "features", "matching", "mapping",
          "refining", "placing", "undistorting", "tiling")
MIN_MODEL = 8
MIN_LOCATED = 3  # fewer photos with GPS: all are aligned without it
LOCAL_SPACING = 5.0  # photos without GPS: their median spacing, in the frame's units


@dataclass
class SurveyOptions:
    image_size: int = 1600
    video_stride: int = 2
    aligner: str = "gps"
    chunk_photos: int = K.CHUNK_PHOTOS
    memory_gb: float = 0.0
    cg_precision: int = 1  # engine.sfm.align.CG_PRECISION
    exclude: tuple[str, ...] = ()
    cache: str = ""
    backend: str = "vulkan"
    sky: str = ""  # the sky network's file: features in the sky are left out
    clips: bool = False  # photos without GPS: matched along each clip, read from the file names
    panoramas: str = "auto"  # engine.survey.photos.PANORAMAS
    hide_below: float = 0.0  # panoramas: degrees around straight down that are not used (who holds the camera)


class SurveyEngine(threading.Thread):
    """The alignment itself. In the studio it runs in its own process (:class:`EngineProcess`):
    its Python work then never waits on the viewer's render thread."""

    def __init__(self, roots: list[Path], out: Path, options: SurveyOptions, log: Log) -> None:
        super().__init__(daemon=True, name="survey-engine")
        self.roots = [Path(r) for r in roots]
        self.out, self.opts, self._log = Path(out), options, log
        self.work = self.out / "_survey"
        keep = Path(options.cache) if options.cache else self.work
        keep.mkdir(parents=True, exist_ok=True)
        self.images = keep / "images"
        self.scene = self.work / "scene"
        self.database = keep / ("database" + ("-sky" if options.sky else "")
                                + (f"-below{options.hide_below:g}" if options.hide_below > 0 else "") + ".db")
        self.adjuster = K.Aligner(self.work, self.images, self.database, self.log,
                                   options.chunk_photos, options.memory_gb, options.backend,
                                   options.cg_precision)
        self.photos = PhotoSet(video_stride=options.video_stride, clips=options.clips)
        self.frame: SiteFrame | None = None
        self.stage = ""
        self.timings: dict[str, float] = {}
        self.photo_count = 0
        self.unusable = 0
        self.pair_count = 0
        self.aligner = aligner_of(options.aligner)
        self.count = (0, 0)
        self.sites: list[dict] = []
        self.eyes = np.zeros((0, 3))
        self.dirs = np.zeros((0, 3))
        self.site_of = np.zeros(0, dtype=int)
        self.placed_names: list[str] = []
        self.result: dict = {}
        self.error: Exception | None = None
        self.done = threading.Event()
        self._cancel = threading.Event()
        self.on_change: Callable[[], None] = lambda: None

    @property
    def used(self) -> int:
        return len(self.photos.kept)

    def placed_looks(self) -> np.ndarray:
        return np.array([self.photos.look[n] for n in self.placed_names]).reshape(-1, 2)

    def log(self, message: str) -> None:
        self._log(f"[survey] {message}")

    def _counted(self, done: int, total: int) -> None:
        if (done, total) != self.count:
            self.count = (done, total)
            self.on_change()

    def stop(self) -> None:
        self._cancel.set()
        self.adjuster.stop()

    def run(self) -> None:
        try:
            self._run()
        except Exception as error:                     # noqa: BLE001 - reported to the hub
            self.error = error
            self.log(f"stopped: {error}")
        finally:
            self.stage = ""
            self.on_change()
            self.done.set()

    def _step(self, stage: str, work: Callable[[], object]):
        if self._cancel.is_set():
            raise RuntimeError("cancelled")
        self.stage, self.count = stage, (0, 0)
        self.on_change()
        started = time.perf_counter()
        out = work()
        self.timings[stage] = round(time.perf_counter() - started, 1)
        self.on_change()
        return out

    def _run(self) -> None:
        gpu = self.adjuster.gpu = Gpu.create(self.opts.backend)
        try:
            self._align(gpu)
        finally:
            self.adjuster.gpu = None
            gpu.close()

    def _align(self, gpu: Gpu) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(self.work / "sky", ignore_errors=True)  # Training's masks of an earlier alignment.
        self._step("reading photos", self._read)
        names = self.photos.kept
        if len(names) < 3:
            raise RuntimeError(f"only {len(names)} usable photos")
        self._step("preparing photos", lambda: self._shrink(names, gpu))
        finder, seen = None, []
        if self.opts.sky:
            from engine.data.sky import SkyFinder
            finder = SkyFinder(self.opts.sky)

        def sky(name: str):
            """The photo's sky; a network that fails only means keeping the features there."""
            nonlocal finder
            if finder is None:
                return None
            try:
                if self.photos.photos[name].panorama:
                    masks = finder.of_sheet(self.images / name)
                    seen.append(any(m is not None for m in masks))
                    return masks
                mask = finder.of_file(self.images / name, self.photos.photos[name].pitch)
            except Exception as error:                 # noqa: BLE001
                if finder is not None:
                    self.log(f"the sky could not be masked: {error}")
                finder = None
                return None
            seen.append(mask is not None)
            return mask
        found = Correspondences(gpu, self.database, self.images, progress=self._counted,
                                stopped=self._cancel.is_set, sky=sky,
                                panoramas={n for n in names if self.photos.photos[n].panorama},
                                hide_below=self.opts.hide_below)
        self.log({"dp4a": "nearest neighbours on the GPU (DP4A)",
                  "bytes": "nearest neighbours on the GPU (bytes by hand: faster than DP4A here)",
                  "cpu": "nearest neighbours on the CPU: faster than this GPU"}[found.matcher.route])
        self._step("features", lambda: found.extract(
            {n: self.photos.photos[n].camera for n in names},
            {n: (p.lat, p.lon, p.alt) for n in names if (p := self.photos.photos[n]).located}))
        if finder is not None and seen:
            self.log(f"the sky shows in {sum(seen):,} of {len(seen):,} photos: no features taken there "
                     f"(found on the {finder.on or 'CPU'})")
            finder.close()
        missing = found.missing(names)
        if missing:
            self.log(f"{len(missing):,} of {len(names):,} photos gave no features "
                     f"({', '.join(missing[:3])}...)")
        pairs = self.photos.pairs()
        unlocated = self._unlocated(names)
        if unlocated and len(names) > ALL_PAIRS_UP_TO:
            # Sequence neighbours only: also the photos most alike, so that separate clips join.
            alike = {p for p in similar_pairs(self.database, names) if not unlocated.isdisjoint(p)} - set(pairs)
            pairs = sorted(set(pairs) | alike)
            self.log(f"{len(alike):,} more pairs of photos that look alike")
        self.pair_count = len(pairs)
        self.on_change()
        self.log(f"{len(pairs):,} photo pairs to match ({len(pairs) / len(names):.1f} per photo)")
        self._step("matching", lambda: self._match(found, names, pairs))
        found.close()
        sparse = self.work / "sparse"
        shutil.rmtree(sparse, ignore_errors=True)
        if self.frame.local:
            self.aligner = "global"
            models = self._align_local(names, sparse)
        else:
            models = self._align_gps(names, sparse) if self.aligner == "gps" else None
        if models is None:
            self.aligner = "global"
            models = self._align_global(names, sparse)
        self._step("undistorting", lambda: self._undistort(models, gpu))
        tiles, info = self._step("tiling", self._tile)
        self.result = self._describe()
        self.result["tiles"] = [t.to_json() for t in tiles]
        self.result["tiling"] = info
        (self.work / "alignment.json").write_text(json.dumps(self.result, indent=1))
        self.log(f"aligned in {sum(self.timings.values()):.0f} s: "
                 + ", ".join(f"{k} {v:.0f} s" for k, v in self.timings.items()))

    def _match(self, found: Correspondences, names: list[str], pairs: list[tuple[str, str]]) -> None:
        found.match(pairs)
        unlocated = self._unlocated(names)
        if not unlocated:
            return
        groups, more = pairs_between(self.database, names, set(names) - unlocated)
        more -= set(pairs)
        if more:
            self.log((f"the matches leave the photos in {groups:,} groups: " if self.frame.local else
                      f"the matches leave {groups:,} groups of photos without GPS apart: ")
                     + f"{len(more):,} more pairs between them")
            self.pair_count += len(more)
            found.match(sorted(more))

    def _unlocated(self, names: list[str]) -> set[str]:
        """Those of ``names`` whose GPS is not known or, in a frame of their own, not used."""
        return {n for n in names if self.frame.local or not self.photos.photos[n].located}

    def _gps(self, names: list[str]) -> np.ndarray:
        """Their GPS in the site frame; NaN for those without."""
        return np.array([self.photos.photos[n].xyz or (np.nan,) * 3 for n in names], float)

    def _read(self) -> None:
        jobs = [(p, root, label) for root, label in labelled(self.roots)
                for p in list_photos(root, self.opts.exclude)]
        with ThreadPoolExecutor(16) as pool:
            photos = [p for p in pool.map(lambda j: read_photo(*j, need_gps=False, panoramas=self.opts.panoramas), jobs)
                      if p is not None]
        partial = [p for p in photos if p.partial]
        if partial:
            photos = [p for p in photos if not p.partial]
            self.log(f"{len(partial):,} panoramas left out: they do not cover the whole sphere "
                     f"({', '.join(p.path.name for p in partial[:3])})")
        if not photos:
            raise RuntimeError("no photos could be read in " + ", ".join(map(str, self.roots)))
        good = [p for p in photos if p.located]
        if len(good) < MIN_LOCATED:
            # Too few photos know where they were: align them all from the matches, in a frame of
            # their own (level, but in no coordinate system).
            self.frame = SiteFrame.unplaced()
            for p in photos:
                p.xyz = (0.0, 0.0, 0.0)
        else:
            first = min(good, key=lambda p: (p.stream, p.order))
            self.frame = SiteFrame.around(first.lat, first.lon, first.alt)
            for p in good:
                p.xyz = self.frame.to_site(p.lat, p.lon, p.alt)
        self.photo_count, self.unusable = len(jobs), len(jobs) - len(photos)
        self.photos.add(photos)
        without = 0 if self.frame.local else len(self._unlocated(self.photos.kept))
        self.log(f"{len(jobs):,} photos" + (f" in {len(self.roots)} folders" if len(self.roots) > 1 else "")
                 + f", {len(self.photos.kept):,} used"
                 + (f" ({self.photos.skipped:,} video frames thinned)" if self.photos.skipped else "")
                 + (f", {self.unusable} not usable" if self.unusable else "")
                 + (f"; {without:,} without GPS, to be placed by their matches with the others" if without else "")
                 + (f"; {whole:,} of them 360° panoramas"
                    if (whole := sum(self.photos.photos[n].panorama for n in self.photos.kept)) else "")
                 + ("; no GPS: aligned from the matches alone, in no coordinate system" if self.frame.local
                    else f"; site frame {self.frame.crs}, origin {self.frame.origin}"))

    def _shrink(self, names: list[str], gpu: Gpu) -> None:
        """Working copies at the feature size (see :mod:`engine.survey.shrink`); features and
        undistortion then never decode the full-size originals. Of a panorama, the sheet of its faces."""
        whole = {n for n in names if self.photos.photos[n].panorama}
        ordinary = [n for n in names if n not in whole]
        size = max(FEATURE_SIZE, self.opts.image_size)
        listing = self.work / "shrink.txt"
        listing.write_text("".join(f"{self.photos.photos[n].path}\t{self.images / n}\n"
                                   for n in ordinary), encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ordinary = subprocess.Popen([sys.executable, "-m", "engine.survey.shrink", str(size), str(listing)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                    creationflags=flags) if ordinary else None
        try:
            jobs = []
            for name in sorted(whole):
                if not (self.images / name).is_file():
                    source = self.photos.photos[name].path
                    jobs.append(Cut(source, *cube.sheet_tile(cube.width_of(source)), (self.images / name,)))
            cut_all(jobs, gpu, lambda done: self._counted(done, len(jobs)), self._cancel.is_set, self.log)
        finally:
            error = ordinary.communicate()[1] if ordinary else ""
        if ordinary and ordinary.returncode != 0:
            raise RuntimeError(f"preparing the photos failed: {error.strip()[-400:]}")

    def _align_gps(self, names: list[str], sparse: Path):
        """The placed models from the photos' poses; None to start from the matches instead."""
        unlocated = self._unlocated(names)
        photos = [self.photos.photos[n] for n in names if n not in unlocated]
        if not K.can_start(photos):
            self.log("some photos do not record where the camera looked: starting from the matches")
            return None

        def poses():
            rots, centres = K.start_poses(photos, self.frame.zone)
            return self._with_unlocated(names, unlocated, rots, centres) if unlocated else (names, rots, centres)

        try:
            got, rots, centres = self._step("mapping", poses)
            looks = self._looks(got, centres)
            self._step("refining", lambda: self.adjuster.refine(got, rots, centres, looks, sparse))
            return self._step("placing", lambda: self._place(sparse))
        except (RuntimeError, OSError, ValueError, KeyError) as error:
            if self._cancel.is_set():
                raise
            self.log(f"could not align these photos from their poses ({error}): "
                     "starting from the matches")
            self.sites, self.placed_names = [], []
            self.eyes, self.dirs = np.zeros((0, 3)), np.zeros((0, 3))
            self.site_of = np.zeros(0, dtype=int)
            shutil.rmtree(sparse, ignore_errors=True)
            return None

    def _looks(self, names: list[str], centres: np.ndarray) -> np.ndarray:
        """Where they look on the ground; below the camera for those without GPS."""
        return np.array([self.photos.look.get(n, c[:2]) for n, c in zip(names, centres)])

    def _with_unlocated(self, names: list[str], unlocated: set[str], rots, centres):
        """(names, rotations, centres) of the photos that know their pose and, after them, of the
        ``unlocated``, placed by their matches: first among the photos they match only (a few
        in a large survey), then among all if that does not place every one."""
        known = [n for n in names if n not in unlocated]
        poses: dict[str, tuple] = {}
        near = matched_with(self.database, names, sorted(unlocated))
        for some in [near] if len(near) == len(names) else [near, names]:
            try:
                got = self.adjuster.start_from_matches(some, dict(zip(some, self._gps(some))))
            except K.AlignError as error:
                self.log(f"photos without GPS: {error}")
                continue
            for n, r, c in zip(*got):
                if n in unlocated:
                    poses.setdefault(n, (r, c))
            if len(poses) == len(unlocated):
                break
        left = len(unlocated) - len(poses)
        if left:
            self.log(f"{left:,} of {len(unlocated):,} photos without GPS share too little with the others to be placed")
        if not poses:
            return known, rots, centres
        return (known + list(poses), np.concatenate([rots, [r for r, _ in poses.values()]]),
                np.concatenate([centres, [c for _, c in poses.values()]]))

    def _align_global(self, names: list[str], sparse: Path):
        """The placed models from poses found from the matches alone: rotations averaged over the
        pairs and turned into the GPS frame, positions from GPS, then the refinement rounds."""
        gps = dict(zip(names, self._gps(names)))
        got, rots, centres = self._step("mapping", lambda: self.adjuster.start_from_matches(names, gps))
        looks = self._looks(got, centres)
        self._step("refining", lambda: self.adjuster.refine(got, rots, centres, looks, sparse))
        return self._step("placing", lambda: self._place(sparse))

    def _align_local(self, names: list[str], sparse: Path):
        """Photos without GPS: poses from the matches alone, levelled, at a drone-like scale."""
        got, rots, centres = self._step("mapping", lambda: self.adjuster.start_from_matches(names, None))
        fit = A.level(centres, self._views(got, rots), LOCAL_SPACING)
        centres = fit.apply(centres)
        rots = rots @ fit.rotation.T
        looks = centres[:, :2]
        self._step("refining", lambda: self.adjuster.refine(got, rots, centres, looks, sparse))
        return self._step("placing", lambda: self._place(sparse))

    def _views(self, names: list[str], rotations: np.ndarray) -> np.ndarray:
        """``rotations`` with the panoramas' as if they were taken straight down."""
        whole = np.array([self.photos.photos[n].panorama for n in names], bool)
        return np.where(whole[:, None, None], cube.looking_down(rotations), rotations)

    def _place(self, sparse: Path) -> list[tuple[Path, A.Fit]]:
        """Every sub-model the mapper returned that agrees with its GPS, with its placement."""
        placed = []
        dirs = sorted(p for p in sparse.iterdir() if p.is_dir() and (p / "images.bin").exists())
        for d in dirs:
            model = io.read_model(d)
            if len(model.names) < MIN_MODEL:
                continue
            if self.frame.local:
                fit = A.level(model.centres, self._views(model.names, model.rotations), ground=model.points)
                self.sites.append({"label": f"site {len(self.sites) + 1}", "photos": len(model.names),
                                   "fit": fit.summary(), "used": fit.used})
                placed.append((d, fit))
                self._add_placed(model, fit)
                continue
            gps = self._gps(model.names)
            if np.isfinite(gps).all(axis=1).sum() < 3:
                self.log(f"{len(model.names)} photos aligned together, but not with the others, and fewer than "
                         "3 of them have GPS: their place is not known; left out")
                continue
            fit = A.fit(model.centres, self._views(model.names, model.rotations), gps)
            label = f"site {len(self.sites) + 1}"
            if not fit.trusted:
                self.log(f"{len(model.names)} photos aligned together do not agree with their GPS "
                         f"({fit.summary()}); left out")
                continue
            self.sites.append({"label": label, "photos": len(model.names), "fit": fit.summary(),
                               "used": fit.used})
            placed.append((d, fit))
            self._add_placed(model, fit)
        if not placed:
            raise RuntimeError("the alignment does not agree with the photos' GPS")
        return placed

    def _add_placed(self, model, fit: A.Fit) -> None:
        moved = io.transformed(io.subset(model, fit.inliers), fit.scale, fit.rotation, fit.shift)
        self.dirs = np.vstack([self.dirs, moved.rotations[:, 2, :]])
        self.site_of = np.r_[self.site_of, np.full(len(moved.names), len(self.sites) - 1)]
        self.eyes = np.vstack([self.eyes, moved.centres])
        self.placed_names += moved.names
        unlocated = self._unlocated(moved.names)
        if unlocated:
            ground = float(np.median(moved.points[:, 2])) if len(moved.points) else 0.0
            for name, eye, look in zip(moved.names, moved.centres,
                                       self._views(moved.names, moved.rotations)[:, 2, :]):
                if name not in unlocated:
                    continue
                down = min(look[2], -0.2)  # where the optical axis meets the ground; near-level looks are capped
                self.photos.look[name] = eye[:2] + look[:2] * (ground - eye[2]) / down
        self.on_change()
        self.log(f"{self.sites[-1]['label']}: {int(fit.inliers.sum())} photos placed; {fit.summary()}")

    def _undistort(self, models: list[tuple[Path, A.Fit]], gpu: Gpu) -> None:
        """One undistorted scene from all placed sub-models, in the site frame."""
        shutil.rmtree(self.scene, ignore_errors=True)
        (self.scene / "images").mkdir(parents=True)
        originals = {n: p.path for n, p in self.photos.photos.items() if p.panorama}
        parts = []
        for k, (d, fit) in enumerate(models):
            out = self.work / f"undist_{k}"
            shutil.rmtree(out, ignore_errors=True)
            undistort_model(d, self.images, out, self.opts.image_size, self._counted, self._cancel.is_set,
                            originals, gpu, self.log)
            model = io.read_model(out / "sparse")
            inliers = {n for n, ok in zip(io.read_model(d).names, fit.inliers) if ok}
            keep = np.array([cube.split_name(n)[0] in inliers for n in model.names])
            model = io.subset(model, keep)
            parts.append(io.transformed(model, fit.scale, fit.rotation, fit.shift))
            for name in model.names:
                dst = self.scene / "images" / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                (out / "images" / name).replace(dst)
            shutil.rmtree(out, ignore_errors=True)
        io.write_model(io.merge(parts), self.scene / "sparse" / "0")
        if originals and self.opts.hide_below > 0:
            (self.scene / "images" / cube.BELOW_FILE).write_text(json.dumps({"hide_below": self.opts.hide_below}))

    def _tile(self):
        """Spatial tiles to train in turn, when there are more photos than one tile holds."""
        from engine.survey import tiles as T
        model = io.read_model(self.scene / "sparse" / "0")
        if T.load(model.names) <= T.TILE_PHOTOS:
            return [], {}
        tiles, info = T.plan(self.scene, self.work / "tiles")
        self.log(f"{len(tiles)} tiles of at most {T.TILE_PHOTOS} photos, each trained with the "
                 f"photos looking within {info['margin']:.0f} m of it: "
                 + ", ".join(f"{t.core}+{t.photos - t.core}" for t in tiles))
        return tiles, info

    def _describe(self) -> dict:
        from engine.data.colmap import _parse_cameras_bin
        from engine.survey import tiles as T
        model = io.read_model(self.scene / "sparse" / "0")
        cams = _parse_cameras_bin(self.scene / "sparse" / "0" / "cameras.bin")
        fx = float(np.median([c["fx"] for c in cams.values()])) if cams else 1000.0
        z = model.points[:, 2] if len(model.points) else model.centres[:, 2] - 10.0
        lo, hi = (float(v) for v in np.percentile(z, [1.0, 99.0]))
        height = max(0.5, float(np.median(model.centres[:, 2]) - np.median(z)))
        pad = max(2.0, 0.1 * (hi - lo))
        return {"scene": str(self.scene), "registered": len(cube.photo_groups(model.names)),
                "pictures": len(model.names), "tile_load": T.load(model.names),
                "used": len(self.photos.kept), "photos": self.photo_count,
                "points": len(model.points), "sites": self.sites, "pairs": self.pair_count,
                "zrange": (lo - pad, hi + pad), "gsd": height / fx, "height": height,
                "frame": self.frame.to_json(), "timings": self.timings,
                "aligner": self.aligner}


class EngineProcess:
    """:class:`SurveyEngine` run as ``python -m engine.survey.engine`` in its own process.

    Exposes what the studio reads (stage, timings, counts, placed cameras, result, error) as
    the child reports it: one JSON line per change on its stdout, the cameras in an ``.npz``."""

    def __init__(self, roots: list[Path], out: Path, options: SurveyOptions, log: Log) -> None:
        self.roots = [Path(r) for r in roots]
        self.out, self.opts, self._log = Path(out), options, log
        self.work = self.out / "_survey"
        self.frame: SiteFrame | None = None
        self.stage = ""
        self.timings: dict[str, float] = {}
        self.photo_count = self.unusable = self.used = self.pair_count = 0
        self.aligner = aligner_of(options.aligner)
        self.count = (0, 0)
        self.eyes = np.zeros((0, 3))
        self.dirs = np.zeros((0, 3))
        self.site_of = np.zeros(0, dtype=int)
        self.looks = np.zeros((0, 2))
        self.result: dict = {}
        self.error: Exception | None = None
        self.done = threading.Event()
        self.proc: subprocess.Popen | None = None
        self._cams = 0

    def placed_looks(self) -> np.ndarray:
        return self.looks

    @classmethod
    def saved(cls, out: Path, log: Log) -> "EngineProcess | None":
        """A finished survey read back from its folder, to train it again; None if ``out`` holds none."""
        out = Path(out)
        try:
            result = json.loads((out / "survey.json").read_text(encoding="utf-8"))
            with np.load(out / "_survey" / "cameras.npz") as z:
                looks, dirs, site_of, eyes = z["looks"], z["dirs"], z["site_of"], z["eyes"]
        except (OSError, ValueError, KeyError):
            return None
        e = cls(folders_of(result), out, SurveyOptions(), log)
        e.result, e.frame = result, SiteFrame.from_json(result["frame"])
        e.timings = {k: v for k, v in result.get("timings", {}).items() if k in STAGES}
        e.photo_count, e.used, e.pair_count = result["photos"], result["used"], result["pairs"]
        e.looks, e.dirs, e.site_of, e.eyes = looks, dirs, site_of, eyes
        e.aligner = aligner_of(result.get("aligner") or (
            "global" if e.timings.get("mapping", 0.0) > 2.0 else "gps"))
        e.done.set()
        return e

    def start(self) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        opts = json.dumps(self.opts.__dict__)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "engine.survey.engine",
             json.dumps([str(r) for r in self.roots]), str(self.out), opts], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", creationflags=flags)
        threading.Thread(target=self._pump, daemon=True, name="survey-engine-pipe").start()

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            self.proc.terminate()

    def _pump(self) -> None:
        try:
            for line in self.proc.stdout:
                if not line.startswith("{"):
                    if line.strip():
                        self._log(line.rstrip())
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if "log" in msg:
                    self._log(msg["log"])
                if "state" in msg:
                    try:
                        self._apply(msg["state"])
                    except (OSError, KeyError, ValueError) as error:
                        self._log(f"[survey] could not read the alignment's progress: {error}")
            code = self.proc.wait()
            if code != 0 and self.error is None and not self.result:
                self.error = RuntimeError(f"the alignment process stopped (exit {code})")
        except Exception as error:                     # noqa: BLE001
            self.error = error
        finally:
            self.stage = ""
            self.done.set()

    def _apply(self, st: dict) -> None:
        for key in ("stage", "timings", "photo_count", "unusable", "used", "pair_count", "result",
                    "aligner", "count"):
            setattr(self, key, st[key])
        if st["frame"] and self.frame is None:
            self.frame = SiteFrame.from_json(st["frame"])
        if st["error"]:
            self.error = RuntimeError(st["error"])
        if st["cameras"] != self._cams and (self.work / "cameras.npz").exists():
            with np.load(self.work / "cameras.npz") as z:
                looks, dirs, site_of, eyes = z["looks"], z["dirs"], z["site_of"], z["eyes"]
            self.looks, self.dirs, self.site_of = looks, dirs, site_of
            self.eyes = eyes
            self._cams = st["cameras"]


def folders_of(result: dict) -> list[str]:
    """The photo folders a survey's ``result`` was aligned from."""
    return list(result.get("folders") or ([result["folder"]] if result.get("folder") else []))


def replace_file(new: Path, old: Path, patience: float = 3.0) -> bool:
    """Put ``new`` in place of ``old``; Windows refuses while another program reads ``old``."""
    until = time.monotonic() + patience
    while True:
        try:
            new.replace(old)
            return True
        except PermissionError:
            if time.monotonic() > until:
                return False
            time.sleep(0.02)


def _serve(roots: str, out: str, options: str) -> None:
    lock = threading.Lock()

    def emit(obj: dict) -> None:
        with lock:
            sys.stdout.write(json.dumps(obj, default=float) + "\n")
            sys.stdout.flush()

    engine = SurveyEngine([Path(r) for r in json.loads(roots)], Path(out), SurveyOptions(**{
        k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(options).items()}),
        lambda m: emit({"log": m}))
    sent = {"cameras": 0}

    def changed() -> None:
        if len(engine.placed_names) != sent["cameras"]:
            np.savez(engine.work / "cameras.tmp.npz", eyes=engine.eyes, dirs=engine.dirs,
                     site_of=engine.site_of, looks=engine.placed_looks())
            if replace_file(engine.work / "cameras.tmp.npz", engine.work / "cameras.npz"):
                sent["cameras"] = len(engine.placed_names)
        emit({"state": {
            "stage": engine.stage, "timings": engine.timings, "photo_count": engine.photo_count,
            "unusable": engine.unusable, "used": engine.used, "pair_count": engine.pair_count,
            "aligner": engine.aligner, "count": engine.count,
            "result": engine.result, "frame": engine.frame.to_json() if engine.frame else None,
            "error": str(engine.error) if engine.error else "", "cameras": sent["cameras"]}})

    engine.on_change = changed
    engine.run()


if __name__ == "__main__":
    _serve(*sys.argv[1:4])
