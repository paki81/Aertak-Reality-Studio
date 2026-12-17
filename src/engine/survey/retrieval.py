# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Pairs of photos that look alike, for photos without GPS: their sequence only pairs neighbours,
so separate clips (or far parts of one) showing the same place are never matched. Each photo's
SIFT descriptors are summed into a VLAD signature (residuals to WORDS visual words, a codebook
learned from the photos themselves); each photo is then paired with its NEAREST most alike.
Groups of photos the matches still leave apart are then paired in full (:func:`pairs_between`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.sfm.database import MAX_IMAGE_ID, Database

WORDS = 64
SAMPLE = 100  # descriptors of each photo the codebook learns from
NEAREST = 10
TIED = 50        # inliers of a pair that ties its two photos together
MOST_BETWEEN = 20_000  # pairs tried between the groups left apart


def codebook(sample: np.ndarray, words: int = WORDS, rounds: int = 10, seed: int = 0) -> np.ndarray:
    """``words`` centres of the rows of ``sample`` by k-means."""
    rng = np.random.default_rng(seed)
    centres = sample[rng.choice(len(sample), min(words, len(sample)), replace=False)].copy()
    for _ in range(rounds):
        word = _nearest(sample, centres)
        for k in range(len(centres)):
            mine = sample[word == k]
            if len(mine):
                centres[k] = mine.mean(0)
    return centres


def _nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return (x @ centres.T - 0.5 * (centres * centres).sum(1)).argmax(1)


def signature(descriptors: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The VLAD of a photo: per word the sum of its descriptors' residuals, each word's part
    and then the whole (after a square root of each value) of unit length."""
    v = np.zeros_like(centres)
    if len(descriptors):
        x = descriptors.astype(np.float32)
        word = _nearest(x, centres)
        np.add.at(v, word, x - centres[word])
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    v = np.sign(v) * np.sqrt(np.abs(v))
    v = v.reshape(-1)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def alike(descriptors: list[np.ndarray], nearest: int = NEAREST, seed: int = 0) -> set[tuple[int, int]]:
    """(i, j), i < j: each photo with the ``nearest`` others most alike."""
    rng = np.random.default_rng(seed)
    sample = np.concatenate([d[rng.choice(len(d), min(SAMPLE, len(d)), replace=False)] for d in descriptors
                             if len(d)]).astype(np.float32)
    centres = codebook(sample, seed=seed)
    sig = np.stack([signature(d, centres) for d in descriptors])
    score = sig @ sig.T
    np.fill_diagonal(score, -np.inf)
    best = np.argsort(-score, axis=1)[:, :nearest]
    return {(min(i, int(j)), max(i, int(j))) for i, row in enumerate(best) for j in row}


def similar_pairs(database: Path, names: list[str], nearest: int = NEAREST) -> set[tuple[str, str]]:
    """Name pairs (a < b) of the photos most alike, from their descriptors in the database."""
    with Database(database) as db:
        ids = db.image_ids()
        found = [n for n in names if n in ids]
        descriptors = [np.asarray(db.read_features(ids[n])[1]) for n in found]
    if len(found) < 3:
        return set()
    return {tuple(sorted((found[i], found[j]))) for i, j in alike(descriptors, nearest)}


def apart(names: list[str], tied: list[tuple[str, str]]) -> list[list[str]]:
    """The groups of ``names`` that the ``tied`` pairs connect, largest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    at = {n: k for k, n in enumerate(names)}
    ij = np.array([(at[a], at[b]) for a, b in tied if a in at and b in at], int).reshape(-1, 2)
    _, label = connected_components(coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])),
                                               shape=(len(names), len(names))), directed=False)
    groups: dict[int, list[str]] = {}
    for n, k in zip(names, label):
        groups.setdefault(int(k), []).append(n)
    return sorted(groups.values(), key=len, reverse=True)


def between(groups: list[list[str]], most: int = MOST_BETWEEN) -> set[tuple[str, str]]:
    """Every pair (a < b) of photos of different groups; of evenly spaced photos of each group
    when that is more than ``most``."""
    step = 1
    while True:
        some = [g[::step] for g in groups]
        sizes = np.array([len(g) for g in some])
        if (sizes.sum() ** 2 - (sizes ** 2).sum()) // 2 <= most or step >= max(map(len, groups)):
            break
        step += 1
    out = {tuple(sorted((a, b))) for k, g in enumerate(some) for h in some[k + 1:] for a in g for b in h}
    return out if len(out) <= most else set(sorted(out)[::len(out) // most + 1])


def tied_pairs(database: Path) -> list[tuple[str, str]]:
    """The pairs of photos that the matches so far tie together."""
    with Database(database) as db:
        name = {i: n for n, i in db.image_ids().items()}
        return [(name[a], name[b]) for a, b in (divmod(row[0], MAX_IMAGE_ID) for row in db.db.execute(
            "select pair_id from two_view_geometries where rows >= ?", (TIED,))) if a in name and b in name]


def pairs_between(database: Path, names: list[str], located: set[str] = frozenset()) -> tuple[int, set[tuple[str, str]]]:
    """(groups, pairs): the groups of photos that the matches so far leave apart, and the pairs
    to try between them; none when all hang together. With ``located`` photos, only the groups
    without any of them count: GPS already says which of the others lie apart."""
    groups = apart(names, tied_pairs(database))
    if not located:
        return len(groups), between(groups) if len(groups) > 1 else set()
    loose = [g for g in groups if not located.intersection(g)]
    alone = {n for g in loose for n in g}
    rest = [n for n in names if n not in alone]
    return len(loose), between([rest, *loose]) if loose and rest else set()


def matched_with(database: Path, names: list[str], these: list[str]) -> list[str]:
    """``these`` and the photos of ``names`` that the matches tie to them."""
    some, wanted = set(these), set(these)
    for a, b in tied_pairs(database):
        if a in some or b in some:
            wanted |= {a, b}
    return [n for n in names if n in wanted]
