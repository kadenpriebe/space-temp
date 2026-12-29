"""Synthetic guard rails for the additional Kok movie holdout."""

import copy
import hashlib
import json
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from space_temp.sweep_time import prefix
from space_temp.temporal import perturbations as p

NAME = "rnd351xy03.aut"


def movie(version):
    doc = {
        "version": version,
        "image_resolution": {"t_m": 11.99, "x_um": 1, "y_um": 1, "z_um": 2},
        "other_data": {"intensity_multiplier": 900.0},
    }
    points = [(i, 0, 1) for i in range(7)]
    if version == "v1":

        def key(t, i):
            return {"_time_point_number": t, "x": i, "y": 0, "z": 1}

        nodes = [
            {
                "id": key(t, i),
                "intensity": 2 * (i + 1),
                "intensity_volume": 2,
                "type": "unknown",
            }
            for t in range(41)
            for i in range(7)
        ]
        # Use reversed edges to check handling of the undirected v1 format.
        links = [
            {"target": key(t, i), "source": key(t + 1, i)}
            for t in range(40)
            for i in range(6)
        ]
        doc["links"] = {"nodes": nodes, "links": links}
    else:
        doc["positions"] = [
            {
                "time_point": t,
                "coords_xyz_px": points,
                "position_meta": {
                    "intensity": [2 * (i + 1) for i in range(7)],
                    "intensity_volume": [2] * 7,
                    "type": ["unknown"] * 7,
                },
            }
            for t in range(41)
        ]
        doc["tracks"] = [
            {"time_point_start": 0, "coords_xyz_px": [pt] * 41} for pt in points[:6]
        ]
    return doc


class PerturbationTests(unittest.TestCase):
    def test_matching_versions_valid_prefix_only(self):
        seen = []
        for version in ("v1", "v2"):
            doc, rows, stats = p.observed(movie(version), NAME)
            self.assertEqual(stats["forecast_n"], 6)
            self.assertEqual(stats["cutoff_n"], 7)
            self.assertEqual(rows[0]["now"], 0.25)
            self.assertEqual(rows[0]["distance"], 3.0)
            self.assertEqual(rows[0]["neighbor"], 1.0)
            self.assertEqual(rows[0]["depth"], 2)
            self.assertEqual(len(doc["positions"]), 21)
            self.assertNotIn("other_data", doc)
            self.assertNotIn("type", doc["positions"][0]["position_meta"])
            self.assertTrue(all(len(t["coords_xyz_px"]) == 21 for t in doc["tracks"]))
            prefix(doc, rows)
            self.assertTrue(all("future" not in r for r in rows))
            seen.append((doc, rows))
        self.assertEqual(*seen)

    def test_post_cutoff_changes_cannot_change_any_predictor(self):
        for version in ("v1", "v2"):
            raw = movie(version)
            altered = copy.deepcopy(raw)
            altered["other_data"]["intensity_multiplier"] = -100
            if version == "v1":
                for node in altered["links"]["nodes"]:
                    if node["id"]["_time_point_number"] > 20:
                        node["intensity"] = object()
                altered["links"]["links"] = [
                    link
                    for link in altered["links"]["links"]
                    if link["source"]["_time_point_number"] <= 20
                ]
            else:
                for frame in altered["positions"][21:]:
                    frame["position_meta"] = None
                for track in altered["tracks"]:
                    track["coords_xyz_px"] = track["coords_xyz_px"][:21]
            self.assertEqual(p.observed(raw, NAME), p.observed(altered, NAME))

    def test_attrition_is_a_scoring_outcome(self):
        doc = movie("v1")
        baseline, _, _ = p.observed(doc, NAME)

        def node(t, i):
            return {"_time_point_number": t, "x": i, "y": 0, "z": 1}

        edges = doc["links"]["links"]
        edges.extend(
            [
                {"source": node(20, 0), "target": node(21, 6)},
                {"source": node(20, 6), "target": node(21, 1)},
            ]
        )
        edges.remove({"source": node(30, 2), "target": node(29, 2)})
        doc["links"]["nodes"][40 * 7 + 3]["intensity"] = None
        self.assertEqual(p.observed(doc, NAME)[0], baseline)
        outcomes = p._outcomes(doc, baseline)
        self.assertEqual(
            [r["status"] for r in outcomes],
            [
                "division_or_branch",
                "merged",
                "ended_or_missing_link",
                "missing_target",
                "ok",
                "ok",
            ],
        )
        self.assertTrue(all(np.isnan(r["future"]) for r in outcomes[:4]))
        self.assertEqual(outcomes[4]["future"], 1.25)

    def test_separate_resolver_preserves_all_ids_and_scale(self):
        doc = movie("v2")
        doc["tracks"][1]["coords_xyz_px"] = doc["tracks"][1]["coords_xyz_px"][:26]
        doc["positions"][-1]["position_meta"]["intensity"] = [40] * 7
        content = json.dumps(doc).encode()
        record = p.Recording("", "simulated", 0, 0, hashlib.sha256(content).hexdigest())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(p.RECORDINGS, {NAME: record}, clear=True),
        ):
            path = Path(tmp) / NAME
            path.write_bytes(content)
            _, rows, _ = p.load_prefix(path)
            labels = p.resolve_outcomes(path)
            self.assertEqual([r["track"] for r in rows], [r["track"] for r in labels])
            self.assertEqual(labels[0]["future"], 5.0)
            self.assertEqual(labels[1]["status"], "ended_or_missing_link")
            self.assertEqual(labels[1]["movie"], path.stem)

    def test_exclusion_reasons(self):
        doc = movie("v2")
        doc["positions"].pop(20)
        self.assertEqual(p.observed(doc, NAME)[2]["status"], "no_cutoff_scale")
        doc = movie("v2")
        doc["positions"].pop(18)
        self.assertEqual(p.observed(doc, NAME)[2]["status"], "no_complete_prefix")
        doc["image_resolution"]["t_m"] = 5
        with self.assertRaisesRegex(ValueError, "12-minute"):
            p.observed(doc, NAME)

    def test_expected_groups_and_no_originals(self):
        self.assertEqual(
            Counter(r.condition for r in p.RECORDINGS.values()),
            {
                "ablation": 6,
                "ablation_palbociclib": 4,
                "IWP2": 3,
                "CHIR": 3,
                "WntCond": 3,
            },
        )
        self.assertEqual(len({p.acquisition(n) for n in p.RECORDINGS}), 9)
        self.assertTrue(set(p.RECORDINGS).isdisjoint(p.FILES))
        checksums = {r.sha256 for r in p.RECORDINGS.values()}
        self.assertEqual(len(checksums), 19)
        self.assertTrue(checksums.isdisjoint(r[2] for r in p.FILES.values()))

    def test_archive_range_matches_zip_and_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.zip"
            data = b"aut payload"
            filename = p.RECORDINGS[NAME].member(NAME)
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
                out.writestr("padding", b"x")
                out.writestr(filename, data)
                item = out.getinfo(filename)
            record = p.Recording(
                p.ABLATION,
                "ablation",
                item.header_offset,
                item.compress_size,
                hashlib.sha256(data).hexdigest(),
            )
            with patch.dict(p.RECORDINGS, {NAME: record}, clear=True):
                extracted = p.fetch(path)
                chunk = path.read_bytes()[record.offset :]
                self.assertEqual(p.unpack(chunk, record.offset, NAME), extracted[NAME])
                with self.assertRaisesRegex(ValueError, "header"):
                    p.unpack(chunk[1:], record.offset, NAME)
                target = Path(tmp) / "cache"
                p.ensure_files(target, path)
                (target / NAME).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Checksum"):
                    p.ensure_files(target, path)
                self.assertEqual((target / NAME).read_bytes(), b"corrupt")


if __name__ == "__main__":
    unittest.main()
