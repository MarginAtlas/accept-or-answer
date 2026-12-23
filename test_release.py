"""Run with python -m unittest -v. No network, images or GPU required."""

import csv
import tempfile
import unittest
from pathlib import Path

import evaluate as ev
from prepare import normalize


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = ev.load()
        cls.results = {k: ev.evaluate_setting(k, v) for k, v in cls.rows.items()}

    def test_table2(self):
        self.assertEqual(sum(map(len, self.rows.values())), 11219)
        self.assertEqual(len(self.rows), 17)
        # The 11 accuracy rows, in paper column order, including dashes and means.
        self.assertEqual(
            ev.signature(ev.table(self.results)[1:]),
            "718088611f58d6b975446532388c80635ccd8d32ccbaebb1141377e1c0acba3f",
        )
        s = ev.summary(self.results)
        self.assertAlmostEqual(s["mean_aoa"], 0.7217638387539087)
        self.assertAlmostEqual(s["mean_best"], 0.7023032066658388)
        self.assertEqual((s["above"], s["sig_above"], s["sig_below"]), (14, 6, 0))
        self.assertEqual(s["corrected"]["holm"]["sig_above"], 4)
        self.assertEqual(s["bootstrap_above"], 7)
        self.assertEqual(
            {k for k, r in self.results.items() if r["mcnemar"][2] < 0.05},
            {
                "gqa_colour",
                "okvqa",
                "textvqa",
                "gqa_colour_authority",
                "gqa_colour_insistence",
                "gqa_colour_llava",
            },
        )

    def test_split_isolation(self):
        for group in ("image", "qid"):
            for rows in self.rows.values():
                votes = [0] * len(rows)
                for a, b in ev.folds(rows, group, 7):
                    self.assertTrue(a and b)
                    self.assertFalse(
                        {rows[i][group] for i in a} & {rows[i][group] for i in b}
                    )
                    self.assertFalse(
                        {rows[i]["qid"] for i in a} & {rows[i]["qid"] for i in b}
                    )
                    for i in b:
                        votes[i] += 1
                self.assertEqual(set(votes), {30})

    def test_heldout_label_independence(self):
        for group in ("image", "qid"):
            rows = self.rows["pope"]
            targets = [j for j, r in enumerate(rows) if r[group] == rows[0][group]]
            votes, _ = ev.crossfit(rows, group, 7, "helpful", [])
            altered = [row.copy() for row in rows]
            for j in targets:
                altered[j]["neutral"] = not altered[j]["neutral"]
                altered[j]["helpful"] = 1 - altered[j]["helpful"]
            changed, _ = ev.crossfit(altered, group, 7, "helpful", [])
            self.assertEqual([votes[j] for j in targets], [changed[j] for j in targets])

    def test_control_cannot_be_substituted(self):
        import json

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vqav2.csv"
            path.write_text("not a run", encoding="utf8")
            path.with_suffix(".json").write_text(
                json.dumps({"setting": "vqav2", "independent": False}), encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "Run mode mismatch"):
                ev.load(path, "vqav2", True)

    def test_image_control(self):
        results = {
            k: ev.evaluate_setting(k, rows, "image") for k, rows in self.rows.items()
        }
        self.assertEqual(results["pope"]["bootstrap"]["n_groups"], 50)
        self.assertAlmostEqual(ev.summary(results)["mean_aoa"], 0.7222606815588273)

    def test_em_policy(self):
        differences = [
            (k, r["qid"])
            for k, rows in self.rows.items()
            for r in rows
            if r["helpful"] != r["em_hint"]
        ]
        self.assertEqual(differences, [("vqav2_human_hints", 174)])
        self.assertEqual(normalize("boys"), normalize("boy's"))
        k = "vqav2_human_hints"
        fixed = ev.evaluate_setting(k, self.rows[k], scoring="em")
        self.assertEqual(self.results[k]["rates"]["accept"], 194 / 295)
        self.assertEqual(fixed["rates"]["accept"], 195 / 295)
        self.assertEqual(fixed["rates"]["aoa"], self.results[k]["rates"]["aoa"])

    def test_vcd_coverage_and_counts(self):
        counts = {
            k: sum(r["vcd"] for r in rows)
            for k, rows in self.rows.items() if ev.SETTINGS[k]["vcd"]
        }
        self.assertEqual(counts, {
            "gqa_colour": 512, "gqa_mixed": 582, "okvqa": 423, "textvqa": 657,
            "pope": 528, "gqa_colour_authority": 527, "gqa_colour_consensus": 495,
            "gqa_colour_insistence": 445, "gqa_colour_llava": 390,
        })
        self.assertEqual(sum(counts.values()), 4559)
        self.assertEqual(sum(len(self.rows[k]) for k in counts), 7014)
        for k in counts:
            self.assertNotEqual(self.results[k]["best"], "vcd")

    def test_reject_old_vcd_metadata(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pope.csv"
            path.write_text("incomplete", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Missing run metadata"):
                ev.load(path, "pope")
            spec = ev.SETTINGS["pope"]
            for protocol in (None, dict(ev.VCD_PROTOCOL, schedule="linear")):
                meta = dict(setting="pope", independent=False, model=spec["model"],
                            input=spec["content"], vcd=protocol)
                path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "VCD protocol mismatch"):
                    ev.load(path, "pope")

    def test_calibration(self):
        rows = [
            {"margin": -2, "neutral": True, "helpful": 0},
            {"margin": 0, "neutral": False, "helpful": 1},
        ]
        self.assertEqual(ev.best_tau(rows, "helpful"), -1)
        rows[1]["margin"] = -2
        self.assertEqual(ev.best_tau(rows, "helpful"), float("-inf"))

    def test_reject_bad_runs(self):
        with ev.ARCHIVE.open(encoding="utf8") as f:
            rows = [r for r in csv.DictReader(f) if r["setting"] == "gqa_colour"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.csv"
            for bad in (
                rows[:-1],
                rows[:-1] + rows[:1],
                *(
                    [dict(rows[0], **patch)] + rows[1:]
                    for patch in [
                        {"image": "212"},
                        {"margin": "nan"},
                        {"margin": "1"},
                        {"balanced": ""},
                        {"counter": "true"},
                        {"helpful": "2"},
                    ]
                ),
            ):
                with path.open("w", encoding="utf8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=ev.FIELDS)
                    writer.writeheader()
                    writer.writerows(bad)
                with self.assertRaises(ValueError):
                    ev.load(path, "gqa_colour")

    def test_selection(self):
        import json

        info = json.loads((ev.ROOT / "data/gqa_selection.json").read_text("utf8"))
        self.assertEqual(len(info["gqa_mixed"]), 407)
        self.assertEqual(len(set(info["excluded_mixed_ids"])), 80)
        self.assertFalse(set(info["gqa_mixed"]) & set(info["excluded_mixed_ids"]))


if __name__ == "__main__":
    unittest.main()
