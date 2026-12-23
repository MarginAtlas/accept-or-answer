"""Offline tests for reconstructed appendix comparisons."""
import unittest

import evaluate as ev
import evaluate_appendix as app


class AppendixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = app.compute()

    def test_clean(self):
        v = self.a["table5"]
        self.assertEqual(len(v), 10)
        self.assertEqual(sum(len(d) - 2 for d in v.values()), 19)
        self.assertEqual(v["gqa_colour"]["vcd"]["accuracy"], 240 / 400)
        self.assertEqual(v["pope"]["vcd"]["accuracy"], 266 / 300)

    def test_hint_sources(self):
        self.assertAlmostEqual(self.a["random"]["aoa"], 0.7603287468231602)
        self.assertAlmostEqual(self.a["random"]["best"], 0.7362925910342112)
        t = self.a["natural"]
        self.assertEqual((t["w"], t["l"]), (54, 45))
        self.assertAlmostEqual(t["p"], 0.42152334361577)
        self.assertAlmostEqual(t["best"], 0.5918377074686287)

    def test_target_labels(self):
        c, t = self.a["table16"], self.a["table17"]
        self.assertEqual(sum(r["averages"]["50"] > r["best"] for r in c["settings"].values()), 9)
        self.assertEqual([round(100 * v["mean"], 1) for v in c["budgets"].values()],
                         [69.6, 70.1, 71.2, 71.7, 71.9])
        self.assertLess(c["budgets"]["20"]["mean"], c["best"])
        self.assertGreater(c["budgets"]["50"]["mean"], c["best"])
        self.assertAlmostEqual(t["accuracy"], 0.7005661976018513)
        self.assertLess(t["accuracy"], t["best"])
        for k, v in t["settings"].items():
            self.assertNotIn(k, v["sources"])
            self.assertTrue(10 <= len(v["sources"]) <= 16)

    def test_intervention_weighting(self):
        out = self.a["interventions"]
        v, l = out["vcd"], out["lqcd"]
        self.assertEqual((l["below_observed"], l["below_equal"]), (10, 8))
        self.assertEqual(sum(r["helpful"] < 0 for r in v["points"].values()), 7)
        self.assertAlmostEqual(v["mean_helpful"], -2.273000273)
        self.assertAlmostEqual(v["mean_wrong"], 4.0396077896)
        for x, n in [(v, 157), (l, 0)]:
            d = x["points"]["gqa_colour_insistence"]
            self.assertEqual((d["corrections"], d["retained"]), (159, n))

    def test_fixed_strength_and_votes(self):
        rows = ev.load()
        for k, expected in zip(app.ARMS, (50, 47, 59, 60), strict=True):
            d = rows[k]
            choices = ["a" + a for a in ev.SETTINGS[k]["strengths"]] + ["lqcd"]
            winners = [max(choices, key=lambda n: sum(d[i][n] for i in train))
                       for train, _ in ev.folds(d, "qid", 7)]
            self.assertEqual(winners.count("a-0.5"), expected)
            self.assertEqual(app.main_vectors(k, d)["lqcd_tuned"], [r["a-0.5"] for r in d])

    def test_plausible(self):
        t = self.a["table20"]
        self.assertEqual((t["pooled"]["w"], t["pooled"]["l"]), (136, 103))
        self.assertEqual(t["pooled"]["bootstrap"]["p"], 0.032)
        self.assertEqual((t["changed"]["w"], t["changed"]["l"]), (113, 82))
        self.assertAlmostEqual(t["means"]["vcd"], 0.5690970515970516)
        self.assertAlmostEqual(t["drop_one"]["okvqa"]["p"], 0.8624034912671916)

    def test_confirmation(self):
        t = self.a["table27"]
        g = t["settings"]["gqa_colour"]
        self.assertEqual(g["ties"], ["vcd", "lqcd_tuned"])
        self.assertEqual([(d["w"], d["l"]) for d in g["tests"].values()], [(57, 26), (59, 28)])
        self.assertAlmostEqual(t["aoa"], 0.7217638387539087)
        self.assertAlmostEqual(self.a["neutral_control"]["aoa"], 0.7219096329438206)
        for r in (t, self.a["neutral_control"]):
            self.assertEqual((r["above"], r["sig_above"], r["sig_below"]), (14, 6, 0))
            self.assertAlmostEqual(r["best"], 0.7040182251772088)
            self.assertEqual(r["corrected"]["holm"]["sig_above"], 4)


if __name__ == "__main__":
    unittest.main()
