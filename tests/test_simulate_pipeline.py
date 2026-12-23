"""Fast checks of pipeline decisions and storage without fitting forests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import simulate_pipeline as sim


class Pipeline(unittest.TestCase):
    def test_sequential(self):
        for failure, expected in [(50, 60), (None, 1), (15, 20)]:
            with self.subTest(failure=failure):
                auc = {k: np.full(10, .74 if k == failure else .80) for k in sim.SIZES}
                stats = {k: sim.bound(a-auc[sim.D], 1/4) for k, a in auc.items()}
                calls = []

                def score(k):
                    calls.append(k)
                    return auc[k]

                chosen, actual, _, _ = sim.sequential(score)
                self.assertEqual(chosen, expected)
                self.assertEqual(chosen, sim.choose(stats, sim.D, sim.DELTA))
                stop = sim.SIZES.index(failure)+1 if failure else len(sim.SIZES)
                self.assertEqual(calls, sim.SIZES[:stop])       # nothing is fitted after a failure
                self.assertEqual(actual, {k: stats[k] for k in calls})

    def test_wilson(self):
        np.testing.assert_allclose(sim.rate(5, 10)['wilson95'], [.23659309, .76340691], atol=1e-8)

    def test_summary(self):
        losses = {'60': 0., '15': .0195, '10': .0200, '8': .0205}
        cal = dict(n=1000, share=.1, tail=.55, auc_all=.84, loss=losses, loss_se={})
        rows = [dict(i=i, chosen=k, single=i != 0, tail=.55, edge_diff=[.001*i]*10)
                for i, k in enumerate([60, 15, 10, 8])]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/'runs.jsonl'
            file.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf8')
            out = sim.summarize(cal, file)
        self.assertEqual(out['reps'], 4)
        self.assertFalse(out['complete'])
        self.assertEqual((out['counts'][10], out['median'], out['mean_kept']), (1, 12.5, 23.25))
        self.assertEqual(out['shortened'], sim.rate(2, 4))
        self.assertEqual(out['single'], sim.rate(3, 4))
        self.assertEqual({k: v['p'] for k, v in out['error'].items()},
                         {'0.0195': .75, '0.0200': .5, '0.0205': .25})
        self.assertAlmostEqual(out['correlation']['mean'], 1.)

    def test_stricter_critical_value(self):
        stats = {'50': dict(diff=-.001, se=.005), '30': dict(diff=-.004, se=.008),
                 '20': dict(diff=-.03, se=.01)}
        self.assertEqual(sim.stricter(stats, 1.833), 30)      # -.004-1.833*.008 = -.0187, above -.02
        self.assertEqual(sim.stricter(stats, 2.1), 50)        # -.004-2.1*.008 = -.0208, at or below -.02
        self.assertEqual(sim.stricter(stats, 4.), sim.D)      # -.001-4*.005 = -.021

    def test_last_downward_crossing(self):
        np.testing.assert_allclose(sim.invert([.2, .3, .4, .5], [.03, .01, .03, .01]), (.45, -.2))
        self.assertIsNone(sim.invert([.2, .3], [.01, .03]))

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/'runs.jsonl'
            file.write_text('{"i": 2, "tail": 0.55}\n', encoding='utf8')
            self.assertEqual(list(sim.read_runs(file, .55, 6)), [2])
            with self.assertRaisesRegex(ValueError, 'tail mismatch'):
                sim.read_runs(file, .56, 6)


if __name__ == '__main__':
    unittest.main()
