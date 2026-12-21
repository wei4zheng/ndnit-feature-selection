"""Checks for the supplementary analyses."""
import hashlib
import unittest
from unittest.mock import patch
import supplement as sup
import numpy as np
import pandas as pd


@unittest.skipUnless(len(list(sup.S.glob('*bankrupt_*.csv'))) == 32, 'no Slovak data')
class Samples(unittest.TestCase):
    def test_paper(self):
        df = sup.slovakia(sup.S)
        digest = hashlib.sha256(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()
        self.assertEqual(digest, 'aa54fb8e88c7de520fadb2b4b3ad376544ce1b935e63473e5e88209a7e89ed76')

    def test_sequential(self):
        df, total = sup.records(sup.S)
        with patch.object(sup, 'records', return_value=(df, total)):
            sample = sup.sequential(sup.S, sup.SEED)
        train = sample[sample.part == 'train']
        test = sample[sample.part == 'test']
        self.assertEqual(set(train.year), {2013, 2014})
        self.assertEqual(set(test.year), {2015, 2016})
        for _, group in sample.groupby('year'):
            self.assertEqual(len(group), 41*group.bankrupt.sum())
        early, full = sup.links(df, 2014), sup.links(df)
        self.assertEqual(len(set(early[train.index])), len(train))
        self.assertEqual(len(set(full[test.index])), len(test))
        self.assertTrue(set(full[train.index]).isdisjoint(full[test.index]))

        controls = full[train.index[train.bankrupt == 0]]
        future = df.year >= 2015
        changed = df.copy()
        changed.loc[future, 'bankrupt'] = np.random.default_rng(1).permutation(df.bankrupt[future])
        later = future & np.isin(full, controls)
        changed.loc[df.index[later][0], 'bankrupt'] = 1
        with patch.object(sup, 'records', return_value=(changed, total)):
            other = sup.sequential(sup.S, sup.SEED)
        pd.testing.assert_frame_equal(train, other[other.part == 'train'])
        lost = set(full[later & (changed.bankrupt == 1)])
        self.assertGreater(len(lost), 0)
        self.assertEqual(other.attrs['training_controls_later_bankrupt'], len(lost))
        self.assertEqual(other.attrs['test_bankrupt_firms_lost'], len(lost))
        self.assertTrue(lost.isdisjoint(full[other.index[other.part == 'test']]))


class Fits(unittest.TestCase):
    def test_same_columns(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(120, 5))
        x[:100, 1] = 0
        x[:100, 3] = 1
        y = rng.integers(2, size=100)
        _, a, b = sup.prepare(x, np.arange(100), np.arange(100, 120))
        for c in sup.CLASSIFIERS:
            p = sup.predict(c, 3, a, b, y, [4, 2, 0, 1])
            q = sup.predict(c, 3, a, b, y, range(5))
            np.testing.assert_array_equal(p, q)

    def test_cut_tie(self):
        y = np.array([1, 0, 1, 0]+[0]*16)
        p = np.array([2, 1, 1, 1]+[0]*16)
        self.assertAlmostEqual(sup.expected_recall(y, p), 2/3)


if __name__ == '__main__':
    unittest.main()
