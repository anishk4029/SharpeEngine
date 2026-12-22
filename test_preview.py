import unittest
import numpy as np
import pandas as pd
from rebalance import validate, preview


class Tests(unittest.TestCase):
    def test_preview(self):
        random = np.random.default_rng(25)
        prices = pd.DataFrame(100*np.exp(random.normal(0,0.015,(253,3)).cumsum(axis=0)),columns=['A','B','C'])
        positions = validate([dict(symbol='C',shares=3),dict(symbol='A',shares=2),dict(symbol='B',equity=250)])
        def nearest(points,r,v):
            return min(points,key=lambda p:(p['return']-r)**2+(p['vol']-v)**2)
        trades,total,cur,target,*_ = preview(positions,prices,prices,nearest)
        self.assertAlmostEqual(total,250+2*prices.A.iloc[-1]+3*prices.C.iloc[-1])
        self.assertAlmostEqual(trades['Target %'].sum(),100)
        self.assertAlmostEqual(trades.loc[trades.Action=='Sell','Trade USD'].sum(),
                               trades.loc[trades.Action=='Buy','Trade USD'].sum(),places=2)
        self.assertTrue((trades['Target shares']>=0).all())
        with self.assertRaises(ValueError):
            preview(positions,prices.drop(columns='B'),prices,nearest)

    def test_validation(self):
        for rows in [[dict(symbol='A',shares=1)]*2,[dict(symbol='A',shares=1),dict(symbol='B',shares=-1)]]:
            with self.assertRaises(ValueError):
                validate(rows)
