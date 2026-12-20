"""Synthetic checks independent of the survey cache and shipped geometry."""
import unittest

import numpy as np
from shapely import Polygon

from fairing import curvature, fair
from ground_cover import GRASS, GRAVEL, PAVED, PITCH
from junctions import Crossing
from loose_edges import MIXED, encode_edges
from markings import connected, cubics
from materials import overlay


class Edges(unittest.TestCase):
    def test_shallow_band(self):
        # Even a shallow boundary walks through every sub-texel phase.
        # Reconstruct the zero crossing from the four-bit signed distance.
        n = 256
        for slope in (.0103, -.0237, .077):
            def line(x):
                return 104.3063 + slope*x
            tag = np.full((n,n), GRAVEL, np.uint8)
            gap = np.full_like(tag, 15)
            overlay(tag, gap, PAVED, Polygon([(-3,-1),(n+3,-1),(n+3,line(n+3)),(-3,line(-3))]))
            d = np.where(tag==PAVED, gap-.5, .5-gap)
            y = np.argmax(d<0, axis=0)
            x = np.arange(n)
            a,b = d[y-1,x], d[y,x]
            residual = (y-.5 + a/(a-b) - line(x+.5))*PITCH
            self.assertLess(np.max(np.abs(residual)), .022)

    def test_mixed_border_only_where_marked(self):
        tag = np.full((64,64), GRASS, np.uint8)
        tag[:,32:] = GRAVEL
        tag[30:33] = PAVED
        plain = tag | 240
        # The same grass-gravel cut runs through a paved road and
        # extends beyond the observed window on both ends.
        window = np.array([[17,10],[42,10],[42,47],[17,47]], float)
        data = encode_edges(plain.copy(), tag, [(.78,window)], np.zeros(2))
        mixed = (data & 15) == MIXED
        self.assertFalse(mixed[:9].any() or mixed[49:].any())
        self.assertFalse(mixed[29:34].any())
        self.assertTrue(np.all(plain[~mixed] == data[~mixed]))
        self.assertGreater(mixed[20].sum(), 4)
        row = data[20,mixed[20]] >> 4
        self.assertTrue(np.all((row>0)&(row<15)))
        self.assertTrue(np.all(np.diff(row.astype(int))>0))

    def test_periodic_fairing_rejects_a_wavy_circle(self):
        t = np.arange(512) * (2*np.pi/512)
        unit = np.column_stack((np.cos(t), np.sin(t)))
        radius = 58
        clean = radius*unit
        noisy = (radius + .042*np.sin(80*t))[:,None]*unit
        smooth = fair(noisy)
        self.assertLess(np.max(np.abs(curvature(smooth)-1/radius)), .001)
        self.assertLess(np.max(np.linalg.norm(smooth-clean,axis=1)), .008)

    def test_periodic_paint_position_and_tangent(self):
        t = np.linspace(0,2*np.pi,181)
        q = 15*np.column_stack((np.cos(t),np.sin(t)))
        q[-1] = q[0]
        rows = np.vstack(list(cubics(q,.155)))
        rows = rows[np.argsort(rows[:,4])]
        d = rows[:,2:4]-rows[:,:2]
        perp = np.column_stack((-d[:,1], d[:,0]))
        tan = d[:,None]+perp[:,None]*rows[:,5:7,None]
        tan /= np.linalg.norm(tan,axis=2)[:,:,None]
        np.testing.assert_allclose(tan[:,1],np.roll(tan[:,0],-1,axis=0),atol=1e-9)
        np.testing.assert_allclose(rows[:,2:4],np.roll(rows[:,:2],-1,axis=0),atol=1e-9)
        for u in np.linspace(0,1,61):
            h = u*(1-u)*((1-u)*rows[:,5]-u*rows[:,6])
            xy = rows[:,:2] + u*d + h[:,None]*perp
            self.assertLess(np.max(np.abs(np.linalg.norm(xy,axis=1)-15)),.0004)

    def test_junction_changes_the_branch_only(self):
        junction = Crossing()
        junction.open['R'] = [(0,1)]
        path = np.column_stack((np.arange(25.),np.zeros(25)))
        junction.white = [path]
        tips = {'R':np.array([[.0,.14],[18.5,.3]])}
        lines,_ = connected(junction,tips)
        for tip in tips['R']:
            self.assertLess(np.linalg.norm(lines[0]-tip, axis=1).min(),1e-9)
        np.testing.assert_array_equal(path[:,1],0)
        self.assertEqual(lines[0][10,1],0)
        tips['R'][1,1] = 1.5
        with self.assertRaises(ValueError):
            connected(junction,tips)


if __name__ == '__main__':
    unittest.main()
