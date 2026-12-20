"""Synthetic checks independent of the survey cache and shipped geometry."""
import unittest

import numpy as np
from shapely import Polygon

from fairing import curvature, fair
from footings import estimate, foreground, profile
from ground_cover import GRASS, GRAVEL, PAVED, PITCH
from junctions import Crossing, divider, splice
from loose_edges import MIXED, encode_edges
from markings import connected, cubics
from materials import overlay
from walls import measure_envelope


class BarrierHeights(unittest.TestCase):
    def test_independent_pit_wall_and_road_across_gate(self):
        # A welded material change, a gate, and a parallel wall 2 m away.
        x = np.array([0., 2.5, 4., 4., 7., 10., 12., 16., 0., 4., 10.])
        y = np.r_[np.zeros(8),[2.]*3]
        levels = .065*x + np.r_[[0.]*6,[1.]*2,[2.]*3]
        wall = dict(xy=np.column_stack((x,y)),size=[3,3,2,3])
        np.testing.assert_allclose(profile(wall,levels),levels,atol=1e-8)

    def test_isolated_return_on_a_sustained_grade(self):
        x = np.arange(51.)*2
        wall = dict(xy=np.column_stack((x,x*0)),size=[len(x)])
        for anomaly in [-2.,1.]:
            h = .081*x
            h[25] += anomaly
            fit = profile(wall,h)
            self.assertLess(np.max(abs(fit-.081*x)),.025)
            self.assertLess(np.max(abs(np.diff(fit,2))),.005)

    def test_bank_behind_grandstand(self):
        # The lower road-facing plane is intact. Swapping the high bank
        # for a drop behind the face should produce the same profile.
        z = np.array([[rear,11.94,11.91,11.88,11.85,11.82] for rear in (18.,7.,18.)])
        gap = np.zeros_like(z)
        gap[-1] = 3.
        level,slope,weight = foreground(z,gap)
        np.testing.assert_allclose(level,12.)
        np.testing.assert_allclose(slope,-.04)
        np.testing.assert_allclose(weight,[1.,1.,0.])

    def test_opposite_side_of_a_retaining_wall(self):
        # The pit or service road is several metres higher or lower.
        for step in (-4.,2.):
            samples = np.array([[step,np.sign(step)*.18,.018,.036,.066,.102]])
            self.assertLess(abs(estimate(samples)[0]),.02)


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

    def test_gate_ends_are_closed_but_the_opening_remains_clear(self):
        x = np.arange(12.)
        class Site:
            t = {'L':np.column_stack((x,x*0+1.)), 'R':np.column_stack((x,x*0-1.)),
                 'N':np.tile([0.,1.],(len(x),1))}
        walls = [np.array([[0.,8.],[3.-1e-9,8.]]),
                 np.array([[8.+1e-9,9.],[11.,9.]]),
                 np.array([[0.,-4.],[11.,-4.]])]
        result = measure_envelope(Site(),walls)
        np.testing.assert_array_equal(result['gapL'],(x>3)&(x<8))
        np.testing.assert_allclose(result['dL'][[3,8]],[7,8])
        self.assertFalse(result['gapR'].any())

    def test_pit_divider_continuous_across_taper_and_survey_frames(self):
        x = np.arange(100.)
        path = np.column_stack((x,np.zeros_like(x)))
        leg = {'path': path, 'N': np.tile([0.,1.],(len(x),1))}
        lane = divider(leg,(5,-2.),(27,-2.),(45,-1.4),(68,-1.4))
        np.testing.assert_allclose(lane[:23,1],-2.)
        np.testing.assert_allclose(lane[40:,1],-1.4)
        self.assertTrue((np.diff(lane[:,1])>=-1e-12).all())
        end = path[76:]-[0.,1.4]
        joined = splice(lane,end)
        rows = np.vstack(list(cubics(joined,.16)))
        rows = rows[np.argsort(rows[:,4])]
        np.testing.assert_allclose(rows[:-1,2:4],rows[1:,:2])
        for invalid in (end[::-1],lane[-2:],end[-2:]):
            with self.assertRaises(ValueError):
                splice(lane,invalid)

    def test_shared_solid_and_broken_tips_follow_an_inboard_weld(self):
        j = Crossing()
        j.open['R'] = [(0,1)]
        x = np.arange(20.)
        j.white = [np.column_stack((x,x*0))]
        dash = np.array([[0.,0.],[9.,2.],[16.,1.],[19.,0.]])
        j.dashes = [(dash,1.,1.)]
        stations = {'R':np.array([[1.,.18],[19.,-.09]])}
        white,broken = connected(j,stations)
        np.testing.assert_allclose(white[0][[1,-1]],stations['R'])
        np.testing.assert_allclose(white[0][[0,-1]],broken[0][[0,-1]])
        np.testing.assert_allclose(dash[[0,-1],1],0)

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
