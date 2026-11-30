"""2.1.1: a road that stops short of the road it heads into is closed along mapped road
evidence, while frame exits, unmapped gaps and detours stay open."""
import unittest
from types import SimpleNamespace
import numpy as np
from edit_engine import Editor, roads
from connectivity import components

def editor(grid,corridor=None,terrain=None):
    frame=SimpleNamespace(road_connect_corridor=np.zeros_like(grid,bool) if corridor is None else corridor,
                          road_connect_crossings=np.zeros_like(grid,bool))
    return Editor(grid,np.zeros_like(grid) if terrain is None else terrain,frame,[])

def looped_grid(gap=6):
    """One connected network whose two principal roads still stop `gap` cells apart."""
    g=np.zeros((60,120),np.uint8)
    g[20,5:40]=8; g[20,40+gap:90]=8
    g[20:56,5]=8; g[55,5:91]=8; g[20:56,90]=8
    return g

class OpenRoadEnds(unittest.TestCase):
    def test_open_end_joins_road_ahead_along_mapped_evidence(self):
        g=looped_grid(6); corr=np.zeros_like(g,bool); corr[20,40:46]=True
        e=editor(g,corr)
        self.assertEqual(components(roads(g))[1],1)
        self.assertIn((20,39),e.open_ends())
        e.close_open_ends()
        self.assertTrue((e.grid[20,40:46]==8).all())
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertNotIn((20,39),e.open_ends())

    def test_no_mapped_evidence_leaves_the_gap_open(self):
        g=looped_grid(6)
        e=editor(g)
        before=e.grid.copy()
        e.close_open_ends()
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertIn((20,39),e.open_ends())

    def test_auto_repair_closes_the_end(self):
        g=looped_grid(4); corr=np.zeros_like(g,bool); corr[20,40:44]=True
        e=editor(g,corr); e.auto()
        self.assertTrue((e.grid[20,40:44]==8).all())
        self.assertEqual(components(roads(e.grid))[1],1)

    def test_frame_exit_is_not_extended(self):
        g=np.zeros((60,80),np.uint8); g[20,0:30]=8; g[20,40:70]=8
        corr=np.zeros_like(g,bool); corr[20,30:40]=True; corr[:10,0]=True
        e=editor(g,corr)
        self.assertNotIn((20,0),e.open_ends())
        e.close_open_ends()
        self.assertTrue((e.grid[20,30:40]==8).all())   # the interior end is closed
        self.assertEqual(e.grid[0,0],0)                # the border itself is untouched

    def test_detour_is_not_joined(self):
        """A long connector that turns away from the stopped road is not that road's continuation."""
        g=np.zeros((60,80),np.uint8); g[20,10:40]=8; g[12,10:60]=8
        corr=np.zeros_like(g,bool); corr[12:21,40]=True
        e=editor(g,corr); before=e.grid.copy()
        e.close_open_ends()
        self.assertTrue(np.array_equal(before,e.grid))
        # The same connector is accepted when the straightness rule is off, so the search
        # itself did reach the road and only the direction test rejected it.
        e2=editor(g,corr); e2.close_open_ends(straight_after=99)
        self.assertFalse(np.array_equal(before,e2.grid))

    def test_corner_touch_on_land_becomes_walkable(self):
        g=np.zeros((40,40),np.uint8); g[10,10]=8; g[11,11]=8
        e=editor(g)
        self.assertEqual(components(roads(g))[1],2)
        e.link_diagonal_touches()
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertEqual(int(roads(e.grid).sum()),3)

    def test_corner_touch_over_river_is_not_bridged(self):
        g=np.zeros((40,40),np.uint8); g[10,10]=81; g[11,11]=81
        terrain=np.zeros_like(g); terrain[10,11]=2; terrain[11,10]=2
        e=editor(g,terrain=terrain); before=e.grid.copy()
        e.link_diagonal_touches()
        self.assertTrue(np.array_equal(before,e.grid))

    def test_corner_touch_keeps_mountain_class(self):
        g=np.zeros((40,40),np.uint8); g[10,10]=82; g[11,11]=8
        terrain=np.zeros_like(g); terrain[10:12,10:12]=3
        e=editor(g,terrain=terrain)
        e.link_diagonal_touches()
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertFalse(((e.grid==82)&(terrain!=3)).any())
        self.assertEqual(int((e.grid==82).sum()),2)

    def test_close_ends_command_rejects_noop(self):
        g=looped_grid(6)
        e=editor(g)
        with self.assertRaises(ValueError): e.local({'op':'close_ends'})

if __name__=='__main__': unittest.main()
