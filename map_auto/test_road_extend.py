"""2.2.1: a road run that stops in open ground carries on in its own overall heading for at
most half its own length L, and joins the first road it meets there. Terrain decides 8/82/81;
a bridge is only built when the far bank road is reached inside L/2."""
import math
import unittest
from types import SimpleNamespace
import numpy as np
from edit_engine import Editor, roads, four_connect
from connectivity import components

def editor(grid,terrain=None):
    frame=SimpleNamespace(road_connect_corridor=np.zeros_like(grid,bool),
                          road_connect_crossings=np.zeros_like(grid,bool))
    return Editor(grid,np.zeros_like(grid) if terrain is None else terrain,frame,[])

def run_east(y,x0,x1):
    g=np.zeros((80,160),np.uint8); g[y,x0:x1]=8; return g

def target_cell(grid,cell,code=8):
    grid[cell[0],cell[1]]=code; return grid

class FourConnect(unittest.TestCase):
    def test_diagonal_ray_becomes_walkable(self):
        path=four_connect([(40,10),(39,11),(38,12)])
        self.assertEqual(path[0],(40,10))
        for a,b in zip(path,path[1:]):
            self.assertEqual(abs(a[0]-b[0])+abs(a[1]-b[1]),1)

class HalfLengthExtension(unittest.TestCase):
    def test_end_meets_road_inside_half_length(self):
        g=run_east(30,10,30)                      # run of L=20 ending at (30,29)
        target_cell(g,(30,39))                    # 10 cells ahead = floor(L/2)
        e=editor(g)
        self.assertIn((30,29),e.open_ends())
        done=e.extend_ends()
        self.assertEqual(len(done),1)
        self.assertTrue((e.grid[30,30:39]==8).all())
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertNotIn((30,29),e.open_ends())
        self.assertEqual(done[0]['tiles'],9)
        self.assertEqual(done[0]['limit'],10)

    def test_road_beyond_half_length_is_not_reached(self):
        g=run_east(30,10,30)
        target_cell(g,(30,41))                    # 12 cells ahead > floor(L/2)=10
        e=editor(g); before=e.grid.copy()
        self.assertEqual(e.extend_ends(),[])
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertIn((30,29),e.open_ends())

    def test_short_run_is_left_alone(self):
        g=run_east(30,10,14)                      # L=4 ending at (30,13) -> at most 2 cells
        target_cell(g,(30,15))                    # 2 cells ahead: inside the limit
        e=editor(g)
        self.assertEqual(len(e.extend_ends()),1)
        self.assertEqual(e.grid[30,14],8)
        # The same run is skipped when the minimum run length is raised.
        e2=editor(g.copy()); self.assertEqual(e2.extend_ends(min_length=6),[])
        self.assertEqual(e2.grid[30,14],0)

    def test_stops_at_the_first_road_it_meets(self):
        g=run_east(30,10,30)
        target_cell(g,(30,34))                    # near road
        target_cell(g,(30,38))                    # farther road behind it
        e=editor(g); e.extend_ends()
        self.assertTrue((e.grid[30,30:34]==8).all())
        self.assertEqual(e.grid[30,35],0)         # nothing drawn past the first meeting
        self.assertEqual(e.grid[30,36],0)
        self.assertEqual(e.grid[30,37],0)

    def test_no_road_ahead_changes_nothing(self):
        g=run_east(30,10,30)
        e=editor(g); before=e.grid.copy()
        self.assertEqual(e.extend_ends(),[])
        self.assertTrue(np.array_equal(before,e.grid))

    def test_border_exit_is_not_extended(self):
        g=np.zeros((80,160),np.uint8); g[30,120:160]=8
        target_cell(g,(30,159),8)
        e=editor(g)
        self.assertNotIn((30,159),e.open_ends())  # frame exit is not an open end
        before=e.grid.copy(); e.extend_ends()
        self.assertTrue(np.array_equal(before,e.grid))

    def test_zero_budget_paints_nothing(self):
        g=run_east(30,10,30); target_cell(g,(30,34))
        e=editor(g); before=e.grid.copy()
        self.assertEqual(e.extend_ends(budget=0),[])
        self.assertTrue(np.array_equal(before,e.grid))

class Direction(unittest.TestCase):
    def test_overall_heading_not_the_last_cells(self):
        """The run goes east then turns hard north for six cells. The end's own last cells point
        north, but the run as a whole still heads north-east, so the extension does too."""
        g=np.zeros((80,160),np.uint8)
        g[30,10:21]=8                 # east 10 cells to (30,20)
        g[24:30,20]=8                 # north 6 cells, end at (24,20)
        target_cell(g,(20,27))        # reachable along the run's overall heading
        e=editor(g)
        self.assertIn((24,20),e.open_ends())
        done=e.extend_ends()
        self.assertEqual(len(done),1)
        self.assertGreater(int(roads(e.grid).sum()),int(roads(g).sum()))
        # The extension left the end towards the north-east, not straight north.
        self.assertEqual(e.grid[20,27],8)
        self.assertFalse(e.grid[16,20]==8 and e.grid[17,20]==8)

    def test_hairpin_onto_its_own_run_is_skipped(self):
        """A run that curls back on itself must not close a tiny loop onto its own cells."""
        g=np.zeros((80,160),np.uint8)
        g[30,10:40]=8; g[30,40]=8; g[29,40]=8; g[28,40]=8; g[28,39]=8
        e=editor(g)
        end=[c for c in e.open_ends() if c==(28,39)]
        self.assertTrue(end)
        done=e.extend_ends()
        self.assertTrue(all(not (20<=l['to'][1]<=42 and 26<=l['to'][0]<=32) for l in done))

class JunctionLimit(unittest.TestCase):
    def test_length_stops_at_the_nearest_junction(self):
        g=np.zeros((80,160),np.uint8)
        g[30,10:61]=8                 # long trunk
        g[24:30,30]=8                 # branch north, ends at (24,30)
        target_cell(g,(20,30))        # 4 cells above the branch end
        e=editor(g)
        self.assertIn((24,30),e.open_ends())
        self.assertEqual(len(e.road_run(24,30)[0]),7)     # end .. junction cell
        self.assertEqual(e.extend_ends(),[])             # floor(7/2)=3 < 4, so no meeting
        self.assertEqual(e.grid[22,30],0)
        # Measured from the whole trunk (L=51) the rule would have reached it.
        target_cell(g,(22,30))
        e2=editor(g); e2.extend_ends()
        self.assertEqual(e2.grid[23,30],8)

class Terrain(unittest.TestCase):
    def test_river_gets_a_bridge_that_reaches_the_far_bank(self):
        g=run_east(30,10,30)                      # L=20, 10 cells of reach
        g[30,31:37]=2                             # 6-cell wide river
        terrain=np.zeros_like(g); terrain[30,31:37]=2
        target_cell(g,(30,38))                    # far bank road, 9 cells ahead
        e=editor(g,terrain)
        done=e.extend_ends()
        self.assertEqual(len(done),1)
        self.assertTrue((e.grid[30,31:37]==81).all())
        self.assertEqual(done[0]['bridge_tiles'],6)
        self.assertTrue(e.cross[30,31:37].all())
        audit=e.bridge_audit()
        self.assertTrue(audit and all(a['two_bank'] for a in audit))
        self.assertEqual(components(roads(e.grid))[1],1)

    def test_river_wider_than_reach_gets_no_bridge(self):
        g=run_east(30,10,30)
        g[30,31:43]=2                             # 12-cell wide river
        terrain=np.zeros_like(g); terrain[30,31:43]=2
        target_cell(g,(30,44))                    # 15 cells ahead > 10
        e=editor(g,terrain); before=e.grid.copy()
        self.assertEqual(e.extend_ends(),[])
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertFalse((e.grid==81).any())

    def test_mountain_becomes_a_tunnel(self):
        g=run_east(30,10,30)
        terrain=np.zeros_like(g); terrain[30,32:35]=3
        g[30,32:35]=3                             # bare mountain between the runs
        target_cell(g,(30,36))
        e=editor(g,terrain)
        done=e.extend_ends()
        self.assertEqual(len(done),1)
        self.assertTrue((e.grid[30,32:35]==82).all())
        self.assertEqual(done[0]['tunnel_tiles'],3)
        self.assertFalse(((e.grid==82)&(terrain!=3)).any())

    def test_sea_stops_the_extension(self):
        g=run_east(30,10,30)
        terrain=np.zeros_like(g); terrain[30,33:36]=1
        target_cell(g,(30,37))
        e=editor(g,terrain); before=e.grid.copy()
        self.assertEqual(e.extend_ends(),[])
        self.assertTrue(np.array_equal(before,e.grid))

    def test_facility_in_the_way_stops_it(self):
        g=run_east(30,10,30); g[30,34]=6          # airport tile in the ray
        target_cell(g,(30,37))
        e=editor(g); before=e.grid.copy()
        self.assertEqual(e.extend_ends(),[])
        self.assertTrue(np.array_equal(before,e.grid))

    def test_end_touching_a_facility_is_skipped(self):
        g=run_east(30,10,30); g[30,30]=5          # port right in front of the end
        e=editor(g)
        self.assertEqual(e.extend_ends(),[])

class BridgeGuard(unittest.TestCase):
    def test_bridge_that_would_not_reach_both_banks_is_undone(self):
        """If the finished deck would touch only one bank (for example because it merges into an
        existing bridge), the whole extension is taken back and the end stays open."""
        from unittest import mock
        g=run_east(30,10,30); g[30,31:37]=2
        terrain=np.zeros_like(g); terrain[30,31:37]=2
        target_cell(g,(30,38))
        e=editor(g,terrain); before=e.grid.copy()
        real=Editor.bridge_audit; calls={'n':0}
        def fake(self):
            calls['n']+=1
            return real(self) if calls['n']==1 else [{'two_bank':False}]
        with mock.patch.object(Editor,'bridge_audit',fake):
            self.assertEqual(e.extend_ends(),[])
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertEqual(e.log[-1]['rejected'][0]['reason'],'bridge would not reach both banks')

class DensityRoom(unittest.TestCase):
    def test_extension_never_leaves_the_density_band(self):
        import road_policy as rp
        g=run_east(30,10,30); target_cell(g,(30,39))
        e=editor(g)
        e.extend_ends()
        hi=rp.density_band()[1]
        self.assertLessEqual(float(roads(e.grid).mean()),hi)

    def test_metrics_report_the_rule(self):
        g=run_east(30,10,30); target_cell(g,(30,39))
        e=editor(g); e.extend_ends()
        m=e.metrics()
        self.assertEqual(m['extend_ends']['links'],1)
        self.assertEqual(m['extend_ends']['longest_run'],20)
        self.assertEqual(m['errors'].count('양안 미연결 교량'),0)

if __name__=='__main__': unittest.main()
