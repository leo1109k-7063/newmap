"""2.2.2: every road ends at a junction, the map border, or an airport, port or pier
boundary, and a road is never taken through such a facility (it goes around its outer ring).
No Seoul-specific constant: the same rules apply to every city.
"""
import unittest
from types import SimpleNamespace
import numpy as np
import road_policy as rp
from edit_engine import Editor, roads
from connectivity import components

N=500

def editor(grid,terrain=None,airports=None,frame=None):
    frame=SimpleNamespace(road_connect_corridor=np.zeros_like(grid,bool),
                          road_connect_crossings=np.zeros_like(grid,bool)) if frame is None else frame
    return Editor(grid,np.zeros_like(grid) if terrain is None else terrain,frame,airports or [])

def hard_errors(e):
    """Errors about the rules under test, without the 500x500 size check or synthetic rivers."""
    return [x for x in e.metrics()['errors'] if x not in ('크기 또는 타일 코드 오류','동일 수계 단절: 1','동일 수계 단절: 2')]

def tee():
    """A trunk from border to border with one branch that stops in open ground."""
    g=np.zeros((N,N),np.uint8)
    g[250,0:N]=8                 # trunk, both ends are frame exits
    g[200:250,300]=8             # branch north, ends at (200,300)
    return g

def airport_with_cut_road():
    """A 40x16 airport with one road running into it from each side, and both roads
    reaching the map border."""
    g=np.zeros((N,N),np.uint8)
    g[240:256,220:260]=6         # airport 40x16
    g[247,0:220]=8               # road from the west, stops at the boundary
    g[247,260:N]=8               # road from the east, starts at the boundary
    return g

class DeadEndRule(unittest.TestCase):
    def test_branch_in_open_ground_is_cut_back_to_its_junction(self):
        g=tee(); e=editor(g)
        self.assertIn((200,300),e.open_ends())
        e.prune_dead_ends()
        self.assertEqual(e.open_ends(),[])
        self.assertEqual(e.metrics()['open_road_ends'],0)
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertTrue((e.grid[250,0:N]==8).all())        # the trunk is untouched
        self.assertFalse((e.grid[200:250,300]==8).any())   # the branch is gone
        # The end it stopped at is recorded with the junction it was cut back to.
        self.assertEqual(e.log[-1]['branches'][0]['from'],[300,200])
        self.assertEqual(e.log[-1]['branches'][0]['junction'],[300,250])

    def test_map_border_end_is_allowed(self):
        g=np.zeros((N,N),np.uint8); g[250,0:N]=8
        e=editor(g)
        self.assertEqual(e.open_ends(),[])                 # a frame exit is not an open end
        self.assertEqual(e.metrics()['open_road_ends'],0)

    def test_facility_access_end_is_kept(self):
        g=tee(); g[195:200,295:305]=6                        # airport right in front of the end
        e=editor(g,airports=[[295,195,10,5]])
        before=e.grid.copy()
        e.prune_dead_ends()
        self.assertTrue(np.array_equal(before,e.grid))       # access road is not cut
        self.assertEqual(e.metrics()['open_road_ends'],0)
        self.assertGreaterEqual(e.metrics()['open_ends_at_facility'],1)

    def test_whole_line_without_a_junction_is_not_deleted(self):
        g=np.zeros((N,N),np.uint8); g[250,100:400]=8
        e=editor(g); before=e.grid.copy()
        e.prune_dead_ends()
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertEqual(e.metrics()['open_ends_no_junction'],2)
        self.assertEqual(e.metrics()['open_road_ends'],0)

    def test_bridge_branch_is_removed_whole(self):
        g=tee(); t=np.zeros_like(g)
        g[230:235,300]=81; t[230:235,300]=2                  # small river under the branch
        e=editor(g,t)
        e.prune_dead_ends()
        self.assertFalse((e.grid==81).any())                 # no half deck left over water
        self.assertEqual(e.metrics()['bridges']['half_connected'],0)
        self.assertEqual(e.open_ends(),[])

    def test_branch_cut_that_would_leave_a_half_bridge_is_rolled_back(self):
        """If cutting the branch leaves a bridge deck reaching only one bank, the cut is
        taken back and the branch stays; the report records why."""
        from unittest import mock
        g=tee(); t=np.zeros_like(g)
        g[225:230,300]=81; t[225:230,300]=2
        g[224,0:N]=8                                           # far-bank road on the deck
        e=editor(g,t); before=e.grid.copy()
        real=Editor.bridge_audit; calls={'n':0}
        def audit(self):
            calls['n']+=1
            if calls['n']==1: return real(self)
            return [{'two_bank':False,'cells':1,'contacts':1,'id':1,'bbox':[0,0,0,0]}]
        with mock.patch.object(Editor,'bridge_audit',audit):
            e.prune_dead_ends()
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertEqual(e.log[-1]['not_pruned'][0]['reason'],'would split the network or a bridge')

    def test_density_floor_stops_the_cut(self):
        g=tee(); e=editor(g); before=e.grid.copy()
        self.assertEqual(e.prune_dead_ends(max_tiles=0),[])
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertIn((200,300),e.open_ends())

    def test_metrics_blocks_approval_while_an_end_remains(self):
        g=tee(); e=editor(g)
        self.assertIn('허용되지 않은 막다른 도로 끝: 1',e.metrics()['errors'])
        self.assertEqual(e.metrics()['open_road_ends'],1)

    def test_auto_leaves_no_open_road_end(self):
        g=tee(); e=editor(g); e.auto()
        self.assertEqual(e.metrics()['open_road_ends'],0)
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertFalse((e.grid[200:250,300]==8).any())

    def test_smallest_branch_is_a_junction_and_a_cell(self):
        g=np.zeros((N,N),np.uint8); g[250,0:N]=8; g[249,300]=8
        e=editor(g)
        self.assertEqual(e.open_ends(),[(249,300)])
        e.prune_dead_ends()
        self.assertEqual(e.open_ends(),[])
        self.assertEqual(int(roads(e.grid).sum()),N)

class FacilityRule(unittest.TestCase):
    def test_road_cut_by_an_airport_is_taken_around_the_ring(self):
        g=airport_with_cut_road(); e=editor(g,airports=[[220,240,40,16]])
        self.assertEqual(len(e.facility_road_crossings()),1)
        done=e.connect_around_facilities()
        self.assertEqual(len(done),1)
        self.assertTrue((e.grid[240:256,220:260]==6).all())  # 100% of the rectangle kept
        self.assertEqual(int((e.grid==6).sum()),640)
        self.assertFalse(roads(e.grid)[240:256,220:260].any())  # no road tile inside
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertEqual(e.facility_road_crossings(),[])
        self.assertEqual(hard_errors(e),[])

    def test_parallel_roads_beside_the_facility_are_not_a_crossing(self):
        g=np.zeros((N,N),np.uint8)
        g[240:256,220:260]=6
        g[100:400,218]=8; g[100:400,261]=8                   # roads along both sides
        g[100,218:262]=8                                     # and joined at the top
        e=editor(g,airports=[[220,240,40,16]])
        self.assertEqual(e.facility_road_crossings(),[])
        before=e.grid.copy(); e.connect_around_facilities()
        self.assertTrue(np.array_equal(before,e.grid))

    def test_ring_blocked_by_sea_is_reported_not_painted(self):
        g=airport_with_cut_road(); t=np.zeros_like(g)
        for y in (239,256):
            t[y,220:260]=1; g[y,220:260]=1                   # sea along both long sides
        e=editor(g,t,airports=[[220,240,40,16]])
        self.assertEqual(len(e.facility_road_crossings()),1)
        self.assertEqual(e.connect_around_facilities(),[])
        self.assertIn('공항·항구 관통 도로: 1',e.metrics()['errors'])

    def test_road_tile_on_a_facility_is_restored(self):
        g=airport_with_cut_road(); e=editor(g,airports=[[220,240,40,16]])
        e.grid[247,240]=8                                     # a road painted over the airport
        self.assertEqual(int(roads(e.grid)[240:256,220:260].sum()),1)
        self.assertEqual(e.protect_facilities(),1)
        self.assertEqual(e.grid[247,240],6)
        self.assertTrue((e.grid[240:256,220:260]==6).all())

    def test_detour_keeps_the_port_and_pier_footprint(self):
        g=np.zeros((N,N),np.uint8)
        g[230:240,250:264]=5                                 # port block
        g[210:230,256]=51                                    # pier into the sea
        g[235,150:250]=8; g[235,264:360]=8                   # road cut by the port on both sides
        e=editor(g)
        self.assertTrue(e.facility_road_crossings())
        e.connect_around_facilities()
        self.assertEqual(int((e.grid==5).sum()),140)
        self.assertTrue((g[230:240,250:264]==5).all())
        self.assertEqual(int((e.grid==51).sum()),int((g==51).sum()))

    def test_detour_respects_the_density_ceiling(self):
        g=airport_with_cut_road(); e=editor(g,airports=[[220,240,40,16]])
        self.assertEqual(e.connect_around_facilities(max_tiles=0),[])
        self.assertTrue(e.facility_road_crossings())

    def test_auto_applies_both_rules(self):
        g=airport_with_cut_road(); g[248:290,100]=8          # plus a dangling branch off the west road
        e=editor(g,airports=[[220,240,40,16]]); e.auto(); m=e.metrics()
        self.assertEqual(m['open_road_ends'],0)
        self.assertEqual(m['facility_detour']['unresolved'],0)
        self.assertNotIn('공항·항구 관통 도로: 1',m['errors'])
        self.assertTrue((e.grid[240:256,220:260]==6).all())
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertEqual(m['road_components'],1)

class Density(unittest.TestCase):
    def test_pruning_never_leaves_the_band_from_below(self):
        g=np.zeros((N,N),np.uint8)
        for y in range(20,480,4): g[y,20:480]=8              # a dense comb of branches
        g[20:480,240]=8                                      # one spine
        e=editor(g); e.prune_dead_ends()
        self.assertGreaterEqual(float(roads(e.grid).mean()),rp.density_band()[0])

if __name__=='__main__':
    unittest.main()
