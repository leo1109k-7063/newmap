"""2.2.0 road rules: fixed density, two-bank bridges, short gaps, one centre line,
simple junctions instead of ramp loops."""
import unittest
from types import SimpleNamespace
import numpy as np
import build as b
import road_policy as rp
import ai_agent as ai
from edit_engine import Editor, roads
from connectivity import components

def make(grid,terrain=None,corridor=True,**kwargs):
    # Terrain before roads, as build.py has it: 81 sits on river, 82 on mountain.
    t=np.zeros_like(grid) if terrain is None else terrain
    if terrain is None:
        t[grid==1]=1; t[grid==2]=2; t[grid==81]=2; t[grid==82]=3
    frame=SimpleNamespace(road_connect_corridor=(roads(grid) if corridor else np.zeros_like(grid,bool)),
                          road_connect_crossings=(grid==81),road_candidate_corridor=roads(grid),
                          road_source=roads(grid),hidden_rivers=np.zeros_like(grid,bool),
                          river_source=np.isin(grid,[2,81]),**kwargs)
    return Editor(grid,t,frame,[])

class Density(unittest.TestCase):
    def test_band_is_fixed_and_shared(self):
        lo,hi=rp.density_band(); self.assertEqual((lo,hi),(0.0375,0.0425))
        self.assertEqual(rp.density_target(),10000)
        self.assertTrue(rp.density_ok(0.040)); self.assertFalse(rp.density_ok(0.058))

class LockDensity(unittest.TestCase):
    """The model picks which roads; the band decides how many."""
    def catalog(self,n=10):
        rows=[]
        for i in range(1,n+1):
            rows.append(['D%d'%i,'road %d'%i,['primary' if i%2 else 'tertiary'],5.0,0,0,[0,0,10,10],1,0,0,0])
        return {'catalog':{'road':rows,'river':[]}}
    def test_lock_trims_to_band_and_is_deterministic(self):
        ctx=self.catalog()
        def measure(plan):
            frac=len(plan['roads'])*0.004     # one named road is 0.4% of the map
            ed=SimpleNamespace(details={}); return ed,{'road_fraction':frac}
        plan={'roads':[{'id':'D%d'%i,'width':1} for i in range(1,11)],'rivers':[],'airports':[]}
        ed,p1,m1,info=ai.lock_road_density(plan,ctx,measure)
        self.assertTrue(info['in_band'],info); self.assertEqual(len(p1['roads']),10)
        self.assertEqual(set(),{r['id'] for r in plan['roads']}-{r['id'] for r in p1['roads']})
        ed,p2,m2,info2=ai.lock_road_density(plan,ctx,measure)
        self.assertEqual([r['id'] for r in p1['roads']],[r['id'] for r in p2['roads']])
    def test_lock_adds_real_roads_when_sparse(self):
        ctx=self.catalog()
        def measure(plan):
            return SimpleNamespace(details={}),{'road_fraction':len(plan['roads'])*0.004}
        plan={'roads':[],'rivers':[],'airports':[]}
        ed,p,m,info=ai.lock_road_density(plan,ctx,measure)
        self.assertTrue(info['in_band'],info); self.assertTrue(p['roads'])
        # Only catalog IDs, never an invented one.
        self.assertTrue({r['id'] for r in p['roads']} <= {r[0] for r in ctx['catalog']['road']})

class Bridges(unittest.TestCase):
    def river_map(self,width=9):
        g=np.zeros((60,60),np.uint8); g[:,20:20+width]=2
        return g
    def test_bridge_stopping_short_reaches_far_bank(self):
        g=self.river_map(); g[30,5:20]=8; g[30,29:50]=8; g[30,20:27]=81
        e=make(g); e.required_road[:]=False
        self.assertEqual(len([a for a in e.bridge_audit() if not a['two_bank']]),1)
        self.assertTrue(any('양안 미연결 교량' in x for x in e.metrics()['errors']))
        e.fix_bridges()
        self.assertEqual([a for a in e.bridge_audit() if not a['two_bank']],[])
        self.assertEqual(int(g[30,28]),2); self.assertEqual(int(e.grid[30,28]),81)
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertFalse([x for x in e.metrics()['errors'] if '교량' in x])
    def test_pointless_bridge_over_water_is_removed(self):
        g=np.zeros((60,60),np.uint8); g[:,20:50]=2; g[30,2:20]=8; g[30,20:28]=81
        e=make(g); e.required_road[:]=False
        e.fix_bridges()
        self.assertFalse((e.grid==81).any())
        self.assertEqual(int(e.grid[30,24]),2)
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertFalse([x for x in e.metrics()['errors'] if '교량' in x])
    def test_true_crossing_is_kept(self):
        g=self.river_map(); g[30,5:20]=8; g[30,29:50]=8; g[30,20:29]=81
        e=make(g); before=e.grid.copy()
        e.fix_bridges()
        self.assertTrue(np.array_equal(before,e.grid))
        self.assertEqual(e.metrics()['bridges']['half_connected'],0)

class ShortGaps(unittest.TestCase):
    def test_four_cell_gap_on_dry_land_is_joined(self):
        g=np.zeros((60,80),np.uint8); g[30,5:40]=8; g[30,44:70]=8
        e=make(g); self.assertIn((30,39),e.open_ends())
        links=e.close_short_gaps(max_gap=6)
        self.assertTrue(links); self.assertTrue((e.grid[30,40:44]==8).all())
        self.assertEqual(components(roads(e.grid))[1],1)
    def test_gap_over_water_or_too_wide_stays_open(self):
        g=np.zeros((60,80),np.uint8); g[30,5:40]=8; g[30,44:70]=8; g[30,40:44]=2
        e=make(g); e.close_short_gaps(max_gap=6)
        self.assertFalse((e.grid[30,40:44]==8).any())
        g2=np.zeros((60,120),np.uint8); g2[30,5:40]=8; g2[30,50:100]=8
        e2=make(g2); e2.close_short_gaps(max_gap=6)
        self.assertFalse((e2.grid[30,40:50]==8).any())
    def test_auto_leaves_no_end_near_another_road(self):
        g=np.zeros((60,90),np.uint8); g[30,5:40]=8; g[30,45:80]=8
        e=make(g); e.auto()
        self.assertEqual(components(roads(e.grid))[1],1)
        ends=e.open_ends(); self.assertEqual([p for p in ends if p[1]<=45 and p[1]>=40],[])

class CentreLine(unittest.TestCase):
    def test_parallel_pair_becomes_one_line(self):
        g=np.zeros((60,60),np.uint8)
        g[10:41,10]=8; g[10:41,12]=8; g[9,10:13]=8; g[41,10:13]=8
        e=make(g); self.assertEqual(components(roads(e.grid))[1],1)
        e.thin_to_centerline(); e.merge_loop_ladders(); e.trim_short_stubs(3,respect_source=False)
        band=np.zeros_like(g,bool); band[12:40,9:14]=True
        cols=sorted({int(x) for y,x in zip(*np.where(roads(e.grid)&band))})
        self.assertLessEqual(len(cols),2,cols)
        self.assertEqual(len(rp.parallel_runs(roads(e.grid),8,(2,3))),0)
        self.assertEqual(components(roads(e.grid))[1],1)
    def test_bridge_and_tunnel_cells_keep_their_code(self):
        g=np.zeros((40,40),np.uint8); t=np.zeros_like(g)
        t[:,18:22]=2; g[:,18:22]=81; t[10:20,25:30]=3; g[10:20,25:30]=82; g[15,2:38]=8
        e=make(g,t); e.thin_to_centerline()
        self.assertFalse(((e.grid==81)&(t!=2)).any())
        self.assertFalse(((e.grid==82)&(t!=3)).any())
        self.assertGreater(int((e.grid==81).sum()),0)

class Loops(unittest.TestCase):
    def test_ramp_ring_becomes_one_junction(self):
        g=np.zeros((50,50),np.uint8)
        g[20:27,20:27]=0
        g[20:27,20]=8; g[20:27,26]=8; g[20,20:27]=8; g[26,20:27]=8   # 5x5 ring
        g[23,2:20]=8; g[23,26:48]=8                                    # through road
        e=make(g); self.assertEqual(len(rp.enclosed_loops(roads(g),40)),1)
        e.simplify_loops(); e.merge_loop_ladders(); e.trim_short_stubs(2)
        self.assertEqual(len(rp.enclosed_loops(roads(e.grid),40)),0)
        self.assertEqual(components(roads(e.grid))[1],1)
        self.assertEqual(e.metrics()['small_loops'],0)

class FullPass(unittest.TestCase):
    def test_auto_on_a_cluttered_map(self):
        g=np.zeros((500,500),np.uint8); t=np.zeros_like(g)
        t[:,250:262]=2; g[:,250:262]=2                            # river crosses the map
        g[210,20:250]=8; g[210,262:400]=8; g[210,250:258]=81      # bridge two cells short
        g[210,258:262]=2
        g[100:300,80]=8; g[100:300,82]=8; g[99,80:83]=8; g[300,80:83]=8   # adjacent pair
        e=make(g,t); e.required_road[:]=False
        e.auto(); m=e.metrics()
        self.assertEqual(m['bridges']['half_connected'],0)
        self.assertEqual(m['road_components'],1)
        self.assertFalse(m['parallel']['duplicate_cells'])
        self.assertFalse(m['errors'],m['errors'])

if __name__=='__main__': unittest.main()

class ThinningAndBridges(unittest.TestCase):
    def test_thin_keeps_the_bank_road_next_to_a_bridge(self):
        g=np.zeros((500,500),np.uint8); t=np.zeros_like(g)
        t[:,200:211]=2; g[:,200:211]=2
        g[250,180:200]=8; g[250,211:240]=8; g[250,200:211]=81
        g[251,180:200]=8; g[251,211:240]=8          # two-cell thick bank roads
        e=make(g,t); e.required_road[:]=False
        e.auto(); m=e.metrics()
        self.assertEqual(m['bridges']['half_connected'],0,m['bridges'])
        self.assertEqual(m['road_components'],1)
        self.assertFalse([x for x in m['errors'] if '교량' in x])

class ShortBridges(unittest.TestCase):
    def test_single_cell_bridge_reaches_a_diagonal_far_road(self):
        g=np.zeros((500,500),np.uint8); t=np.zeros_like(g)
        t[:,100:104]=2; g[:,100:104]=2
        g[200,60:100]=8; g[200,104:150]=8              # both banks
        g[200,100:103]=81                               # bridge one cell short of the far bank
        e=make(g,t); e.required_road[:]=False
        before=e.metrics()['bridges']['half_connected']
        e.fix_bridges()
        self.assertLessEqual(before,1)
        self.assertEqual(e.metrics()['bridges']['half_connected'],0)
        self.assertEqual(components(roads(e.grid))[1],1)
