"""2.1.0: real-road connectivity, crossing evidence and no-op protection."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from shapely.geometry import LineString
import build as b
from edit_engine import Editor, roads
from connectivity import components

def way(i,pts,kind='primary',name=None):
    t={'highway':kind}
    if name: t['name']=name
    if name: t['name:ko']=name
    return {'type':'way','id':i,'tags':t,'g':LineString(pts)}

def editor(grid,terrain=None,**kwargs):
    frame=SimpleNamespace(**kwargs)
    return Editor(grid,np.zeros_like(grid) if terrain is None else terrain,frame,[])

class RealRoadLink(unittest.TestCase):
    def test_long_real_road_chain_links_components(self):
        """A 2.5 km gap must be closed along mapped roads, not by a straight invention."""
        f=b.Frame(37.56,126.98,25); f.ai_airports=[]
        a=way(1,[(20,40),(60,40)],'trunk','A')
        c=way(2,[(160,40),(200,40)],'trunk','B')
        # Unnamed residential streets forming a staircase between both ends.
        chain=[]
        for k in range(0,100,2):
            chain.append(way(100+k,[(60+k,40+ (k%4) ),(62+k,40+((k+2)%4))],'residential',None))
        f.network_source_elements=[a,c]+chain
        with patch.object(b,'geom',side_effect=lambda e,frame:e['g']):
            grid,_,_,_,errors,terrain=b.build(f,[a,c],np.zeros((500,500)))
        self.assertTrue(f.road_connect_corridor.any())
        e=Editor(grid,terrain,f,[]); e.auto()
        self.assertEqual(components(roads(e.grid))[1],1)
        # Since 2.2.2 a mapped end that stops in open ground is cut back to its junction, so
        # the total may be lower than the source; the 2.5 km gap must still be walked along
        # the mapped residential chain rather than filled in with one straight line.
        self.assertGreater(int((roads(e.grid)&f.road_connect_corridor).sum()),20)

    def test_diagonal_real_corridor_is_repaired(self):
        g=np.zeros((60,200),np.uint8); g[20,10:40]=8; g[20,140:170]=8
        corr=np.zeros_like(g,bool)
        for k in range(100):
            corr[20+(k%2),40+k]=True
        e=editor(g,None,road_connect_corridor=corr,road_connect_crossings=np.zeros_like(corr))
        e.auto()
        self.assertEqual(components(roads(e.grid))[1],1)

    def test_no_invention_across_water(self):
        g=np.zeros((60,200),np.uint8); t=np.zeros_like(g); t[:,80:96]=2; g[:]=t
        g[20,10:40]=8; g[20,96:170]=8
        e=editor(g,t)
        e.network_fix()
        self.assertEqual(components(roads(e.grid))[1],2)
        self.assertFalse((e.grid==81).any())

    def test_crossing_cells_reject_bank_parallel(self):
        river=np.zeros((40,60),bool); river[10:14,:]=True
        land_road=np.zeros_like(river)
        cross=np.zeros_like(river); cross[10:14,20:22]=True       # straight across
        land_road[9,20:22]=True; land_road[14,20:22]=True           # road continues on both banks
        along=np.zeros_like(river); along[10,25:45]=True          # runs along the bank
        land_road[11,25:45]=True                                   # land on one side only
        wet=(cross|along)&river
        got=b.crossing_cells(wet,land_road)
        self.assertTrue(got[12,21]); self.assertFalse(got[10,30])

    def test_raster_artifact_on_river_is_not_a_road_island(self):
        f=b.Frame(37.56,126.98,25); f.ai_airports=[]
        river={'type':'way','id':1,'tags':{'waterway':'river','name':'Main','_ai_width':6},'g':LineString([(0,250),(499,250)])}
        road={'type':'way','id':2,'tags':{'highway':'primary','name':'R','_ai_width':1},'g':LineString([(100,240),(100,260)])}
        with patch.object(b,'geom',side_effect=lambda e,frame:e['g']):
            grid,_,_,_,_,_=b.build(f,[river,road],np.zeros((500,500)))
        isolated=np.isin(grid,[b.ROAD,b.ROAD_TUNNEL])&(grid!=b.ROAD_RIVER)
        self.assertFalse((isolated&(np.roll(grid,1,0)==b.RIVER)&(np.roll(grid,-1,0)==b.RIVER)).any())

    def test_river_bank_polygon_updates_corridor(self):
        from shapely.geometry import Polygon
        f=b.Frame(37.56,126.98,25); f.ai_airports=[]
        bank={'type':'way','id':9,'tags':{'waterway':'riverbank','name':'Main'},'g':Polygon([(100,200),(140,200),(140,260),(100,260)])}
        with patch.object(b,'geom',side_effect=lambda e,frame:e['g']):
            grid,_,_,_,_,_=b.build(f,[bank,np.zeros((0,))][:1],np.zeros((500,500)))
        self.assertTrue((grid==b.RIVER).any())

    def test_noop_command_is_rejected(self):
        g=np.zeros((40,40),np.uint8); g[10,5:35]=8
        e=editor(g,None,road_connect_corridor=np.zeros_like(g,bool),road_connect_crossings=np.zeros_like(g,bool))
        with self.assertRaises(ValueError): e.local({'op':'connect_roads','max_gap':8})

    def test_connect_component_targets_one_part(self):
        g=np.zeros((80,80),np.uint8); g[20,10:40]=8; g[20,43:70]=8
        corr=np.zeros_like(g,bool); corr[20,40:43]=True
        e=editor(g,None,road_connect_corridor=corr,road_connect_crossings=np.zeros_like(corr))
        e.local({'op':'connect_component','bbox':[40,15,45,25],'max_gap':8})
        self.assertEqual(components(roads(e.grid))[1],1)

    def test_tiny_unlinkable_fragment_removed(self):
        g=np.zeros((80,80),np.uint8); g[20,10:60]=8; g[60,10]=8; g[30,0:4]=8
        e=editor(g,None,road_connect_corridor=np.zeros_like(g,bool),road_connect_crossings=np.zeros_like(g,bool))
        e.drop_unlinkable_fragments()
        self.assertEqual(e.grid[60,10],0); self.assertEqual(e.grid[30,0],0); self.assertEqual(components(roads(e.grid))[1],1)

if __name__=='__main__': unittest.main()
