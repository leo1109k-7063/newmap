import io,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from shapely.geometry import Point, LineString
import build as b
import run_v2 as v
import publish_site as pub
from edit_engine import Editor, roads, water

def make(grid,terrain=None,**kwargs):
    return Editor(grid,np.zeros_like(grid) if terrain is None else terrain,SimpleNamespace(**kwargs),[])
def base(): return np.zeros((500,500),np.uint8)

class EditTests(unittest.TestCase):
    def test_gap_and_copy(self):
        g=base(); g[100,10:50]=8;g[100,53:100]=8
        e=make(g); c=e.clone();c.network_fix();self.assertEqual(c.metrics()['road_components'],1);self.assertEqual(e.metrics()['road_components'],2); self.assertTrue((c.grid[100,50:53]==8).all())
    def test_no_fake_cross(self):
        g=base();t=base();t[:,50:56]=2;g[:]=t;g[100,10:50]=8;g[100,56:100]=8
        e=make(g,t);e.network_fix();self.assertEqual(e.metrics()['road_components'],2); self.assertFalse((e.grid==81).any())
    def test_real_cross(self):
        g=base();t=base();t[:,50:54]=2;g[:]=t;g[100,10:50]=8;g[100,54:100]=8;cross=np.zeros_like(g,bool);cross[100,50:54]=True
        e=make(g,t,road_allowed_crossings=cross);e.network_fix();self.assertEqual(e.metrics()['road_components'],1);self.assertTrue((e.grid[100,50:54]==81).all());self.assertEqual(e.metrics()['river_components'],1)
    def test_mountain_only_tunnel(self):
        g=base();t=base();t[:,50:54]=3;g[:]=t;g[100,10:50]=8;g[100,54:100]=8;tun=np.zeros_like(g,bool);tun[100,50:54]=True
        e=make(g,t,road_allowed_mountains=tun);e.network_fix();self.assertTrue((e.grid[100,50:54]==82).all());self.assertFalse(((e.grid==82)&(t!=3)).any())
    def test_independent_rivers(self):
        g=base();g[10:50,10]=2;g[150:200,100]=2;e=make(g,g.copy());e.river_fix();m=e.metrics();self.assertEqual(m['river_components'],2);self.assertFalse(m['river_gaps']);self.assertFalse(m['errors'])
    def test_mapped_river_gap(self):
        g=base();g[10:50,10]=2;g[53:80,10]=2;s=g==2;s[50:53,10]=True;e=make(g,g.copy(),river_source=s);e.river_fix();self.assertEqual(e.metrics()['river_components'],1)
    def test_facility_access(self):
        g=base();g[100:116,100:140]=6;g[105,143:200]=8;e=make(g);e.airports=[[100,100,40,16]];e.facility_fix();self.assertFalse(e.metrics()['facility_access_missing']);self.assertEqual(e.grid[105,140],8);self.assertTrue((e.grid[100:116,100:140]==6).all())
    def test_direct_and_invalid(self):
        g=base();g[100,10:50]=8;g[100,53:100]=8;e=make(g);e.local({'op':'draw_road','points':[[49,100],[53,100]]});self.assertEqual(e.metrics()['road_components'],1)
        with self.assertRaises(ValueError):e.local({'op':'draw_road','points':[[49,100],[300,100]]})
    def test_airport_margin(self):
        g=base();f=b.Frame(37.5,126.9,25);a=b.relocate_airport(g,f,Point(-20,200),True);self.assertEqual(a[0],5);self.assertFalse(b.validate(g,[a]));self.assertIsNone(b.airport(base(),(20,100),True,max_shift=0))
    def test_road_footprint(self):
        g=base();g[100,10:30]=8;e=make(g);foot=np.zeros_like(g,bool);foot[100,10:100]=True;e.route_footprints={'D1':(foot,'main')};self.assertTrue(e.metrics()['route_gaps'])
    def test_named_plan(self):
        p={'roads':[{'id':'D1','width':1}],'rivers':[],'airports':[]};ctx={'catalog':{'road':[['D1'],['D2']],'river':[]}}
        p2,change=v.command_plan(p,[{'op':'drop','field':'roads','id':'D1'},{'op':'select','field':'roads','id':'D2','width':1}],ctx);self.assertTrue(change);self.assertEqual(p2['roads'],[{'id':'D2','width':1}]);self.assertEqual(p['roads'][0]['id'],'D1')
    def test_schema(self):
        self.assertFalse(v.review_valid({'approved':'true','issues':[],'actions':[],'quality':100}));self.assertTrue(v.review_valid({'approved':False,'issues':[],'actions':[],'quality':50}))
    def test_publish_retains_approved(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'src';dst=Path(d)/'dst';src.mkdir();templates=Path(__file__).resolve().parents[1]/'site'
            b.save(src,{'code':'SEO','name':'서울'},base(),{'status':'AI_APPROVED','map_sha256':'a','metrics':{}});pub.publish(src,dst,templates,'https://github.com/test/repo/actions/runs/1')
            b.save(src,{'code':'SEO','name':'서울'},base(),{'status':'REVIEW_REQUIRED','map_sha256':'b','metrics':{}});pub.publish(src,dst,templates,'https://github.com/test/repo/actions/runs/2');m=json.loads((dst/'manifest.json').read_text());self.assertTrue(m['cities']['SEO']['approved_available']);self.assertTrue((dst/'approved/SEO/map.html').exists());self.assertEqual(m['cities']['SEO']['status'],'REVIEW_REQUIRED')
    def test_runner_approval_mock(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);folder=out/'TEST-ai';folder.mkdir();f=b.Frame(37.5,126.9,25);f.v2=True;f.relocatable_facilities={}
            ctx={'catalog':{'road':[],'river':[]},'center_policy':{}};plan={'roads':[],'rivers':[],'airports':[]};center={'omitted':[],'accepted_landmarks':[],'accepted_facilities':[],'original_center':[37.5,126.9],'final_center':[37.5,126.9],'shift_km':0,'main_river_guards':[]}
            raw=v.ai.png(base()); prep=(f,center,{}, {},[],np.zeros((500,500)),raw,ctx,plan,None,folder)
            review={'approved':True,'quality':90,'issues':[],'actions':[]};audit={'approved':True,'quality':90,'issues':[]}
            with patch.object(v,'prepare_city',return_value=prep),patch.object(v.ai,'call',side_effect=[review,audit]): self.assertTrue(v.run_city({'code':'TEST','name':'Test'},out,0))
            data=json.loads((out/'TEST.json').read_text());self.assertEqual(data['status'],'AI_APPROVED');self.assertEqual(data['round'],0)
    def test_actual_revision_and_rollback(self):
        # Route-first adaptation. The old fixture was one 190-cell run that stopped in open
        # ground at x=199, and its accepted edit was draw_road over the one mapped cell at
        # x=200. Both relied on behaviour this patch removes on purpose: an open end in a
        # field was not a defect, and draw_road could paint arbitrary coordinates. Now a
        # road must end at a junction, the frame or a facility, and draw_road is refused, so
        # the fixture runs frame to frame and the accepted edit is a real constrained command
        # (trim_spur) that no automatic pass is allowed to make: the 5-cell unselected spur is
        # longer than route-first prune (<=4) and trim_short_stubs (3) may cut. The test still
        # checks the same runner behaviour: a refused transaction is rolled back, the next
        # legal one is applied, and the run approves at round 2 with the edited tile count.
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);folder=out/'TEST-ai';folder.mkdir();f=b.Frame(37.5,126.9,25);f.v2=True;f.relocatable_facilities={}
            ctx={'catalog':{'road':[],'river':[]},'center_policy':{}};plan={'roads':[],'rivers':[],'airports':[]};center={'omitted':[],'accepted_landmarks':[],'accepted_facilities':[],'original_center':[37.5,126.9],'final_center':[37.5,126.9],'shift_km':0,'main_river_guards':[]}
            g=base();g[100,0:500]=8;g[95:100,250]=8   # frame-to-frame main road plus a 5-cell spur
            source=g==8;source[95:100,250]=False      # the spur is not mapped road evidence
            # Route-first needs the raw road edges: without source evidence a map with roads
            # cannot be approved at all, so the same frame-to-frame line is supplied as OSM
            # geometry (tile coordinates) exactly as the real pipeline does.
            road={'type':'way','id':1,'tags':{'highway':'primary','_ai_width':1},'g':LineString([(0,100),(499,100)])}
            f.network_source_elements=[road]
            def fake_build(frame,*a):
                frame.facility_unresolved=[];frame.airport_details=[];frame.facility_relocations=[];frame.network_stats={'roads':{},'rivers':{}};frame.road_source=source;frame.road_candidate_corridor=source
                return g.copy(),[],0,[],[],base()
            raw=v.ai.png(base());prep=(f,center,{}, {},[],np.zeros((500,500)),raw,ctx,plan,None,folder)
            reject={'approved':False,'quality':50,'issues':['spur'],'actions':[{'op':'draw_road','points':[[0,0],[499,499]]}]}
            fix={'approved':False,'quality':50,'issues':['unmapped 5-cell spur'],'actions':[{'op':'trim_spur','point':[250,95]}]}
            review={'approved':True,'quality':90,'issues':[],'actions':[]};audit={'approved':True,'quality':90,'issues':[]}
            with patch.object(v,'prepare_city',return_value=prep),patch.object(v.b,'build',side_effect=fake_build),patch.object(v.b,'geom',side_effect=lambda e,frame:e['g']),patch.object(v.ai,'call',side_effect=[reject,fix,{'prefer_candidate':True},review,audit]): self.assertTrue(v.run_city({'code':'TEST','name':'Test'},out,2))
            data=json.loads((out/'TEST.json').read_text());history=json.loads((folder/'history.json').read_text());self.assertEqual(data['status'],'AI_APPROVED');self.assertEqual(data['round'],2);self.assertFalse(history[0]['transaction']['accepted']);self.assertIn('draw_road disabled',history[0]['transaction']['reason']);self.assertTrue(history[1]['transaction']['accepted']);self.assertEqual(data['metrics']['counts']['8'],500);self.assertTrue(data['metrics']['road_continuity']['source_edges_available'])
    def test_move_airport_guard(self):
        g=base();g[100:116,5:45]=6;f=b.Frame(37.5,126.9,25);f.airport_relocation_names={'A'};e=Editor(g,base(),f,[[5,100,40,16]]);e.frame=f
        rec=b.relocation_record(f,'A','airport',Point(-20,108),Point(25,108));rec.update({'rectangle':[5,100,40,16],'relocated':True});e.details={'airport_details':[rec],'facility_relocations':[rec.copy()]}
        c=e.clone();c.local({'op':'move_airport','name':'A','top_left':[8,100]});self.assertEqual(c.airports[0][0],8);self.assertEqual(e.airports[0][0],5)
        with self.assertRaises(ValueError):c.local({'op':'move_airport','name':'A','top_left':[4,100]})
    def test_stop_on_first_unapproved(self):
        with tempfile.TemporaryDirectory() as d,patch.object(v.b,'load_cities',return_value=[{'code':'SEO','name':'서울'},{'code':'PUS','name':'부산'}]),patch.object(v,'run_city',return_value=False) as run,patch.dict('os.environ',{'GEMINI_API_KEY':'fake'}),patch('sys.argv',['run_v2','--out',d,'--limit','2']):
            self.assertEqual(v.main(),2);self.assertEqual(run.call_count,1)
if __name__=='__main__':unittest.main()
