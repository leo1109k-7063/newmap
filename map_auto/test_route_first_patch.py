"""Deterministic contract tests, no Gemini, OSM network or GitHub credentials."""
import copy, unittest
from types import SimpleNamespace
import numpy as np
from shapely.geometry import LineString, box
import road_continuity_v1 as rc

class Fixture:
    def __init__(self,shape=(70,70)):
        self.grid=np.zeros(shape,np.uint8); self.terrain=self.grid.copy()
        self.facility=np.zeros(shape,bool); self.cross=np.zeros(shape,bool); self.connect_cross=self.cross.copy()
        self.required_road=self.facility.copy(); self.pruned=self.facility.copy(); self.route_footprints={}
        self.continuity_source=rc.SourceGraph(shape); self.continuity_selected=frozenset(); self.log=[]
    def draw(self,a,b,code=8):
        for p in rc.digital_line(a,b): self.grid[p]=code
    def source(self,a,b,name=None,highway=None,graph_name=None):
        # 카탈로그 도로처럼 ident 와 이름을 함께 준다(build_evidence 와 같은 형태).
        self.continuity_source.add_path(rc.digital_line(a,b),name,graph_name or name,
                                        ('ident:'+str(name)) if name else None,highway)
    def select(self,name,points,graph_name=None):
        self.continuity_selected=self.continuity_selected|{name}
        f=np.zeros_like(self.grid,bool)
        for a,b in zip(points,points[1:]):
            self.source(a,b,name,graph_name=graph_name)
            for p in rc.digital_line(a,b): f[p]=True
        self.route_footprints[name]=(f,name)

class RouteFirstTests(unittest.TestCase):
    def test_staircase_four_connected_and_reversible(self):
        a,b=(2,3),(12,18); p=rc.digital_line(a,b)
        self.assertEqual(p,rc.digital_line(b,a)[::-1]); self.assertEqual(p[-1],b)
        self.assertTrue(all(abs(y-v)+abs(x-u)==1 for (y,x),(v,u) in zip(p,p[1:])))
    def test_side_link_not_created_even_one_cell(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.draw((0,22),(69,22))
        self.assertIsNone(rc.propose(e,(25,20),0,8)); self.assertFalse(e.grid[25,21])
    def test_forward_real_named_preferred_to_nearby_parallel(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.draw((0,22),(69,22)); e.draw((40,0),(40,69))
        e.select('main',[(0,20),(40,20)])
        c=rc.propose(e,(25,20)); self.assertIsNotNone(c); self.assertEqual(c.kind,'named_source'); self.assertEqual(c.hit,(40,20))
        self.assertTrue(rc.commit_extension(e,(25,20),c)); self.assertFalse(e.grid[25,21]); self.assertTrue(np.all(e.grid[0:41,20]==8))
    def test_forward_gap_two_cells(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.draw((28,0),(28,69))
        c=rc.propose(e,(25,20),0,8); self.assertEqual(c.hit,(28,20)); self.assertEqual(c.cells,((26,20),(27,20)))
    def test_virtual_cap_and_no_water_mountain(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.draw((35,0),(35,69)); self.assertIsNone(rc.propose(e,(25,20),0,99))
        for t in (1,2,3):
            e=Fixture(); e.draw((0,20),(25,20)); e.draw((29,0),(29,69)); e.terrain[26:28,:]=t; e.grid[26:28,:]=t
            self.assertIsNone(rc.propose(e,(25,20),0,8))
    def test_real_curve_preserved(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.draw((25,35),(69,35))
        e.select('bend',[(0,20),(25,20),(25,35),(69,35)])
        c=rc.propose(e,(25,20)); self.assertIsNotNone(c); self.assertEqual(c.kind,'named_source'); self.assertEqual(c.hit,(25,35))
    def test_real_long_connector(self):
        e=Fixture((110,110)); e.draw((0,30),(20,30)); e.draw((76,30),(109,30)); e.source((0,30),(109,30))
        self.assertEqual(rc.component_count(rc.roads(e.grid)),2)
        out=rc.connect_components(e); self.assertTrue(out); self.assertEqual(rc.component_count(rc.roads(e.grid)),1); self.assertEqual(out[0]['tiles'],55)
    def test_corridor_proximity_not_edge_evidence(self):
        e=Fixture(); e.draw((0,20),(20,20)); e.draw((20,22),(69,22)); e.source((0,20),(20,20)); e.source((20,22),(69,22))
        rc.connect_components(e,8); self.assertFalse(e.grid[20,21]); self.assertEqual(rc.component_count(rc.roads(e.grid)),2)
    def test_map_edge_extension(self):
        e=Fixture(); e.draw((0,20),(64,20)); c=rc.propose(e,(64,20),0,8); self.assertEqual(c.hit,(69,20))
    def test_facility_end_is_valid(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.facility[26:36,20:30]=True; e.grid[e.facility]=6
        self.assertNotIn((25,20),rc.bad_ends(e)); self.assertIsNone(rc.propose(e,(25,20)))
    def test_fake_rung_audited_and_redundant_removed(self):
        e=Fixture(); e.draw((0,20),(69,20)); e.draw((0,23),(69,23)); e.draw((10,20),(10,23)); e.draw((40,20),(40,23))
        e.source((0,20),(69,20)); e.source((0,23),(69,23)); e.source((10,20),(10,23))
        issues=rc.shortcut_audit(e); bad=[q for q in issues if not q['mapped']]
        self.assertTrue(any(q['kind']=='parallel_rung' and q['bbox'][1]==40 for q in bad)); self.assertTrue(rc.repair_shortcuts(e)); self.assertFalse(e.grid[40,21]); self.assertEqual(rc.component_count(rc.roads(e.grid)),1)
    def test_one_cell_rung_detected(self):
        e=Fixture(); e.draw((0,20),(69,20)); e.draw((0,22),(69,22)); e.draw((30,20),(30,22)); e.source((0,20),(69,20)); e.source((0,22),(69,22))
        self.assertGreater(rc.audit(e)['unsupported_short_links'],0)
    def test_hook_detected_not_only_junction_to_junction(self):
        e=Fixture(); e.draw((0,20),(30,20)); e.draw((0,23),(69,23)); e.draw((30,20),(30,23)); e.draw((10,20),(10,23)); e.source((0,20),(69,20)); e.source((0,23),(69,23)); e.source((10,20),(10,23))
        bad=[q for q in rc.shortcut_audit(e) if not q['mapped']]
        self.assertTrue(any(q['kind']=='side_hook' for q in bad)); self.assertTrue(rc.repair_shortcuts(e))
        self.assertFalse(e.grid[30,21]); self.assertTrue(np.all(e.grid[:,20]==8)); self.assertEqual(rc.component_count(rc.roads(e.grid)),1)
    def test_real_mapped_cross_not_flagged(self):
        e=Fixture(); e.draw((0,20),(69,20)); e.draw((0,23),(69,23)); e.draw((30,20),(30,23)); e.source((0,20),(69,20)); e.source((0,23),(69,23)); e.source((30,20),(30,23))
        self.assertEqual(rc.audit(e)['unsupported_short_links'],0); self.assertGreater(rc.audit(e)['mapped_short_links'],0)
    def test_true_perpendicular_T_is_not_hook(self):
        e=Fixture(); e.draw((0,23),(69,23)); e.draw((30,0),(30,23)); e.source((0,23),(69,23)); e.source((30,0),(30,23))
        self.assertEqual(rc.audit(e)['unsupported_short_links'],0)
    def test_raster_jitter_of_mapped_road_is_evidence(self):
        # Real sample: 서울 한글비석로 (OSM way 481576483, tile area x236-241 y246-249).
        # The map's own line drawing (build.line_mask + centre-line thinning) rasterises it
        # one cell off this module's ordered source raster, so the exact edge test fails and
        # the audit reported a real road as an invented short link. A 1-cell, ordered,
        # single-way alignment must count as evidence.
        e=Fixture((260,260))
        e.continuity_source.add_path([(247,236),(247,237),(247,238),(248,238),(248,239)])
        tiles=[(247,236),(247,237),(247,238),(247,239),(248,239)]
        self.assertFalse(e.continuity_source.has_path(tiles,shift=1))
        self.assertTrue(e.continuity_source.follows(tiles,shift=1,tolerance=1))
        self.assertTrue(e.continuity_source.follows(tiles[::-1],shift=1,tolerance=1))
    def test_jittered_mapped_hook_is_not_unsupported(self):
        e=Fixture(); e.draw((0,20),(30,20)); e.draw((0,23),(69,23)); e.draw((30,20),(30,23)); e.draw((10,20),(10,23))
        e.source((0,20),(69,20)); e.source((0,23),(69,23)); e.source((10,20),(10,23))
        self.assertEqual(rc.audit(e)['unsupported_short_links'],1)
        # Same corridor with the real way's own raster, 1 cell off the map's cells.
        for a,z in [((30,20),(31,21)),((31,21),(31,22)),((31,22),(30,23))]:
            e.continuity_source.add_path(rc.digital_line(a,z))
        audit=rc.audit(e); self.assertEqual(audit['unsupported_short_links'],0); self.assertGreater(audit['mapped_short_links'],0)
    def test_jitter_does_not_excuse_a_side_rung(self):
        # Two parallel mapped roads, a short rung with no source under it, and a jittered
        # real chain elsewhere: the rung must still be reported as unsupported.
        e=Fixture(); e.draw((0,20),(69,20)); e.draw((0,23),(69,23)); e.draw((30,20),(30,23))
        e.source((0,20),(69,20)); e.source((0,23),(69,23))
        for a,z in [((50,20),(51,21)),((51,21),(51,22)),((51,22),(50,23))]:
            e.continuity_source.add_path(rc.digital_line(a,z))
        rung=[(30,20),(30,21),(30,22),(30,23)]
        self.assertFalse(e.continuity_source.follows(rung,shift=1,tolerance=1))
        self.assertEqual(rc.audit(e)['unsupported_short_links'],1)
    def test_prune_protects_selected_main_and_long_ends(self):
        e=Fixture(); e.draw((0,20),(69,20)); e.draw((30,20),(30,23)); e.draw((40,20),(40,32)); e.select('protected',[(30,20),(30,23)])
        self.assertEqual(rc.prune(e),[]); self.assertTrue(e.grid[30,23]); self.assertTrue(e.grid[40,32]); self.assertEqual(len(rc.bad_ends(e)),2)
    def test_prune_only_unselected_short_spur(self):
        e=Fixture(); e.draw((0,20),(69,20)); e.draw((30,20),(30,23)); e.source((0,20),(69,20))
        self.assertTrue(rc.prune(e)); self.assertFalse(e.grid[30,23]); self.assertEqual(rc.component_count(rc.roads(e.grid)),1)
    def test_audit_no_pruned_exemption(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.select('main',[(0,20),(69,20)]); e.pruned[26:,20]=True
        self.assertGreater(rc.audit(e)['missing_route_runs'],0)
    def test_terrain_bridge_tunnel_only_real(self):
        e=Fixture(); e.draw((0,20),(20,20)); e.draw((29,0),(29,69)); e.select('main',[(0,20),(29,20)])
        e.terrain[22,20]=e.grid[22,20]=3; e.terrain[24,20]=e.grid[24,20]=2; e.connect_cross[24,20]=True
        c=rc.propose(e,(20,20)); self.assertIsNotNone(c); rc.commit_extension(e,(20,20),c)
        self.assertEqual(e.grid[22,20],82); self.assertEqual(e.grid[24,20],81); self.assertEqual(e.grid[23,20],8)
    def test_source_build_filters_and_clips(self):
        frame=SimpleNamespace(domain=box(0,0,70,70)); make=lambda pts,t:{'tags':{'highway':'primary',**t},'geom':LineString(pts)}
        src=make([(-10,20),(80,20)],{}); no=make([(30,0),(30,69)],{'access':'private'})
        g=rc.build_evidence({'D1':{'kind':'road','elements':[(src,False)]}},[no],frame,lambda e,f:e['geom'],(70,70))
        self.assertTrue(g.has_path([(20,20),(20,21)])); self.assertFalse(g.has_path([(20,30),(21,30)])); self.assertFalse(g.edges.flags.writeable)
    def test_no_source_is_not_approval(self):
        e=Fixture(); e.draw((0,20),(69,20)); self.assertFalse(rc.audit(e)['source_edges_available'])

    def test_uncatalogued_actual_connectors_available(self):
        frame=SimpleNamespace(domain=box(0,0,70,70),network_source_elements=[{'id':100,'type':'way','tags':{'highway':'unclassified'},'geom':LineString([(20,0),(20,69)])}])
        g=rc.build_evidence({},[],frame,lambda e,f:e['geom'],(70,70))
        self.assertTrue(g.has_path([(20,20),(21,20)]))
    def test_repair_rung_does_not_delete_selected_axes(self):
        e=Fixture(); e.draw((0,20),(69,20)); e.draw((0,22),(69,22)); e.draw((10,20),(10,22)); e.draw((40,20),(40,22))
        e.select('A',[(0,20),(69,20)]); e.select('B',[(0,22),(69,22)]); e.source((10,20),(10,22))
        self.assertTrue(rc.repair_shortcuts(e)); self.assertFalse(e.grid[40,21]); self.assertTrue(np.all(e.grid[:,20]==8)); self.assertTrue(np.all(e.grid[:,22]==8))
    def test_commit_rejects_noncontiguous_forged_path(self):
        e=Fixture(); e.draw((0,20),(25,20)); before=e.grid.copy()
        self.assertFalse(rc.commit_extension(e,(25,20),rc.Extension(((25,23),),(25,24),'virtual')))
        np.testing.assert_array_equal(before,e.grid)
    def test_adapter_no_source_cannot_pass_and_direct_draw_blocked(self):
        class Stub(Fixture):
            def clone(self): return copy.copy(self)
            def auto(self): return self
            def metrics(self): return {'errors':[]}
            def local(self,action): self.draw((30,20),(30,23)); return self
            link_components=close_open_ends=close_short_gaps=short_gap_ends=extend_ends=prune_dead_ends=trim_short_stubs=lambda self,*a,**k:None
        rc.install(Stub)
        e=Stub(); e.draw((0,20),(69,20)); e.draw((0,23),(69,23))
        self.assertTrue(e.metrics()['errors'])
        e.source((0,20),(69,20)); e.source((0,23),(69,23)); before=e.grid.copy()
        with self.assertRaises(ValueError): e.local({'op':'draw_road'})
        with self.assertRaises(ValueError): e.local({'op':'other'})
        np.testing.assert_array_equal(before,e.grid)
        z=e.clone(); z.grid[0,20]=0; self.assertEqual(e.grid[0,20],8)

    def test_diagonal_touch_requires_source_edge(self):
        e=Fixture(); e.grid[20,20]=8; e.grid[21,21]=8
        self.assertEqual(rc.diagonal_repair(e),0)
        e.source((20,20),(21,21)); self.assertEqual(rc.diagonal_repair(e),1)
        self.assertEqual(rc.component_count(rc.roads(e.grid)),1)

    # ---- 문제 B: 이름 단위 계획 보정 ----
    def _main_and_connector(self,connector_name='A',connector_class=None,connector_ident=None,y0=26,y1=34):
        """선택된 본선(A)이 (25,20) 에서 끝나고, 같은 이름의 계획 밖 실제 구간이
        (26,20)..(34,20) 로 이어진 뒤 (35,*) 교차로에 닿는 상황. 빈 구간 9칸은
        가상 연장 상한(8)을 넘으므로 가상 연장으로는 메울 수 없다."""
        e=Fixture(); e.draw((0,20),(25,20)); e.select('D1',[(0,20),(25,20)],graph_name='A')
        e.draw((35,5),(35,35)); e.source((35,5),(35,35))
        e.continuity_source.add_path(rc.digital_line((y0,20),(y1,20)),connector_ident,connector_name,
                                     'ident:'+str(connector_ident) if connector_ident else 'way:9001',connector_class)
        return e

    def test_same_name_unselected_segment_is_joined_and_planned(self):
        e=self._main_and_connector(connector_ident='D2')
        c=rc.propose(e,(25,20))
        self.assertIsNotNone(c); self.assertEqual(c.kind,'named_jitter'); self.assertEqual(c.route,'A')
        self.assertEqual(c.hit,(35,20)); self.assertEqual(len(c.cells),9)
        self.assertTrue(rc.commit_extension(e,(25,20),c))
        self.assertTrue(all(e.grid[y,20]==8 for y in range(0,36)))
        note=rc.plan_note(e,(25,20),c)
        self.assertIsNotNone(note); self.assertEqual(note['name'],'A'); self.assertEqual(note['catalog_ids'],['D2'])
        self.assertEqual(note['outside_plan_tiles'],9); self.assertGreater(note['name_total_tiles'],9)
        plan,added=rc.apply_plan_corrections({'roads':[{'id':'D1','width':1}]},[note],['D1','D2'])
        self.assertEqual(added,['D2']); self.assertEqual([x['id'] for x in plan['roads']],['D1','D2'])

    def test_extend_records_plan_correction_and_protects_cells(self):
        e=self._main_and_connector(connector_ident='D2')
        done=rc.extend(e)
        self.assertTrue(done); self.assertTrue(done[0]['planned'])
        self.assertEqual(len(e.plan_corrections),1)
        self.assertTrue(rc.selected_support(e,[(27,20)],radius=0))
        self.assertEqual(rc.audit(e)['plan_correction_tiles'],9)

    def test_different_name_continuation_is_not_a_plan_correction(self):
        e=self._main_and_connector(connector_name='B')
        self.assertIsNone(rc.propose(e,(25,20)))
        self.assertFalse(e.grid[26,20]); self.assertIn((25,20),rc.bad_ends(e))

    def test_ramp_of_same_name_is_not_plan_evidence(self):
        e=self._main_and_connector(connector_class='primary_link')
        self.assertIsNone(rc.propose(e,(25,20))); self.assertFalse(e.grid[26,20])

    def test_same_name_unclassified_segment_is_usable(self):
        e=self._main_and_connector(connector_class='unclassified')
        c=rc.propose(e,(25,20)); self.assertIsNotNone(c); self.assertEqual(c.kind,'named_jitter')
        self.assertTrue(rc.commit_extension(e,(25,20),c)); self.assertTrue(e.grid[34,20])

    def test_same_name_service_segment_is_not_main_line(self):
        # 같은 이름이라도 service(주차장 진입·골목)는 본선 근거가 아니다.
        e=self._main_and_connector(connector_class='service')
        self.assertIsNone(rc.propose(e,(25,20))); self.assertFalse(e.grid[26,20])

    def test_same_name_continuation_must_land_on_road(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.select('D1',[(0,20),(25,20)],graph_name='A')
        e.continuity_source.add_path(rc.digital_line((26,20),(34,20)),None,'A','way:9002','tertiary')
        self.assertIsNone(rc.propose(e,(25,20))); self.assertFalse(e.grid[26,20])

    def test_parallel_same_name_carriageway_is_not_runged(self):
        # 같은 이름의 평행 차로가 2칸 옆에 있고, 그 차로만 교차로에 닿는 상황.
        # 본선이 끝난 자리에서 옆 차로로 꺾어 들어가는 1~2칸 연결은 만들지 않는다.
        e=Fixture(); e.draw((0,20),(25,20)); e.select('D1',[(0,20),(25,20)],graph_name='A')
        e.draw((0,22),(69,22)); e.source((0,22),(69,22),'A',graph_name='A')
        e.draw((35,5),(35,35)); e.source((35,5),(35,35))
        self.assertIsNone(rc.propose(e,(25,20))); self.assertFalse(e.grid[25,21]); self.assertFalse(e.grid[26,21])
        self.assertEqual(rc.audit(e)['unsupported_short_links'],0)

    def test_apply_plan_corrections_ignores_unknown_and_duplicates(self):
        plan={'roads':[{'id':'D1','width':1}]}
        notes=[{'catalog_ids':['D9','D1','D2']}]
        plan,added=rc.apply_plan_corrections(plan,notes,['D1','D2'])
        self.assertEqual(added,['D2']); self.assertEqual([x['id'] for x in plan['roads']],['D1','D2'])
        again,_=rc.apply_plan_corrections(plan,[{'catalog_ids':['D2']}],['D2'])
        self.assertEqual([x['id'] for x in again['roads']],['D1','D2'])

    def test_clone_keeps_plan_corrections_separate(self):
        class Stub(Fixture):
            def clone(self): return copy.copy(self)
            def auto(self): return self
            def metrics(self): return {'errors':[]}
            def local(self,a): return None
            link_components=close_open_ends=close_short_gaps=short_gap_ends=extend_ends=prune_dead_ends=trim_short_stubs=lambda self,*a,**k:None
        rc.install(Stub)
        e=Stub(); e.draw((0,20),(69,20)); e.plan_corrections=[{'name':'A'}]
        z=e.clone(); z.plan_corrections.append({'name':'B'})
        self.assertEqual([x['name'] for x in e.plan_corrections],['A'])

    # ---- 3차: 계획 밖 판정 (원자료가 카탈로그 그룹과 network_source_elements 양쪽으로 들어오는 실제 구조) ----
    def _evidence(self,group_end,extra=()):
        """카탈로그 그룹 D1('A')의 way 100 과, 선택과 무관한 원자료 way 들로 그래프를 만든다.
        run_v2/prepare_v2 는 b.osm 결과를 `frame.network_source_elements` 로 함께 넘기므로
        같은 도로가 `ident:D1` 과 `way:100` 두 키로 들어온다(2차 로그 §14-3 의 실제 구조)."""
        way=lambda i,x,y0,y1,t:{'id':i,'type':'way','tags':t,'geom':LineString([(x,y0),(x,y1)])}
        main=way(100,20,0,group_end,{'highway':'primary','name':'A'})
        tails=[way(i,20,y0,y1,{'highway':'tertiary','name':'A'}) for i,y0,y1 in extra]
        frame=SimpleNamespace(domain=box(0,0,70,70),network_source_elements=[main]+tails)
        groups={'D1':{'kind':'road','name':'A','elements':[(main,False)]}}
        g=rc.build_evidence(groups,[],frame,lambda e,f:e['geom'],(70,70))
        e=Fixture(); e.continuity_source=g; e.continuity_selected=frozenset({'D1'})
        e.draw((0,20),(25,20)); e.draw((35,5),(35,35))    # 본선은 25 에서 끊기고, 교차로만 그려져 있다
        return e,g

    def test_catalog_way_duplicate_keeps_its_group(self):
        e,g=self._evidence(40)
        self.assertEqual(g.way_meta['ident:D1']['catalog'],'D1')
        self.assertEqual(g.way_meta['way:100']['catalog'],'D1')   # 중복 키도 제 계획 그룹을 안다

    def test_own_selected_ways_are_not_plan_corrections(self):
        # 같은 이름 본선을 자기 계획 안의 실제 way 로 이은 경우는 계획 보정이 아니다.
        # (수정 전에는 way:100 이 catalog None 이라 9칸 전부 '계획 밖'으로 오판했다.)
        e,g=self._evidence(40)
        c=rc.propose(e,(25,20))
        self.assertIsNotNone(c); self.assertEqual(c.hit,(35,20))          # 자기 계획 안의 실제 way 로 이어진다
        self.assertTrue(rc.commit_extension(e,(25,20),c))
        self.assertIsNone(rc.plan_note(e,(25,20),c)); self.assertEqual(rc.audit(e)['plan_corrections'],[])

    def test_unmapped_same_name_way_is_the_only_plan_correction(self):
        # 카탈로그 그룹이 없는 같은 이름 실제 way 로 이은 경우만 계획 보정으로 남는다.
        e,g=self._evidence(25,extra=[(200,26,34)])
        self.assertIsNone(g.way_meta['way:200'].get('catalog'))
        c=rc.propose(e,(25,20))
        self.assertIsNotNone(c); self.assertEqual(c.hit,(35,20))
        self.assertTrue(rc.commit_extension(e,(25,20),c))
        note=rc.plan_note(e,(25,20),c)
        self.assertIsNotNone(note); self.assertEqual(note['name'],'A')
        self.assertEqual(note['outside_plan_tiles'],9); self.assertEqual(note['catalog_ids'],[])
        self.assertIn('200',note['ways'])

    # ---- 3차: 수역 횡단 근거 (수역은 실제보다 1~2칸 넓게 그려진다) ----
    def _river_crossing(self,evidence=True):
        """도로가 (25,20) 에서 끊기고 x=26..28 이 하천, 건너편 (29,20) 에 도로가 있는 상황.
        원자료 도로는 하천을 실제로 가로지른다(0..60). 횡단 근거(교량/횡단 셀)는
        수면 안쪽 한 칸에만 찍혀 있다 — 실제 수역 마스크 폭 때문에 생기는 1칸 차이."""
        e=Fixture(); e.draw((0,20),(25,20)); e.draw((29,20),(60,20))
        e.terrain[26:29,:]=2; e.grid[26:29,:]=2
        e.source((0,20),(60,20))
        if evidence: e.cross[27,21]=True
        return e

    def test_river_crossing_within_evidence_radius_is_bridged(self):
        e=self._river_crossing()
        c=rc.propose(e,(25,20))
        self.assertIsNotNone(c); self.assertEqual(c.hit,(29,20)); self.assertEqual(len(c.cells),3)
        self.assertTrue(rc.commit_extension(e,(25,20),c))
        self.assertTrue(all(e.grid[y,20]==81 for y in (26,27,28)))
        # 양안 연결(bridge_audit)은 실제 Editor 검사로 검증한다(overnight_artifacts/round3 측정: half=0)

    def test_river_without_crossing_evidence_is_not_bridged(self):
        e=self._river_crossing(evidence=False)
        self.assertIsNone(rc.propose(e,(25,20)))
        self.assertNotIn(int(e.grid[27,20]),(8,81)); self.assertNotIn(int(e.grid[28,20]),(8,81))

    def test_river_crossing_must_reach_the_far_bank(self):
        e=Fixture(); e.draw((0,20),(25,20)); e.terrain[26:29,:]=2; e.grid[26:29,:]=2
        e.source((0,20),(28,20)); e.cross[27,21]=True      # 원자료 도로가 물속에서 끝난다
        self.assertIsNone(rc.propose(e,(25,20))); self.assertNotIn(int(e.grid[27,20]),(8,81))

    def test_riverside_parallel_water_is_not_a_bridge(self):
        # 강을 따라가는 도로: 물이 옆에 있지만 횡단 근거가 없으므로 물 위에 덱을 깔지 않는다.
        e=Fixture(); e.draw((0,18),(60,18)); e.terrain[:,20:23]=2; e.grid[:,20:23]=2
        e.source((0,18),(60,18))
        self.assertFalse(rc.legal(e,(30,20),True)); self.assertFalse(rc.legal(e,(30,21),True))


if __name__=='__main__': unittest.main(verbosity=2)
