"""7차 회귀: 열린 끝을 실제로 없앤다(검사 기준은 그대로).

고정 계약(바뀌면 실패해야 함)
  - 선택 도로 옆 1~4칸 raster 잔가지는 교차로까지 되돌려 없앤다. 예전에는
    selected_support(반경 1)가 이 가지를 전부 보호해 SEO 실행에서 44개 막다른 끝이 남았다.
  - 되돌리기는 교차로가 있는 가지, MAX_CUT 이내, 연결성·양안 교량·측면 연결·물 위 도로를
    악화시키지 않을 때만 한다. 되돌린 셀은 end_pruned 로 기록되고 audit.pruned_route_tiles 로
    보고되며, route_coverage 는 그 셀만 tip 으로 제외한다(다른 곳의 노선 구멍은 그대로 오류).
  - 방향을 못 내는 짧은 stub 도 원자료 way 가 이어지면 근거 방향으로 잇는다(끊김 복구).
  - 물가에서 멈춘 끝은 원자료 도로가 실제로 건너는 물길만 교량(81)으로 잇는다.
    물 셀에 원자료 edge 가 없으면 다리를 놓지 않는다.
  - 교량(81)을 지나는 짧은 횡단은 옆 연결(side hook/rung)로 세지 않는다. 마른 땅의
    옆 연결 검사는 그대로다.
"""
import unittest
import numpy as np
import road_continuity_v1 as rc

N = 70


class Fixture:
    def __init__(self, shape=(N, N)):
        self.grid = np.zeros(shape, np.uint8); self.terrain = self.grid.copy()
        self.facility = np.zeros(shape, bool); self.cross = np.zeros(shape, bool)
        self.connect_cross = self.cross.copy()
        self.required_road = self.facility.copy(); self.pruned = self.facility.copy()
        self.route_footprints = {}
        self.continuity_source = rc.SourceGraph(shape); self.continuity_selected = frozenset(); self.log = []

    def draw(self, a, b, code=8):
        for p in rc.digital_line(a, b): self.grid[p] = code

    def water(self, a, b):
        for p in rc.digital_line(a, b): self.terrain[p] = 2

    def source(self, a, b, name=None):
        self.continuity_source.add_path(rc.digital_line(a, b), name, name,
                                       ('ident:' + str(name)) if name else None, None)

    def footprint(self, cells, ident='D1', name='road'):
        mask = np.zeros(self.grid.shape, bool)
        for p in cells: mask[p] = True
        self.route_footprints[ident] = (mask, name)


def through_road_with_stub(stub=10):
    """가로 본선(y=20, 화면 끝~끝) + 교차로에서 남쪽으로 stub 칸 튀어나온 잔가지."""
    e = Fixture()
    e.draw((20, 0), (20, N - 1))
    e.draw((20, 30), (20 + stub, 30))
    e.source((20, 0), (20, N - 1), name='D1')
    e.footprint([(20, x) for x in range(N)] + [(20 + k, 30) for k in range(1, stub + 1)])
    return e


class ShortStubIsRemoved(unittest.TestCase):
    def test_stub_inside_selected_footprint_is_cut_back(self):
        e = through_road_with_stub()
        self.assertEqual(rc.audit(e)['open_ends'], 1)
        rc.resolve_ends(e)
        a = rc.audit(e)
        self.assertEqual(a['open_ends'], 0)
        self.assertFalse(e.grid[22, 30])                       # 잔가지 셀은 지워졌다
        self.assertTrue(e.grid[20, 30])                        # 본선은 그대로
        self.assertTrue(getattr(e, 'end_pruned', np.zeros(e.grid.shape, bool))[22, 30])

    def test_stub_tiles_are_reported_not_counted_as_route_hole(self):
        e = through_road_with_stub()
        rc.resolve_ends(e)
        a = rc.audit(e)
        self.assertEqual(a['missing_route_runs'], 0)           # 되돌린 tip 은 노선 구멍이 아니다
        self.assertGreater(a['pruned_route_tiles'], 0)         # 그러나 조용히 넘어가지 않는다

    def test_short_stub_kept_when_it_is_only_two_cells(self):
        e = through_road_with_stub(2)
        rc.resolve_ends(e)
        self.assertEqual(rc.audit(e)['open_ends'], 0)
        self.assertFalse(e.grid[22, 30])

    def test_long_branch_beyond_limit_is_not_cut(self):
        e = Fixture((140, 140))
        e.draw((20, 0), (20, 139))
        e.draw((20, 30), (20 + rc.MAX_CUT + 6, 30))
        e.source((20, 0), (20, 139), name='D1')
        e.footprint([(20, x) for x in range(140)])
        rc.resolve_ends(e)
        self.assertTrue(rc.roads(e.grid)[(20 + rc.MAX_CUT + 6, 30)])   # 자르지 않았다

    def test_line_without_junction_is_not_cut(self):
        e = Fixture()
        e.draw((20, 10), (20, 40))                             # 양 끝이 모두 열린 한 줄
        rc.resolve_ends(e)
        self.assertEqual(int(rc.roads(e.grid).sum()), 31)


class ShortStubFollowsSource(unittest.TestCase):
    def test_two_cell_stub_joins_road_ahead(self):
        """방향을 못 내는 2칸 stub 도 6칸 앞 도로로 이어진다 — 자르지 않는다."""
        e = Fixture()
        e.draw((0, 30), (N - 1, 30))                               # 세로 본선
        e.draw((18, 30), (18, 32))                                 # 교차로에서 동쪽 2칸 stub
        e.draw((0, 38), (N - 1, 38))                               # 6칸 앞 평행 도로
        e.draw((0, 30), (0, 38))                                   # 위 끝에서 이어져 한 성분
        e.source((18, 32), (18, 38))                               # 원자료가 그 사이를 잇는다
        e.footprint([(y, 30) for y in range(N)])
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 1)
        before = rc.audit(e)['open_ends']
        rc.resolve_ends(e)
        self.assertGreaterEqual(before, 1)
        self.assertTrue(e.grid[18, 32])                            # stub 은 잘리지 않았다


class MappedWaterCrossing(unittest.TestCase):
    def _fixture(self, mapped=True):
        e = Fixture()
        e.draw((20, 0), (20, 25)); e.draw((20, 30), (20, N - 1))    # 강 양안 도로
        e.water((20, 26), (20, 29))                                # 4칸 물
        if mapped:
            e.source((20, 0), (20, N - 1))                         # 원자료 도로가 물을 건넌다
        else:
            e.source((20, 0), (20, 25)); e.source((20, 30), (20, N - 1))
        return e

    def test_mapped_crossing_is_bridged(self):
        e = self._fixture(True)
        self.assertEqual(rc.audit(e)['open_ends'], 2)
        rc.resolve_ends(e)
        a = rc.audit(e)
        self.assertEqual(a['open_ends'], 0)
        self.assertEqual(a['road_components'], 1)
        self.assertTrue((e.grid[20, 26:30] == 81).all())           # 물 위는 교량 코드

    def test_unmapped_crossing_is_not_invented(self):
        e = self._fixture(False)
        rc.resolve_ends(e)
        self.assertFalse((e.grid[20, 26:30] == 81).any())
        self.assertGreaterEqual(rc.audit(e)['open_ends'], 1)


class ShortcutAuditBridge(unittest.TestCase):
    def test_bridge_crossing_is_not_a_lateral_link(self):
        e = Fixture()
        e.draw((10, 0), (10, 30)); e.draw((10, 34), (10, N - 1))
        e.water((10, 31), (10, 33))
        for x in (31, 32, 33):
            e.grid[10, x] = 81; e.cross[10, x] = True
        self.assertEqual([x for x in rc.shortcut_audit(e) if not x['mapped']], [])

    def test_dry_rung_is_still_reported(self):
        e = Fixture()
        e.draw((0, 10), (N - 1, 10)); e.draw((0, 17), (N - 1, 17))   # 평행한 두 축
        e.draw((30, 11), (30, 16))                                   # 마른 땅 6칸 옆 연결
        bad = [x for x in rc.shortcut_audit(e) if not x['mapped']]
        self.assertTrue(bad)
        self.assertEqual({x['kind'] for x in bad}, {'parallel_rung'})


class ResolveIsIdempotent(unittest.TestCase):
    def test_second_run_changes_nothing(self):
        e = through_road_with_stub()
        rc.resolve_ends(e); first = e.grid.copy()
        rc.resolve_ends(e)
        self.assertTrue((e.grid == first).all())


class InstallWiresResolution(unittest.TestCase):
    def test_auto_runs_end_resolution(self):
        class Stub:
            def __init__(self): self.calls = []
            def auto(self, *a, **k): return self
            def metrics(self): return {}
            def local(self, *a, **k): return None
            def clone(self): import copy; return copy.copy(self)
            def thin_to_centerline(self): return 0
            def link_components(self, *a, **k): return []
            def close_open_ends(self, *a, **k): return []
            def close_short_gaps(self, *a, **k): return []
            def short_gap_ends(self, *a, **k): return []
            def extend_ends(self, *a, **k): return []
            def prune_dead_ends(self, *a, **k): return []
            def trim_short_stubs(self, *a, **k): return 0
        rc.install(Stub)
        e = Stub()
        e.grid = np.zeros((10, 10), np.uint8); e.terrain = e.grid.copy()
        e.facility = np.zeros((10, 10), bool); e.cross = e.facility.copy()
        e.mountain = e.facility.copy(); e.required_road = e.facility.copy(); e.pruned = e.facility.copy()
        e.connect_cross = e.facility.copy()
        e.route_footprints = {}; e.continuity_source = rc.SourceGraph((10, 10)); e.log = []
        calls = []
        original = rc.resolve_ends
        rc.resolve_ends = lambda ed: calls.append(ed)
        try:
            e.auto()
        finally:
            rc.resolve_ends = original
        self.assertEqual(calls, [e])


if __name__ == '__main__':
    unittest.main()
