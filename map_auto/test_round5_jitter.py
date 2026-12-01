"""5차 회귀: 세선화 뒤 1칸 래스터 지터 재연결 · 터널 입구 방향 근거 · 고립 셀 정리 · 밀도 add 가드.

고정 계약(바뀌면 실패해야 함)
  - 원자료 way edge 열이 1칸 어긋나 있을 때만 재연결한다(정확 edge 우선).
  - 원자료 근거가 없거나 2칸 어긋나면 절대 잇지 않는다(가짜 옆 연결 금지).
  - 터널(82) 막다른 끝은 지도 stub 이 짧아도 그 셀을 지나는 실제 way 방향으로만 연장한다.
  - 고립 1칸(deg 0)은 선택 도로 근거 밖일 때만 지운다.
  - 밀도 하한 add 는 현재 도로망에 실제 원자료로 닿는 도로를 먼저 더한다.
"""
import unittest
from types import SimpleNamespace
import numpy as np
import road_continuity_v1 as rc


class Fixture:
    def __init__(self, shape=(70, 70)):
        self.grid = np.zeros(shape, np.uint8); self.terrain = self.grid.copy()
        self.facility = np.zeros(shape, bool); self.cross = np.zeros(shape, bool)
        self.connect_cross = self.cross.copy()
        self.required_road = self.facility.copy(); self.pruned = self.facility.copy()
        self.route_footprints = {}
        self.continuity_source = rc.SourceGraph(shape); self.continuity_selected = frozenset(); self.log = []
        # 6차: 1칸 지터 근거는 세선화 뒤에만 쓴다. 이 fixture 는 이미 중심선이 세선화된
        # 지도 상태를 모사하므로(5차 계약) 그 표시를 켜 둔다. 세선화 이전 동작은
        # test_round6_thin_jitter.py 가 따로 고정한다.
        self._rf_thinned = True

    def draw(self, a, b, code=8):
        for p in rc.digital_line(a, b): self.grid[p] = code

    def source(self, a, b, name=None):
        self.continuity_source.add_path(rc.digital_line(a, b), name, name,
                                       ('ident:' + str(name)) if name else None, None)


class JitterReconnect(unittest.TestCase):
    def _two_segments(self, gap=12):
        """row 20 에 12칸 틈을 둔 두 도로. 원자료 way 는 row 21(1칸 아래)을 지난다."""
        e = Fixture()
        e.draw((20, 0), (20, 19)); e.draw((20, 19 + gap + 1), (20, 60))
        return e

    def test_exact_edges_alone_cannot_join_shifted_source(self):
        e = self._two_segments()
        e.source((21, 0), (21, 60))
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)
        self.assertFalse(e.continuity_source.has_path([(20, 19), (20, 20)]))
        rc.JITTER_OFFSETS, saved = (), rc.JITTER_OFFSETS
        try:
            rc.connect_components(e, 0)          # 지터 금지 + 가상 연장 금지
        finally:
            rc.JITTER_OFFSETS = saved
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)

    def test_one_cell_jitter_joins_with_real_way_evidence(self):
        e = self._two_segments()
        e.source((21, 0), (21, 60))
        out = rc.connect_components(e, 0)         # 가상 연장(max_gap) 금지: 지터 근거만 본다
        self.assertTrue(out)
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 1)
        kinds = {z['kind'] for z in out}
        self.assertIn('source_graph_jitter', kinds)
        # 새로 칠한 칸은 모두 원자료 way 의 1칸 평행이동 위에 있다(2칸 옆이 아님).
        for p in [(20, x) for x in range(20, 32)]:
            self.assertEqual(int(e.grid[p]), 8)
        self.assertEqual(rc.audit(e)['unsupported_short_links'], 0)   # 근거 있는 연결만

    def test_no_source_evidence_never_joins(self):
        e = self._two_segments()
        rc.connect_components(e, 0)
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)
        self.assertFalse(e.grid[20, 20:31].any())

    def test_two_cell_offset_is_not_evidence(self):
        e = self._two_segments()
        e.source((22, 0), (22, 60))               # 2칸 아래: 지터 허용 범위(1칸) 밖
        rc.connect_components(e, 0)
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)
        self.assertFalse(e.grid[20, 20:31].any())

    def test_shifted_edges_keep_direction_bits(self):
        arr = np.zeros((6, 6), np.uint8); arr[3, 3] = 0b0101
        out = rc.shifted(arr, (-1, 0))
        self.assertEqual(int(out[2, 3]), 0b0101)   # 셀만 옮기고 방향은 그대로
        self.assertEqual(int(out.sum()), 0b0101)


class TunnelPortalHeading(unittest.TestCase):
    def _fixture(self, code=82):
        """세로 간선에서 동쪽으로 2칸만 보이는 터널 stub, 원자료 도로는 산속으로 계속된다."""
        e = Fixture()
        e.terrain[:, 13:] = 3
        e.draw((0, 10), (69, 10))                 # 간선(남북)
        for x in (11, 12):
            e.grid[30, x] = code
        e.terrain[30, 11:13] = 3
        e.source((30, 10), (30, 69))              # 원자료: 간선에서 산을 가로질러 계속
        return e

    def test_short_tunnel_stub_takes_way_direction(self):
        e = self._fixture(82)
        r = rc.roads(e.grid)
        self.assertIsNone(rc.heading(r, (30, 12))[0])          # 지도 stub 이 짧아 방향 없음
        v, chain = rc.source_heading(e, (30, 12))
        self.assertEqual(tuple(np.round(v, 3)), (0.0, 1.0))    # 원자료 way 진행 방향
        c = rc.propose(e, (30, 12))
        self.assertIsNotNone(c)
        self.assertTrue(rc.commit_extension(e, (30, 12), c))
        self.assertEqual(int((e.grid == 82).sum()), 2 + len(c.cells))
        self.assertTrue(np.all(e.grid[30, 13:13 + len(c.cells)] == 82))
        self.assertTrue(np.all(e.terrain[30, 13:] == 3))      # 산 밖 82 를 만들지 않는다

    def test_plain_road_short_stub_gets_no_way_heading(self):
        e = self._fixture(8)
        self.assertEqual(rc.source_heading(e, (30, 12)), (None, None))

    def test_no_way_evidence_no_heading(self):
        e = self._fixture(82)
        e.continuity_source = rc.SourceGraph(e.grid.shape)
        self.assertEqual(rc.source_heading(e, (30, 12)), (None, None))
        self.assertIsNone(rc.propose(e, (30, 12)))


class IsolatedCell(unittest.TestCase):
    def test_isolated_cell_removed_when_unprotected(self):
        e = Fixture(); e.draw((10, 30), (10, 40)); e.grid[40, 40] = 8
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)
        rc.prune(e)
        self.assertFalse(e.grid[40, 40])
        self.assertTrue(any(z.get('op') == 'prune_isolated_cells' for z in e.log))

    def test_isolated_cell_kept_inside_selected_route(self):
        e = Fixture(); e.draw((10, 30), (10, 40)); e.grid[40, 40] = 8
        fp = np.zeros_like(e.grid, bool); fp[40, 40] = True
        e.route_footprints = {'D9': (fp, 'D9')}
        rc.prune(e)
        self.assertTrue(e.grid[40, 40])           # 선택 도로 근거는 지우지 않는다


class DensityAddGuard(unittest.TestCase):
    def test_add_prefers_road_touching_current_network(self):
        import ai_agent as ai
        shape = (60, 60)
        e = SimpleNamespace(grid=np.zeros(shape, np.uint8))
        e.grid[30, 0:25] = 8
        named = {}
        for ident, (y, x) in (('D1', (30, 25)), ('D2', (29, 24)), ('D3', (55, 55))):
            arr = np.zeros(shape, np.uint8); arr[y, x] = 1; named[ident] = arr
        e.continuity_source = SimpleNamespace(named=named)
        rows = {i: [i, i, ['secondary'], 1.0, 0, 0, 0, 1, 0, 1, 0] for i in named}
        for i, row in rows.items():                              # 같은 중요도: 순서는 근접도가 정한다
            row[1] = i
        order, guard = ai.add_priority(e, ['D3', 'D2', 'D1'], rows)
        self.assertEqual(guard, {'touching': 2, 'separate': 1})
        self.assertEqual(order[-1], 'D3')                        # 닿지 않는 도로는 마지막
        self.assertEqual(set(order[:2]), {'D1', 'D2'})

    def test_add_guard_falls_back_when_no_geometry(self):
        import ai_agent as ai
        e = SimpleNamespace(grid=np.zeros((10, 10), np.uint8))
        rows = {i: [i, i, ['primary'], 2.0, 0, 0, 0, 1, 0, 1, 0] for i in ('D1', 'D2')}
        order, guard = ai.add_priority(e, ['D2', 'D1'], rows)
        self.assertEqual(guard, {'touching': 0, 'separate': 2})
        self.assertEqual(sorted(order), ['D1', 'D2'])


if __name__ == '__main__':
    unittest.main()
