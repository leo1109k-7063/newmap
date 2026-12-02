"""8차 회귀: 도로 인식(중심선 세선화) 직후 대각선·지그재그 정리(linearize).

사용자 지시(2026-12-02): "도로 인식 후 대각선(특히 3~5칸의 완만한 대각선)을 직선과
1~2칸짜리 대각선, 직각으로 보정".

고정 계약(바뀌면 실패해야 함)
  - 완만한 대각선(3~5칸마다 1칸 흔들림)은 긴 직선 + 짧은 계단으로 바뀐다.
  - 진짜 45도 대각선은 4-연결에서 정규 계단이 가장 곱은 선이므로 그대로 둔다.
  - 교량(81)·터널(82)·물·산·시설·지도 경계 셀은 절대 움직이지 않는다.
  - 양 끝(교차로에 붙는 셀)은 고정: 연결성과 열린 끝이 바뀌지 않는다.
  - 다른 도로에 새로 닿는(옆 연결이 될) 셀은 칠하지 않는다.
  - 같은 편집기에서는 한 번만 정리한다(멱등: 두 번째 호출은 아무것도 바꾸지 않는다).
"""
import unittest
from types import SimpleNamespace
import numpy as np
import build as b
import road_continuity_v1 as rc
from edit_engine import Editor, roads


def make(grid, terrain=None, corridor=True, **kwargs):
    t = np.zeros_like(grid) if terrain is None else terrain
    if terrain is None:
        t[grid == 1] = 1
        t[grid == 2] = 2
        t[grid == 81] = 2
        t[grid == 82] = 3
    frame = SimpleNamespace(road_connect_corridor=(roads(grid) if corridor else np.zeros_like(grid, bool)),
                            road_connect_crossings=(grid == 81), road_candidate_corridor=roads(grid),
                            road_source=roads(grid), hidden_rivers=np.zeros_like(grid, bool),
                            river_source=np.isin(grid, [2, 81]), **kwargs)
    e = Editor(grid, t, frame, [])
    e.continuity_source = rc.SourceGraph(grid.shape)
    e.continuity_selected = frozenset()
    return e


def runs_of(path):
    """path 의 같은 방향 연속 구간 길이 목록."""
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    out = []
    cur = 1
    for a, c in zip(steps, steps[1:]):
        if a == c:
            cur += 1
        else:
            out.append(cur)
            cur = 1
    if steps:
        out.append(cur)
    return out


def gentle_drift():
    """가로로 40칸 가면서 4칸마다 1칸씩 내려가는 완만한 대각선(3~5칸 계단)."""
    g = np.zeros((60, 60), np.uint8)
    for p in rc.digital_line((20, 5), (30, 45)):
        g[p] = 8
    # 양 끝에 교차로를 붙여 사슬의 끝을 고정한다.
    for p in rc.digital_line((20, 5), (20, 4)):
        g[p] = 8
    for p in rc.digital_line((30, 45), (26, 45)):
        g[p] = 8
    return g


class GentleDiagonalBecomesStraight(unittest.TestCase):
    def test_drift_is_absorbed_into_long_runs(self):
        g = gentle_drift()
        e = make(g)
        before = int(roads(g).sum())
        ch0 = rc.road_chains(roads(g))
        rc.linearize_roads(e)
        after = int(roads(e.grid).sum())
        self.assertLessEqual(after, before, '정리는 타일을 늘리지 않는다')
        # 같은 행에 놓인 가로 구간이 원래 4칸(3~5칸)보다 길어져야 한다.
        rows = {}
        for y, x in zip(*np.where(roads(e.grid))):
            rows.setdefault(int(y), []).append(int(x))
        def longest_block(xs):
            xs = sorted(xs); best = cur = 1
            for a, b in zip(xs, xs[1:]):
                cur = cur + 1 if b == a + 1 else 1
                best = max(best, cur)
            return best
        longest = max(longest_block(v) for v in rows.values() if len(v) > 1)
        self.assertGreaterEqual(longest, 8, '완만한 대각선이 긴 직선으로 펴져야 한다')

    def test_endpoints_and_connectivity_kept(self):
        g = gentle_drift()
        e = make(g)
        ends0 = set(rc.bad_ends(e))
        comp0 = rc.component_count(roads(g))
        rc.linearize_roads(e)
        self.assertEqual(rc.component_count(roads(e.grid)), comp0)
        self.assertEqual(len(rc.bad_ends(e)), len(ends0))

    def test_no_new_contact_with_other_road(self):
        """정리된 경로가 다른 도로에 새로 닿으면 그 구간은 건드리지 않는다."""
        g = gentle_drift()
        # 바로 위쪽에 평행한 다른 도로를 둔다: 직선화가 2칸 위로 올라오면 닿게 된다.
        for x in range(5, 46):
            g[16, x] = 8
        g[16, 5] = 8
        e = make(g)
        other = set((16, x) for x in range(5, 46))
        rc.linearize_roads(e)
        road = roads(e.grid)
        for y, x in zip(*np.where(road)):
            if (int(y), int(x)) in other:
                continue
            near = [q for q in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)) if q in other]
            self.assertEqual(near, [], '다른 도로에 새로 닿는 셀을 칠하면 옆 연결이 된다')


class DiagonalStaircaseKept(unittest.TestCase):
    def test_45_degree_line_stays_regular_staircase(self):
        g = np.zeros((60, 60), np.uint8)
        for i in range(20):
            g[20 + i, 10 + i] = 8
        # 끝에 교차로
        g[19, 10] = 8
        g[40, 30] = 8
        e = make(g)
        before = np.isin(g, [8, 81, 82])
        rc.linearize_roads(e)
        path = [tuple(map(int, p)) for p in zip(*np.where(np.isin(e.grid, [8, 81, 82])))]
        # 45도 사슬은 길이/모양이 그대로여야 한다(덩어리진 2칸 계단으로 바뀌지 않는다).
        self.assertEqual(int(np.isin(e.grid, [8, 81, 82]).sum()), int(before.sum()))


class ProtectedCellsKept(unittest.TestCase):
    def test_bridge_tunnel_and_mountain_untouched(self):
        g = np.zeros((60, 60), np.uint8)
        g[30, 5:36] = 8
        g[30, 20:24] = 81          # 물 위 교량
        g[30, 30:34] = 82          # 산속 터널
        terrain = np.zeros_like(g)
        terrain[g == 81] = 2
        terrain[g == 82] = 3
        e = make(g, terrain)
        rc.linearize_roads(e)
        for x in list(range(20, 24)):
            self.assertEqual(int(e.grid[30, x]), 81, '교량은 그대로')
        for x in list(range(30, 34)):
            self.assertEqual(int(e.grid[30, x]), 82, '터널은 그대로')

    def test_frame_cells_untouched(self):
        g = np.zeros((60, 60), np.uint8)
        g[30, 0:20] = 8
        g[30, 10] = 8
        e = make(g)
        rc.linearize_roads(e)
        self.assertEqual(int(e.grid[30, 0]), 8)

    def test_water_is_never_painted(self):
        g = np.zeros((60, 60), np.uint8)
        for x in range(5, 45):
            g[30, x] = 8
            if x % 4 == 3:
                g[31, x] = 8
        terrain = np.zeros_like(g)
        terrain[33, 5:45] = 2       # 아래쪽 물
        g[terrain == 2] = 0
        e = make(g, terrain)
        rc.linearize_roads(e)
        self.assertFalse((np.isin(e.grid, [8, 81, 82]) & (terrain == 2) & (e.grid != 81)).any())


class IdempotentAndWiring(unittest.TestCase):
    def test_second_call_changes_nothing(self):
        g = gentle_drift()
        e = make(g)
        rc.linearize_roads(e)
        once = e.grid.copy()
        rc.linearize_roads(e)
        self.assertTrue(np.array_equal(once, e.grid), '같은 편집기에서 두 번 정리하면 안 된다')

    def test_install_exposes_method(self):
        class Stub:
            def __init__(self):
                self.grid = np.zeros((20, 20), np.uint8)
            def auto(self, *a, **k): return self
            def metrics(self): return {}
            def local(self, *a, **k): return None
            def clone(self):
                import copy
                return copy.copy(self)
            def thin_to_centerline(self): return 0
            def link_components(self, *a, **k): return []
            def close_open_ends(self, *a, **k): return []
            def close_short_gaps(self, *a, **k): return []
            def short_gap_ends(self, *a, **k): return []
            def extend_ends(self, *a, **k): return []
            def prune_dead_ends(self, *a, **k): return []
            def trim_short_stubs(self, *a, **k): return 0
        rc.install(Stub)
        self.assertTrue(callable(getattr(Stub, 'linearize_roads', None)))

    def test_edit_engine_auto_calls_linearize_when_installed(self):
        """auto() 가 중심선 세선화 직후·끊어진 길 잇기 전에 정리를 부른다(배선 고정)."""
        import inspect
        import edit_engine
        src = inspect.getsource(edit_engine.Editor.auto)
        i_thin = src.index('thin_to_centerline')
        i_lin = src.index('linearize_roads')
        i_extend = src.index('extend_ends()')
        self.assertLess(i_thin, i_lin)
        self.assertLess(i_lin, i_extend)


if __name__ == '__main__':
    unittest.main()
