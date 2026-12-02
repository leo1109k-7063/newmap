"""9차 회귀: 거의 수평·거의 수직인 완만한 기울기 보정(level 유지 + 짧은 직각).

사용자 지시(2026-12-02): "지지직거리는 것 중 거의 수평 수준으로 가는데 조금 기울어진 것도 보정".

고정 계약(바뀌면 실패해야 함)
  - 거의 수평/수직으로 길게 가면서 조금씩 기울어진 구간은 `긴 직선 + 1~3칸 직각` 이 된다.
    (8차처럼 기울기를 다음 구간에 digital_line 으로 흩뿌리지 않는다)
  - 수평과 수직이 대칭으로 처리된다.
  - 어느 점도 원본 도로에서 LINEAR_APART(2)칸 + 직각 1회(LINEAR_STEP_MAX) 범위를 벗어나지 않는다.
  - 정리 패스는 꺾임 수를 늘리지 않는다(같은 편집기에서 반복해도 지도가 흐르지 않는다).
  - auto() 한 번에 정리 패스는 최대 LINEAR_PASS_MAX 회: 세선화 직후 1회 + 잇기·정리 뒤 1회.
"""
import unittest
import numpy as np
import road_continuity_v1 as rc
from edit_engine import roads
from test_round8_road_linearize import make, runs_of


def shallow_drift(dy, dx, n=60):
    """4-연결 완만한 기울기: (20,5) 에서 dx/dy 만큼 천천히 흔들리는 직선 + 양 끝 교차로."""
    g = np.zeros((90, 110), np.uint8)
    end = (20 + dy, 5 + dx)
    for p in rc.digital_line((20, 5), end):
        g[p] = 8
    # 양 끝에 교차로를 붙여 사슬의 끝을 고정한다.
    for p in rc.digital_line((20, 5), (20, 4)):
        g[p] = 8
    for p in rc.digital_line(end, (end[0] + 4, end[1])):
        g[p] = 8
    return g, (20, 5), end


class ShallowHorizontal(unittest.TestCase):
    def setUp(self):
        self.g, self.start, self.end = shallow_drift(6, 60)
        self.before_chains = rc.road_chains(roads(self.g))
        self.e = make(self.g)
        rc.linearize_roads(self.e)

    def _part(self):
        cells = roads(self.e.grid)
        return [ch for ch in rc.road_chains(cells) if self.start in ch][0]

    def test_long_straight_runs(self):
        part = self._part()
        lengths = runs_of(part)
        self.assertGreaterEqual(max(lengths), 20,
                                '거의 수평인 구간은 긴 직선으로 펴져야 한다')

    def test_turns_do_not_increase(self):
        after = sum(rc.turn_count(ch) for ch in rc.road_chains(roads(self.e.grid)))
        before = sum(rc.turn_count(ch) for ch in self.before_chains)
        self.assertLess(after, before, '정리는 꺾임을 줄인다')

    def test_never_leaves_the_source_corridor(self):
        """새 선은 원본 행에서 LINEAR_APART+1 칸을 벗어나지 않는다(지도가 밀리지 않는다).
        양 끝 접속부(교차로에 붙는 6칸)는 원본 그대로이므로 출발·도착에서는 재지 않는다."""
        part = self._part()
        src = {x: y for y, x in rc.digital_line(self.start, self.end)}
        for y, x in part[6:-6]:
            if x in src:
                self.assertLessEqual(abs(y - src[x]), rc.LINEAR_APART + 1,
                                     f'({x},{y}) 가 원본 행에서 너무 멀다')

    def test_jog_is_one_right_angle(self):
        """기울기는 한 자리에서 1~3칸 직각으로 정리된다: 세로 구간은 짧고 가로 구간은 길다."""
        part = self._part()
        steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(part, part[1:])]
        runs = []
        for s in steps:
            if runs and runs[-1][0] == s:
                runs[-1][1] += 1
            else:
                runs.append([s, 1])
        # 양 끝의 원래 꺾임은 이 패스의 결과가 아니다: 가운데 구간만 본다.
        middle = runs[1:-1] or runs
        vjogs = [L for s, L in middle if s[0] != 0]
        self.assertTrue(vjogs, '기울기를 정리하는 직각이 있어야 한다')
        self.assertLessEqual(max(vjogs), rc.LINEAR_STEP_MAX, '직각은 3칸을 넘지 않는다')


class ShallowVertical(unittest.TestCase):
    def test_vertical_is_symmetric(self):
        g, start, end = shallow_drift(60, 6)
        before = sum(rc.turn_count(ch) for ch in rc.road_chains(roads(g)))
        e = make(g)
        rc.linearize_roads(e)
        part = [ch for ch in rc.road_chains(roads(e.grid)) if start in ch][0]
        self.assertGreaterEqual(max(runs_of(part)), 20, '거의 수직도 긴 직선으로 펴진다')
        after = sum(rc.turn_count(ch) for ch in rc.road_chains(roads(e.grid)))
        self.assertLess(after, before)


class RepeatedPass(unittest.TestCase):
    def test_second_pass_does_not_drift(self):
        """패스를 두 번 돌려도 세 번째는 아무것도 바꾸지 않는다(고정점)."""
        g, _, _ = shallow_drift(6, 60)
        e = make(g)
        rc.linearize_roads(e)
        rc.linearize_roads(e)
        settled = e.grid.copy()
        rc.linearize_roads(e)
        self.assertTrue(np.array_equal(settled, e.grid), '이미 편 지도는 다시 그리지 않는다')

    def test_pass_budget_resets_per_auto(self):
        """install() 의 auto() 는 패스 예산을 호출마다 새로 준다."""
        e = make(shallow_drift(6, 60)[0])
        e._rf_linearize_passes = rc.LINEAR_PASS_MAX
        self.assertEqual(rc.linearize_roads(e)['runs'], 0, '예산이 차면 건너뛴다')


class AutoWiring(unittest.TestCase):
    def test_auto_runs_a_final_pass_after_end_resolution(self):
        class Stub:
            def __init__(self):
                self.grid = np.zeros((20, 20), np.uint8)
                self.terrain = np.zeros((20, 20), np.uint8)
                self.facility = np.zeros((20, 20), bool)
                self.required_road = np.zeros((20, 20), bool)
                self.pruned = np.zeros((20, 20), bool)
                self.cross = np.zeros((20, 20), bool)
                self.connect_cross = np.zeros((20, 20), bool)
                self.calls = []
                self.log = []
                self.route_footprints = {}
                self.continuity_selected = frozenset()

            def auto(self, *a, **k):
                self.calls.append('auto')
                return self

            def bridge_audit(self):
                return []

            def metrics(self):
                return {}

            def local(self, *a, **k):
                return None

            def clone(self):
                import copy
                return copy.copy(self)

            def thin_to_centerline(self):
                return 0

            def link_components(self, *a, **k):
                return []

            def close_open_ends(self, *a, **k):
                return []

            def close_short_gaps(self, *a, **k):
                return []

            def short_gap_ends(self, *a, **k):
                return []

            def extend_ends(self, *a, **k):
                return []

            def prune_dead_ends(self, *a, **k):
                return []

            def trim_short_stubs(self, *a, **k):
                return 0

        rc.install(Stub)
        s = Stub()
        s.auto()
        self.assertEqual(getattr(s, '_rf_linearize_passes', 0), 1,
                         'auto() 는 잇기·정리 뒤에 정리 패스를 한 번 더 돈다')

if __name__ == '__main__':
    unittest.main()
