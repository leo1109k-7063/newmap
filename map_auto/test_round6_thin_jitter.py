"""6차 회귀: 1칸 지터 재연결은 **세선화 뒤에만** 근거로 쓴다.

고정 계약(바뀌면 실패해야 함)
  - 세선화 이전(auto() 초반 network_fix)에는 지터 정렬을 쓰지 않는다. 그 단계에서는 지도 래스터가
    아직 원자료와 같은 굵기·위치이므로 1칸 어긋남을 보정할 근거가 없다. 이전 동작은 중심선
    스켈레톤 자체를 바꾸어 교량 서안 앵커를 지웠다(5차 부산 x≈227~239, y=36).
  - 세선화가 실제로 돌면 편집기에 표시되고(`_rf_thinned`), 그 뒤로는 5차와 같은 지터 근거를 쓴다.
  - 지터를 켜도 2칸 어긋남·원자료 근거 없음은 여전히 잇지 않는다(검사 기준 완화 없음).
  - 정확 edge 근거는 세선화 전에도 그대로 쓴다(지터 게이트가 정상 연결을 막지 않는다).
"""
import unittest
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

    def draw(self, a, b, code=8):
        for p in rc.digital_line(a, b): self.grid[p] = code

    def source(self, a, b, name=None):
        self.continuity_source.add_path(rc.digital_line(a, b), name, name,
                                       ('ident:' + str(name)) if name else None, None)


def two_segments(gap=12):
    """row 20 에 12칸 틈을 둔 두 도로. 원자료 way 는 row 21(1칸 아래)을 지난다."""
    e = Fixture()
    e.draw((20, 0), (20, 19)); e.draw((20, 19 + gap + 1), (20, 60))
    e.source((21, 0), (21, 60))
    return e


class JitterOnlyAfterThinning(unittest.TestCase):
    def test_jitter_offsets_disabled_before_thinning(self):
        e = two_segments()
        self.assertEqual(rc.jitter_offsets(e), ())          # 세선화 전: 지터 근거 없음
        e._rf_thinned = True
        self.assertEqual(rc.jitter_offsets(e), rc.JITTER_OFFSETS)

    def test_one_cell_shift_does_not_join_before_thinning(self):
        """auto() 초반 network_fix 는 스켈레톤을 바꾸면 안 된다: 지터로 잇지 않는다."""
        e = two_segments()
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)
        out = rc.connect_components(e, 0)
        self.assertEqual(out, [])
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)
        self.assertFalse(e.grid[20, 20:31].any())            # 새로 칠한 칸 없음

    def test_one_cell_shift_joins_after_thinning(self):
        e = two_segments(); e._rf_thinned = True
        out = rc.connect_components(e, 0)
        self.assertTrue(out)
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 1)
        self.assertIn('source_graph_jitter', {z['kind'] for z in out})
        self.assertEqual(rc.audit(e)['unsupported_short_links'], 0)

    def test_exact_edges_still_join_before_thinning(self):
        """게이트는 지터만 막는다: 정확 edge 근거는 세선화 전에도 그대로 쓴다."""
        e = Fixture()
        e.draw((20, 0), (20, 19)); e.draw((20, 32), (20, 60))
        e.source((20, 0), (20, 60))                          # 원자료가 지도와 같은 row
        out = rc.connect_components(e, 0)
        self.assertTrue(out)
        self.assertEqual({z['kind'] for z in out}, {'source_graph'})
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 1)

    def test_two_cell_offset_is_not_evidence_after_thinning(self):
        e = two_segments(); e._rf_thinned = True
        e.continuity_source = rc.SourceGraph(e.grid.shape)
        e.source((22, 0), (22, 60))                          # 2칸 아래: 1칸 지터 범위 밖
        rc.connect_components(e, 0)
        self.assertEqual(rc.component_count(rc.roads(e.grid)), 2)
        self.assertFalse(e.grid[20, 20:31].any())


class ProposeJitterGate(unittest.TestCase):
    def _fixture(self):
        """끝 (20,19) 의 진행 방향은 동쪽이고, 원자료 way 는 1칸 위(row 19)를 지난다.
        맞은편 도로 (20,26)~(20,60) 이 6칸 앞에 있어 지터 근거로만 닿을 수 있다."""
        e = Fixture()
        e.draw((20, 0), (20, 19)); e.draw((20, 26), (20, 60))
        e.source((19, 0), (19, 60))
        return e

    def test_propose_uses_no_jitter_before_thinning(self):
        e = self._fixture()
        c = rc.propose(e, (20, 19), 0, 0)                    # 가상 연장 금지
        self.assertTrue(c is None or not c.cells or c.offset == (0, 0))

    def test_propose_uses_jitter_after_thinning(self):
        e = self._fixture(); e._rf_thinned = True
        c = rc.propose(e, (20, 19), 8, 0)
        self.assertIsNotNone(c)
        self.assertNotEqual(c.offset, (0, 0))
        self.assertTrue(rc.commit_extension(e, (20, 19), c))


class ThinMarksEditor(unittest.TestCase):
    def test_install_wrapper_marks_editor_after_thinning(self):
        """install() 이 감싼 thin_to_centerline 이 실제로 돈 뒤 표시를 남기는지(배선 고정)."""
        class Stub:
            def __init__(self): self.called = 0
            def auto(self, *a, **k): return self
            def metrics(self): return {}
            def local(self, *a, **k): return None
            def clone(self): import copy; return copy.copy(self)
            def thin_to_centerline(self): self.called += 1; return 1
            def link_components(self, *a, **k): return []
            def close_open_ends(self, *a, **k): return []
            def close_short_gaps(self, *a, **k): return []
            def short_gap_ends(self, *a, **k): return []
            def extend_ends(self, *a, **k): return []
            def prune_dead_ends(self, *a, **k): return []
            def trim_short_stubs(self, *a, **k): return 0
        rc.install(Stub)
        e = Stub()
        self.assertFalse(rc.jitter_offsets(e))               # 아직 세선화 전
        e.thin_to_centerline()
        self.assertEqual(e.called, 1)                        # 원래 구현이 그대로 돌았다
        self.assertTrue(e._rf_thinned)
        self.assertEqual(rc.jitter_offsets(e), rc.JITTER_OFFSETS)


if __name__ == '__main__':
    unittest.main()
