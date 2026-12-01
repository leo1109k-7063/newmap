"""4차 라운드 회귀: 계획 명령이 아무것도 바꾸지 않았을 때 run_v2 가 auto() 를 다시 돌려
지도를 바꾸고 '개선'으로 수락하지 않는지 확인한다.

배경(4차 실측): auto() 는 멱등이 아니다(부산 9km 실측 auto#1 vs auto#2 4,442타일 변화).
그래서 이미 계획에서 빠진 도로를 drop 하는 no-op 명령이 후보 지도를 수천 타일 바꾼 뒤
'changed' 로 수락됐다. run_v2 는 계획도 로컬 명령도 바뀌지 않으면 후보를 재실행하지 않고
'unchanged or repeated tile state' 로 거부한다(프롬프트의 "변화 없는 명령 반복 금지" 규칙 집행).
"""
import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from shapely.geometry import LineString
import build as b
import run_v2 as v


def base(): return np.zeros((500, 500), np.uint8)


class NoOpCommandGuardTests(unittest.TestCase):
    def test_noop_plan_command_is_rejected_without_second_auto(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d); folder = out / 'GUARD-ai'; folder.mkdir()
            f = b.Frame(37.5, 126.9, 25.0); f.v2 = True; f.relocatable_facilities = {}
            fields = ['id', 'name', 'classes', 'length_km', 'bank_area_tiles', 'known_width_m', 'bbox_tiles',
                      'source_segments', 'bridge_segments', 'covered_segments', 'tunnel_segments']
            row = ['D1', 'main', ['primary'], 25.0, 0, 20, [0, 100, 499, 100], 1, 0, 0, 0]
            ctx = {'city': {'code': 'GUARD'}, 'km': 25.0, 'catalog': {'road': [row], 'river': []},
                   'center_policy': {}, 'sources': []}
            plan = {'roads': [{'id': 'D1', 'width': 1}], 'rivers': [], 'airports': []}
            center = {'omitted': [], 'accepted_landmarks': [], 'accepted_facilities': [],
                      'original_center': [37.5, 126.9], 'final_center': [37.5, 126.9], 'shift_km': 0,
                      'main_river_guards': []}
            g = base(); g[100, 0:500] = 8
            source = g == 8
            road = {'type': 'way', 'id': 1, 'tags': {'highway': 'primary', '_ai_width': 1},
                    'geometry': [], 'g': LineString([(0, 100), (499, 100)])}
            groups = {'D1': {'kind': 'road', 'name': 'main', 'elements': [(road, False)],
                             'geoms': [(road['g'], False)], 'classes': {'primary'}, 'length_km': 25.0}}

            def fake_build(frame, *a):
                frame.road_source = source; frame.road_candidate_corridor = source
                frame.facility_unresolved = []; frame.airport_details = []; frame.facility_relocations = []
                frame.network_stats = {'roads': {}, 'rivers': {}}
                return g.copy(), [], 0, [], [], base()

            raw = v.ai.png(base())
            prep = (f, center, {}, groups, [], np.zeros((500, 500), np.float32), raw, ctx, plan, None, folder)
            noop = {'approved': False, 'quality': 50, 'issues': ['density'], 'actions': [{'op': 'select', 'field': 'roads', 'id': 'D1'}]}
            review = {'approved': True, 'quality': 90, 'issues': [], 'actions': []}
            audit = {'approved': True, 'quality': 90, 'issues': []}
            with patch.object(v, 'prepare_city', return_value=prep), \
                 patch.object(v.b, 'build', side_effect=fake_build), \
                 patch.object(v.b, 'geom', side_effect=lambda e, frame: e['g'] if 'g' in e else e['geometry']), \
                 patch.object(v.ai, 'call', side_effect=[noop, review, audit]):
                self.assertTrue(v.run_city({'code': 'GUARD', 'name': 'Guard'}, out, 1))
            hist = json.loads((folder / 'history.json').read_text())
            tr = hist[0]['transaction']
            self.assertFalse(tr['accepted'])
            self.assertEqual(tr['reason'], 'unchanged or repeated tile state')
            self.assertEqual(tr['changed_tiles'], 0)
            data = json.loads((out / 'GUARD.json').read_text())
            self.assertEqual(data['status'], 'AI_APPROVED')
            self.assertEqual(data['round'], 1)


if __name__ == '__main__':
    unittest.main()
