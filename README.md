# MAP AUTO 2.0

도시 조사 → Gemini 초안 계획 → GIS 타일 생성 → 알고리즘 보정 → AI 검수 → AI/알고리즘 수정 → 반복 → 별도 최종 검수. 기존 PBF/DEM·검색·모델 자동 전환 모듈을 유지하고, 2.0 실행기는 `map_auto/run_v2.py`입니다. 기존 `ai_agent.py`의 CLI는 1.x 호환용이며 새 워크플로는 이를 직접 실행하지 않습니다.

## 설치 (기존 mapauto 저장소)

1. 현재 main을 백업(브랜치 또는 ZIP)합니다. 이 압축을 풀어 내용 전체를 저장소 루트에 복사하고 덮어씁니다. `.github/workflows/auto-maps.yml`도 반드시 덮어씁니다. GitHub Desktop을 권장합니다. 기존 `GEMINI_API_KEY` Actions Secret은 유지됩니다. 새 저장소라면 Settings → Secrets and variables → Actions → New repository secret에서 키를 등록합니다. 키는 소스/페이지/채팅에 넣지 않습니다.
2. Settings → Pages → Build and deployment → Source를 **GitHub Actions**로 선택합니다. Settings → Actions → General에서 조직/저장소 정책상 Actions의 저장소 쓰기 권한과 Pages 배포가 허용되어야 합니다. 결과 보존용 `mapauto-pages` 브랜치는 실행 시 생성됩니다. 이 브랜치를 보호 규칙으로 쓰기 금지하지 마세요. 공개 Pages에는 결과 HTML, PNG, 공개용 요약과 OSM 참조 이미지가 표시됩니다. 원시 로그, API 키, 검색 원문은 공개 사이트에 복사하지 않습니다. 공개 사이트가 원하지 않는다면 이 배포 설정을 사용하지 마세요.
3. Actions → **MAP AUTO 2.0** → Run workflow → main 선택. 페이지부터 확인하려면 `publish_only` 체크 후 실행합니다. 이후 체크를 해제하고 `codes=SEO`, `limit=1`, `rounds=10`, `model=gemini-3.8-flash`로 테스트합니다. 지도 축척은 25km 고정이라 입력란을 제거했습니다. `rounds`는 초기 검수 이후 허용하는 수정 횟수입니다. 최대 10, 처음 검수와 마지막 별도 검수는 별도입니다. 코드를 공백으로 구분하여 입력하면 지정 순서대로 도시를 제작합니다. 빈 codes는 전체 도시 목록의 순서입니다. limit 기본 1, 최대 100입니다. 최초 불합격/오류 도시에서 중단합니다.
4. 완료/실패 결과: Actions → 실행 → Artifacts → `city-map-drafts`. Pages는 기존 주소 `https://leo1109k-7063.github.io/mapauto/` (저장소 이름이 다르면 그 주소). 페이지의 제작 버튼은 안전하게 GitHub Actions 실행 화면으로 이동합니다. 로그인/실행은 GitHub에서 합니다. 브라우저에 PAT/API 키를 저장하지 않습니다.
5. GitHub 알림: https://github.com/settings/notifications 의 System → Actions에서 이메일/웹 알림을 켜고 실패만 알리는 옵션을 해제합니다. 본인이 실행한 작업의 종료 알림을 받습니다. 선택 사항: Discord 웹훅 URL을 Secret `DISCORD_WEBHOOK_URL`에 등록하면 제작 및 배포 성공/실패 메시지를 추가로 전송합니다. 웹훅 오류는 제작 상태를 바꾸지 않습니다. Github 계정 설정/Secret 등록은 ZIP만으로 변경되지 않습니다.

## 제작 명세 (2.0 기준, 이전 문서와 충돌하면 우선)

- 500×500, 게임 타일 32×32px, 25×25km 고정(50m/칸). 북쪽 위. 평지·바다·강·산·항구·부두·공항·도로·교량·터널. 시청 및 건물 보류.
- 중심은 도시 대표 좌표. 조사 근거가 있는 필수 유명 지역 포함 목적으로만 원래 중심에서 직선 5km 이내 이동. 공항/항구는 중심 이동 사유가 아님. 필수 유명 지역 보존. 주요 강 횡단 금지.
- 중요하고 주변 중요도가 낮은 교외 시설은 실제 위치에서 7km 이내 이동 가능. 강 반대편 금지. 실제 시설이 없으면 생성 금지. 동일 행정구역 우선 판단은 검색 자료에 의존하며 행정구역 경계 전체를 강제하는 것은 아직 아님. 공항 전체 40×16 또는 16×40, 맵 모든 경계로부터 최소 5칸 여유. 항구·부두 상하좌우 접촉, 항구 육지 접촉, 부두 바다 접촉, 4×2/2×4 터미널 공간. 공항과 항구는 도로망에 연결.
- 강은 실제 주요 수면 유지, 지류 좁게, 마이너 하천 생략. 실제 독립 수계는 분리 허용. 동일 수계는 연결. 복개천은 보이지 않는 논리 연결, 일반 도로 8. 하천 따라가는 고가/하천변 도로는 육지 쪽 보정, 실제 횡단 구간만 81. 산과 도로 겹침만 82. 일반 도로 및 터널 모두 도로망 구성. 81은 강의 논리 연결에도 포함.
- 도로명 단위 전체 구간 선택/삭제, 양방향 차로/나들목 단순화, 잔가지 제거, 하나의 상하좌우 연결망. 실제 도로 경로 우선. 짧은 가상 연결은 이번 구현에서 한 연결당 원자료 밖 최대 8칸(400m), 실제 경로 포함 최대 80칸 탐색(시설 연결은 120칸). 실제 교량/산악도로 근거 없는 강/산 통과 불가. 도로 원자료 완전성은 근접도 8칸 기준으로 추가 검사. 독립 수계는 원자료 래스터 연결을 근사하여 판단하므로 실제 수문학적 판정과 차이가 날 수 있음.
- 막다른 끝 마무리: 연결망이 1개여도 도로가 진행 방향의 가까운 도로 앞에서 끊겨 보이지 않도록, 끝점에서 실제 OSM 도로(램프·이름 있는 좁은 도로 포함)만 따라가 16칸 이내의 다른 표시 도로에 자동 연장한다. 6칸을 넘는 연결은 끊긴 도로의 방향을 유지할 때만 허용하고, 맵 경계 출입구·강·시설 앞은 열린 채로 둔다. 대각선으로만 닿은 도로는 한 칸을 채워 4방향 통행이 되게 하되 하천은 임의로 잇지 않고 산길(82)은 지형 등급을 유지한다.`metrics.open_road_ends`에 남은 열린 끝 수를 기록한다.
- AI 검수 10회까지 수정. 필수 검증에 실패하면 AI가 승인하더라도 승인하지 않음. 최종 별도 AI 검수 필요. AI 비교에서 품질이 나빠지거나 필수 검증이 악화되면 롤백. 반복 상태 또는 잘못된 명령도 한 번의 수정 시도로 기록. 실패 시 가장 나은 검토본 저장, 다음 도시 진행 중단.

| 코드 | 지형 | 색 |
|---|---|---|
| 0 | 평지 | #4CAF50 |
| 1 | 바다 | #1A237E |
| 2 | 강 | #00BCD4 |
| 3 | 산 | #1B5E20 |
| 5 | 항구 | #BDBDBD |
| 51 (표기 5-1) | 부두 | #795548 |
| 6 | 공항 | #424242 |
| 8 | 도로 | #FFFF00 |
| 81 | 실제 강 횡단 도로 | #B8860B |
| 82 | 산과 도로 중첩 | #FFA500 |

## 실제 편집 명령

`edit_engine.py`는 상태를 보존하는 편집 엔진입니다. AI는 JSON만 반환하며 임의 코드 실행 권한이 없습니다. `connect_roads`, `connect_rivers`, `facility_access`는 알고리즘 호출입니다. `draw_road`, `draw_river`는 근거 내 좌표 선 편집, `trim_spur`는 원자료에 없는 8칸 이하 잔가지 제거, `move_airport`는 기존 공항의 규격·근거·거리·강·경계 검사를 통과한 배치 변경입니다. `select`, `drop`, `width`는 도로명/하천 ID 전체를 바꾸므로 원자료로 재구성하고 가능한 기존 직접 편집을 재적용합니다. 항구 위치는 기존 근거 기반 알고리즘에 맡기며, AI 임의 항구 픽셀 편집은 허용하지 않습니다. 지형 무제한 채우기나 실행 코드 수정은 지원하지 않습니다.

## 2.2.0 — 고정 밀도 · 양안 교량 · 한 줄 중심선 · 단순 교차

서울 승인본(2.1.0)에서 확인된 네 가지 규칙 위반을 실행마다 같은 방식으로 막는다. 서울 전용 코드는 없고 모든 도시에 같은 상수와 규칙이 적용된다.

- **고정 밀도**: `road_policy.ROAD_FRACTION_TARGET=0.040`, `ROAD_FRACTION_TOL=0.0025` → 도로(8·81·82)가 500×500의 **3.75~4.25%**(9,375~10,625칸)를 차지한다. AI는 어떤 도로명이 중요한지만 고르고, `ai_agent.lock_road_density()`가 이름 있는 도로 단위로 결정론적으로 줄이거나(`road_priority`: 실제 교량·터널 → 도로 등급 → 길이) 실제 원자료 도로를 더해 밴드에 맞춘다. 상한을 넘은 채로는 `metrics.errors`에 들어가 승인되지 않는다. 실행마다 선택 수가 달라도 최종 밀도는 같다.
- **교량 양안 연결**: `Editor.bridge_audit()`가 81 구간마다 양쪽 강변 도로 접촉을 검사한다(접촉이 한쪽에만 모이면 미연결). `Editor.fix_bridges()`는 ① 끊긴 끝 방향으로 물을 건너 반대편 육지와 도로까지 81로 마저 잇고, ② 반대편에 도로가 없어 이을 수 없으면 그 돌출 교량을 지워 강으로 되돌린다. `metrics.bridges.half_connected>0`은 **필수 오류**다.
- **짧은 단절 해소**: `Editor.short_gap_ends(6)`가 "6칸 이내 육지로 이어질 수 있는데 끊긴 끝"을 세고 `close_short_gaps()`가 최대 6칸(전체 예산 2%)만 직선에 가깝게 잇는다. 물·산·시설을 사이에 둔 끝과 맵 경계는 그대로 둔다. 병합으로 생긴 1~3칸 잔가지는 `trim_short_stubs()`가 정리한다.
- **한 줄 중심선**: `Editor.thin_to_centerline()`이 도로 덩어리와 1~3칸 간격 평행 차로를 1칸 중심선으로 접는다(`skimage.skeletonize`, 교량 81·산길 82는 지형 등급 유지). 포개진 사다리형 고리는 `merge_loop_ladders()`가 한쪽 차로만 남긴다.
- **나들목 → 단순 교차**: `Editor.simplify_loops()`가 40칸 이하로 둘러싸인 작은 고리를 찾아, 고리를 가로지르는 도로만 남기고 나머지 고리 칸을 지운다(반대편 진입이 없는 고리는 통째로 제거). 큰 블록은 대상이 아니다.
- 새 편집 명령: `short_gaps`, `merge_lanes`, `simplify_loops`, `fix_bridges`.
- 검증: `cd map_auto && python -m unittest discover -v` (107개, 1개 건너뜀). Actions 실행 46375727253(`codes=SEO`)으로 **SEO 2.2.0 `AI_APPROVED`** — 밀도 4.131%(밴드 3.75~4.25), 양안 미연결 교량 0/79구간, 짧은 육지 단절 0, 평행 중복 차로 76칸, 작은 고리 11개, 도로 연결망 1개, 오류 0건. 같은 검사기로 잰 2.1.0 승인본은 5.854% / 2/22구간 / 6곳 / 190칸 / 34개였다. 실물 2.1.0 그리드에 보수 단계만 적용한 확인도 밀도 3.771%, 교량 0, 단절 0으로 같다.

## 결과와 실패 처리

- `generated_maps/CODE.html`, `.png`, `.json`: 승인본 또는 최선 검토본. JSON `status` 확인 (`AI_APPROVED`, `REVIEW_REQUIRED`, `REVIEW_PENDING`). 게임에 적용하기 전 승인 여부 확인.
- `CODE-ai/initial.png`, `draft-XX.png`, `reference.png`: 초기 지도, 보정 후 수정 단계, 동일 OSM 원자료 시각화. 참조 지도는 독립 위성사진이 아닙니다. `history.json`에는 AI 검수, 명령, 후보 변경 타일 수, 채택/롤백 이유, 최종 검수 기록이 있습니다. `candidate.json/png`는 마지막 채택 후보 체크포인트입니다. `CODE.error.json`에는 API/프로그램 오류가 기록됩니다.
- `run-status.json`: 작업 단계 및 시각. 상세 중간 현황은 Actions 로그. Pages는 공개 Actions API 상태를 60초마다 조회하고, 상세 지도는 실행 종료 후 배포합니다. API 상태가 비공개/제한되면 표시 불가라고 안내합니다. 이전 승인본은 별도 보존합니다. 하드 오류가 있는 초안도 검토용으로 저장하고 절대 승인 상태로 표시하지 않습니다.
- 340분 Actions 실행 제한, GitHub/API 사용량·요금 제한, PBF 2GiB 제한. 실행 강제 종료/취소 시 마지막 체크포인트 업로드가 보장되지는 않습니다. 많은 도시를 한 번에 실행하기 전에 1개씩 확인하세요. 무료 API는 사용량 한도에 걸릴 수 있습니다. 위 모델명은 기존 저장소에서 실제 실행했던 설정을 계승했으며 이 환경에서 실 API 재검증하지 않았습니다. `GEMINI_FALLBACK_MODELS` 저장소 Variable에 쉼표 구분 모델 ID를 지정할 수 있습니다. `PBF_URL`도 필요 시 지정 가능합니다.

## 도시 목록

첨부 원본 저장소의 `ctlist.html`은 Excel 프레임 HTML이고 실제 sheet 파일이 없었습니다. 기존의 `build.load_cities()`는 이 경우 원래 mapaditer 저장소의 정상 도시 목록을 HTTPS로 불러오는 방식입니다. 이번 작업 환경에서는 원격 목록을 다운로드할 수 없어 해당 방식 그대로 보존했습니다. 원격 의존성을 없애려면 실제 citiesData가 들어간 ctlist.html로 교체하거나 `cities.json`(배열: code/name/country, 선택 lat/lon)을 루트에 두세요. 아래 로컬 명령의 `--cities`로 지정 가능하며 워크플로는 `cities.json`이 있으면 우선 사용합니다. `map_auto/cities.example.json`은 형식 예시일 뿐 전체 목록이 아닙니다.

## 로컬 실행 및 테스트

Python 3.12, osmium-tool 설치 필요. `pip install -r map_auto/requirements.txt` 후:

```bash
python -m unittest discover -s map_auto -v
python map_auto/test_build.py
# GEMINI_API_KEY 환경변수를 안전하게 설정한 후
python map_auto/run_v2.py --codes SEO --limit 1 --rounds 10
# 페이지 파일 미리 만들기
python map_auto/publish_site.py --target preview
python -m http.server 8000 --directory preview
```

2.0 제작 시점: 단위 테스트 74개 중 73 통과, 선택 테스트 1 생략; 가상 맵 HTML 저장 검사 통과. 모의 AI 검수로 직접 수정과 롤백 후 승인까지 테스트. 실제 Gemini·Geofabrik 호출 및 GitHub Pages 배포는 계정과 네트워크가 필요해 여기서 검증하지 못했습니다. 기존 외부 게임 엔진/에디터에서 51/81/82 해석을 지원하는지도 확인 필요합니다.

지도 원자료: OpenStreetMap contributors(ODbL), AWS Terrain Tiles 및 원 고도 자료 제공자, Wikipedia contributors. 배포 시 출처 표시와 해당 데이터 라이선스 의무를 확인하세요. 기존 1.x 관련 문서와 테스트는 회귀검사용으로 함께 포함합니다.
