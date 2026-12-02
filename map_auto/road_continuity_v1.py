"""MAP AUTO first collaboration patch: route-first road continuity.

All internal points are (y,x). Raw projected OSM paths become directed-edge
bitmaps (undirected edges stored both ways). A corridor's proximity is NOT
proof of a transverse road edge. No remote code or new dependencies.
"""
from collections import deque
from dataclasses import dataclass
import copy, math
import numpy as np
from scipy import ndimage as nd

POLICY_VERSION = 'route-first-2.0'
DIRS = ((-1,0),(0,1),(1,0),(0,-1))
CROSS = nd.generate_binary_structure(2,1)
ROAD = (8,81,82)
ANGLE = 30.0
WINDOW = 20
MIN_HEADING = 4
MAX_VIRTUAL = 8
MAX_SOURCE = 96
MAX_RUNG = 8
LEG = 8
# 문제 B: 같은 이름 본선 보정. 계획(selected)에 빠진 실제 구간은 타일로 때우지 않고
# 원자료 way 의 순서 있는 셀에 근거해 잇는다. 상한·근거 없이는 아무것도 더하지 않는다.
MAX_NAMEFIX = 96        # 한 번의 보정으로 새로 칠할 수 있는 최대 타일
CROSS_RADIUS = 1        # 수역 횡단 근거(교량/횡단 셀)를 인정하는 탐색 반경(타일)
NAME_TOLERANCE = 1      # 지도 래스터화와 원자료 래스터화의 측정된 1칸 지터
MIN_NAME_RUN = 2        # 계획 밖 구간으로 인정하는 최소 실제 구간(타일)
# 5차: 세선화 뒤 재연결. thin_to_centerline 이 중심선을 1칸 옮기면 원자료 edge 와 지도 도로가
# 1칸 어긋나 exact edge BFS(has_path)가 막힌다. 한 번의 평행이동(±1칸)으로 정렬되는 실제
# way edge 열만 근거로 인정한다 — 검출기 follows(tolerance=1)와 같은 기준이고, 근거 없는
# 옆 연결은 여전히 만들 수 없다(원자료에 edge 가 없으면 정렬해도 없다).
JITTER_STEPS = 32       # 1칸 지터 정렬로 잇는 경로의 최대 길이(짧은 틈·터널 입구 중심)
JITTER_OFFSETS = tuple((dy, dx) for dy in (0, 1, -1) for dx in (0, 1, -1) if (dy, dx) != (0, 0))
# 6차: 지터 근거는 **세선화 뒤에만** 쓴다. 1칸 어긋남은 지도 중심선이 세선화되면서 생기는
# 현상이므로(build.line_mask 래스터 → thin_to_centerline), 세선화 이전 원자료 래스터에는
# 적용할 근거가 없다. 이전(5차)에는 auto() 초반 network_fix 에서도 지터가 발동해 중심선
# 스켈레톤 자체를 바꾸었고, 부산 x≈227~239,y=36 물 건너 교량의 서안 앵커(터널 y=36
# x=225~226)가 세선화에서 지워져 fix_bridges 가 반쪽 교량을 제거했다. 지터를 세선화 뒤로
# 한정하면 스켈레톤은 4차와 같게 형성되고, 세선화로 생긴 1칸 어긋남은 그대로 근거로 쓴다.
JITTER_AFTER_THIN_ONLY = True
LINK_CLASSES = frozenset({'motorway_link','trunk_link','primary_link','secondary_link','tertiary_link','service'})
# Only straight dry-land abstractions may use unrecorded edges. Actual roads
# can curve; source-backed paths require a sequence of edges, not a union mask.
DRIVABLE = {'motorway','trunk','primary','secondary','tertiary','unclassified',
            'residential','living_street','service','motorway_link','trunk_link',
            'primary_link','secondary_link','tertiary_link'}
MAIN_CLASSES = frozenset(DRIVABLE)-LINK_CLASSES
PROMPT = '''Route continuity is a HARD condition, not a density trick. Preserve each chosen named road's full main alignment and its natural heading. Follow a real source edge path first. Never join an end sideways to a nearby parallel road merely to hide a dead end. A short invented extension is at most 8 new dry-land tiles, forward within 30 degrees of the last 10–20 tiles (quantized staircase permitted); no invented crossing or tunnel. A genuine mapped curve or junction may be retained. No deletion of a selected main route just to pass endpoint checks. If blocked, select an entire actual connecting named road, restore its real path or leave REVIEW_REQUIRED. The fixed density band is not permission to invent roads. road_continuity contains exact offending coordinates and counts. Do not use draw_road to bypass the constrained route repair. road_continuity.plan_corrections lists same-name main-line segments that were already restored from real way edges outside the selected plan (with that road's total length and the density delta); keep those roads selected instead of dropping them.'''


def roads(g): return np.isin(g, ROAD)

def shifted(arr, off):
    """평행이동 사본: out[p] = arr[p-off]. 방향 비트는 평행이동으로 바뀌지 않는다.
    지도 래스터와 원자료 래스터의 1칸 어긋남을 '하나의 일정한 이동'으로만 보정하기 위한 것이라,
    경로 일부만 옮겨 원자료에 없는 연결을 만들 수 없다."""
    dy, dx = int(off[0]), int(off[1])
    if not dy and not dx: return arr
    H, W = arr.shape
    out = np.zeros_like(arr)
    out[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = \
        arr[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
    return out
def inmap(p, shape): return 0 <= p[0] < shape[0] and 0 <= p[1] < shape[1]
def border(p, shape): return p[0] in (0,shape[0]-1) or p[1] in (0,shape[1]-1)
def neighbors(p, shape):
    for k,(dy,dx) in enumerate(DIRS):
        q=(p[0]+dy,p[1]+dx)
        if inmap(q,shape): yield k,q

def ptxy(p): return [int(p[1]),int(p[0])]
def unit(v):
    v=np.asarray(v,dtype=float); n=np.linalg.norm(v)
    return v/n if n>1e-9 else None

def direction(a,b): return unit(np.subtract(b,a))
def dot(a,b): return -1.0 if a is None or b is None else float(np.dot(a,b))
def degrees(r): return nd.convolve(r.astype(np.uint8),CROSS.astype(np.uint8),mode='constant')-r

def digital_line(a,b):
    """4-connected center-to-center staircase, no disconnected diagonals.
    Canonical orientation gives identical edges when reversed."""
    if a>b: return digital_line(b,a)[::-1]
    y,x=a; dy=b[0]-y; dx=b[1]-x; ny,nx=abs(dy),abs(dx)
    sy=1 if dy>=0 else -1; sx=1 if dx>=0 else -1
    iy=ix=0; out=[a]
    while iy<ny or ix<nx:
        if ix==nx or (iy<ny and (iy+.5)*nx <= (ix+.5)*ny):
            y+=sy; iy+=1
        else: x+=sx; ix+=1
        out.append((y,x))
    return out

class SourceGraph:
    """Raster edge evidence built from ordered raw OSM way geometry.
    `named` keys are the existing catalog IDs. Graph is immutable after build.
    Coincident raster nodes do not prove a real grade-separated intersection.
    `chains` keeps each ordered source cell sequence so an audit can recognise a
    real mapped road under the 1-cell jitter between this rasteriser and the map's
    own line drawing (build.line_mask + centre-line thinning).
    """
    def __init__(self,shape):
        self.shape=tuple(shape); self.edges=np.zeros(shape,np.uint8); self.named={}
        self.chains=[]; self._chain_index={}
        # 이름 단위 계획 보정용 색인(문제 B). 각 way 의 순서 있는 셀과 이름을 보관한다.
        self.chain_names=[]; self.chain_keys=[]
        self.name_cells={}; self.name_classes={}; self.named_names={}
        self.name_main={}
        self.way_cells={}; self.way_meta={}; self.cell_ways={}
    def add_path(self,path,ident=None,name=None,key=None,highway=None,catalog=None):
        # `catalog` 은 그 way 가 속한 카탈로그 그룹 ID 다. 원자료 요소는 카탈로그 그룹으로 한 번,
        # frame.network_source_elements 로 한 번 더 들어오므로(키는 ident:/way: 로 다르다),
        # 계획 밖 판정은 way: 키에서도 이 값으로 해야 한다(3차: plan_note 오판 수정).
        arr=None
        if ident is not None:
            key2=str(ident)
            if key2 not in self.named: self.named[key2]=np.zeros(self.shape,np.uint8)
            arr=self.named[key2]
        seq=[]
        for p,q in zip(path,path[1:]):
            if not inmap(p,self.shape) or not inmap(q,self.shape): continue
            if p==q: continue
            k=DIRS.index((q[0]-p[0],q[1]-p[1]))
            for target in (self.edges,arr):
                if target is None: continue
                target[p]|=1<<k; target[q]|=1<<((k+2)%4)
            if not seq: seq.append(p)
            seq.append(q)
        if len(seq)>=2:
            cid=len(self.chains); self.chains.append(tuple(seq))
            self.chain_names.append(name); self.chain_keys.append(key)
            index=self._chain_index
            for p in seq: index.setdefault(p,set()).add(cid)
            if ident is not None and name: self.named_names[str(ident)]=name
            if name:
                self.name_cells.setdefault(name,set()).update(seq)
                self.name_classes.setdefault(name,set())
                if highway: self.name_classes[name].add(highway)
            if key:
                self.way_cells.setdefault(key,set()).update(seq)
                meta=self.way_meta.setdefault(key,{'name':name,'highway':highway,
                                                   'catalog':ident if catalog is None else catalog})
                if ident is not None: meta['catalog']=ident
                for p in seq: self.cell_ways.setdefault(p,set()).add(key)
    def add_geometry(self,g,ident=None,name=None,key=None,highway=None,catalog=None):
        if g is None or g.is_empty: return
        if g.geom_type not in ('LineString','LinearRing'):
            for sub in getattr(g,'geoms',()): self.add_geometry(sub,ident,name,key,highway,catalog)
            return
        # geometry already clipped to frame by caller. Use original vertices.
        H,W=self.shape
        cells=[(min(H-1,max(0,math.floor(y))),min(W-1,max(0,math.floor(x)))) for x,y,*_ in g.coords]
        for a,b in zip(cells,cells[1:]): self.add_path(digital_line(a,b),ident,name,key,highway,catalog)
    def has_path(self,path,arr=None,shift=0):
        """Exact ordered edge sequence; optional ONE consistent translation,
        only for audit of raster displacement, never for constructing a path."""
        arr=self.edges if arr is None else arr
        for dy in range(-shift,shift+1):
            for dx in range(-shift,shift+1):
                ps=[(p[0]+dy,p[1]+dx) for p in path]
                if not all(inmap(p,self.shape) for p in ps): continue
                if all(int(arr[a]) & (1<<DIRS.index((b[0]-a[0],b[1]-a[1]))) for a,b in zip(ps,ps[1:])): return True
        return False
    def follows(self,path,shift=1,tolerance=1):
        """AUDIT ONLY: the tiles follow ONE real way's ordered cell chain within
        `tolerance` cells (raster jitter of the map's own line drawing).
        Two different ways are never combined and the order must stay monotone, so a
        lateral rung between two parallel roads is still no evidence: its cells leave
        either road's chain beyond the jitter and no monotone match of one chain covers
        them. Never used to construct or commit a path."""
        if len(path)<2 or not self.chains: return False
        for dy in range(-shift,shift+1):
            for dx in range(-shift,shift+1):
                ps=[(p[0]+dy,p[1]+dx) for p in path]
                if not all(inmap(p,self.shape) for p in ps): continue
                for seq in (ps,ps[::-1]):   # a source way is walked in either direction
                    candidates=set(); c0=seq[0]
                    for oy in range(-tolerance,tolerance+1):
                        for ox in range(-tolerance,tolerance+1):
                            candidates|=self._chain_index.get((c0[0]+oy,c0[1]+ox),set())
                    for cid in sorted(candidates):
                        if chain_matches(seq,self.chains[cid],tolerance): return True
        return False


def name_main_cells(graph,name):
    """이름별 보정 대상 셀: 같은 이름의 way 중 램프(_link)가 아닌 것.
    way 경계를 넘어 계속되는 OSM 도로 분할을 따라가기 위해 이름 단위로 모은다.
    """
    if not getattr(graph,'name_main',None):
        table={}
        for key,meta in graph.way_meta.items():
            nm=meta.get('name')
            if not nm or meta.get('highway') in LINK_CLASSES: continue
            table.setdefault(nm,set()).update(graph.way_cells.get(key,()))
        graph.name_main=table
    return graph.name_main.get(name,set())


def build_evidence(groups,rest,frame,geom,shape=(500,500)):
    graph=SourceGraph(shape)
    # 원자료 요소 -> 카탈로그 그룹 ID. 원자료는 카탈로그 그룹과 network_source_elements 양쪽으로
    # 들어오므로, way: 키도 자기가 속한 그룹을 알아야 계획 안/밖을 맞게 가른다.
    elem_catalog={}
    for ident,group in groups.items():
        if group.get('kind')=='road':
            for e,_ in group.get('elements',()): elem_catalog[(e.get('type'),e.get('id'))]=str(ident)
    def add(e,ident=None,name=None):
        tags=e.get('tags',{}); h=tags.get('highway')
        if h not in DRIVABLE or tags.get('access') in ('no','private') or tags.get('motor_vehicle') in ('no','private') or tags.get('service') in ('parking_aisle','driveway'): return
        g=geom(e,frame)
        if g is None: return
        nm=name
        if nm is None: nm=str(tags.get('name') or tags.get('ref') or '').strip()
        key=('ident:'+str(ident)) if ident is not None else ('way:'+str(e.get('id')))
        catalog=ident if ident is not None else elem_catalog.get((e.get('type'),e.get('id')))
        graph.add_geometry(g.intersection(frame.domain),ident,nm or None,key,h,catalog)
        if ident is not None and nm: graph.named_names[str(ident)]=nm
    for ident,group in groups.items():
        if group.get('kind')=='road':
            nm=str(group.get('name') or '').strip() or None
            for e,_ in group.get('elements',()): add(e,ident,nm)
    # Catalog is truncated by importance; connecting roads may be outside it.
    seen=set()
    for e in list(rest)+list(getattr(frame,'network_source_elements',()) or ()):
        key=(e.get('type'),e.get('id'))
        if key[1] is not None:
            if key in seen: continue
            seen.add(key)
        add(e)
    graph.edges.flags.writeable=False
    for arr in graph.named.values(): arr.flags.writeable=False
    name_main_cells(graph,'')
    return graph


def chain_matches(path,chain,tolerance=1):
    """Monotone alignment of a tile path with one ordered source chain.
    A path cell may sit up to `tolerance` cells from the chain cell it matches (map
    rasteriser vs source rasteriser), but the matched indices must advance and cover
    at least half the path length, so one junction cell or a short sideways hop
    cannot explain a run."""
    i=0; first=None; last=None
    for p in path:
        while i<len(chain) and max(abs(chain[i][0]-p[0]),abs(chain[i][1]-p[1]))>tolerance: i+=1
        if i>=len(chain): return False
        if first is None: first=i
        last=i
    if first is None or last is None: return False
    return (last-first+1)>=max(1,(len(path)+1)//2)


def jitter_offsets(ed):
    """세선화 뒤에만 쓰는 1칸 평행이동 후보. thin_to_centerline 이 지도 중심선을 옮길 때
    생기는 어긋남이 대상이므로, 아직 세선화하지 않은 편집기에서는 빈 튜플을 돌려준다.
    (6차: auto() 초반 network_fix 지터가 스켈레톤을 바꾸어 교량 앵커를 없애던 부작용 차단)
    """
    if JITTER_AFTER_THIN_ONLY and not getattr(ed,'_rf_thinned',False): return ()
    return JITTER_OFFSETS

def source(ed):
    graph=getattr(ed,'continuity_source',None)
    if graph is None or graph.shape!=ed.grid.shape:
        return SourceGraph(ed.grid.shape)
    return graph

def facility_ring(ed): return nd.binary_dilation(ed.facility,structure=CROSS)&~ed.facility

def walk(r,start,first=None,limit=WINDOW):
    """Trace a degree-2 chain. Stop at junction, edge, cycle or limit."""
    path=[start]; prev=None
    if first is not None: path.append(first); prev=start
    while len(path)<=limit:
        cur=path[-1]
        choices=[q for _,q in neighbors(cur,r.shape) if r[q] and q!=prev]
        if len(choices)!=1 or choices[0] in path: break
        prev=cur; path.append(choices[0])
    return path

def heading(r,p,window=WINDOW):
    if not r[p] or sum(r[q] for _,q in neighbors(p,r.shape))!=1: return None,[]
    chain=walk(r,p,limit=window)
    if len(chain)-1<MIN_HEADING: return None,chain
    # Use the long chord, not the last digital staircase step.
    v=direction(chain[-1],p)
    if np.linalg.norm(np.subtract(chain[-1],p)) < .55*(len(chain)-1): return None,chain
    return v,chain

def forward(a,p,v,angle=ANGLE,slack=0.):
    delta=np.asarray(p)-np.asarray(a); projection=float(delta@v)
    cross=abs(float(delta[0]*v[1]-delta[1]*v[0]))
    return projection>0 and cross<=projection*math.tan(math.radians(angle))+slack+1e-8

def legal(ed,p,real):
    if ed.facility[p] or int(ed.terrain[p])==1: return False
    if int(ed.terrain[p])==0:
        return int(ed.grid[p]) in (0,8)
    if not real: return False
    if int(ed.terrain[p])==2:
        # 수역 횡단: 문서화된 횡단 셀(교량 81 / 원자료 도로가 물을 가로지르는 셀)이 있어야 한다.
        # 수면은 실제 하천보다 1~2칸 넓게 그려지므로(수역 마스크 폭) 횡단 근거가 양안 쪽
        # 한 칸 안쪽에만 찍히는 경우가 있다. 그 한 칸 차이 때문에 실제로 원자료 도로가 물을
        # 가로지르는 지점이 양안에서 끊기는 일을 막는다(3차: 수역 단절 수정).
        # 근거 자체는 늘리지 않는다: 고정된 횡단 마스크에서 CROSS_RADIUS 안의 셀만 인정하고,
        # 다리 덱이 양안 도로에 닿는지는 commit_extension 의 bridge_audit 검사가 그대로 본다.
        ev=getattr(ed,'cross_evidence',None)
        if ev is None: ev=ed.cross|ed.connect_cross
        y,x=p
        if ev[y,x]: return True
        r=CROSS_RADIUS
        return bool(ev[max(0,y-r):y+r+1,max(0,x-r):x+r+1].any())
    if int(ed.terrain[p])==3:
        return True # only reached via a raw mapped edge; 82 iff underlying mountain
    return False

def touch_roads(r,p,ignore): return [q for _,q in neighbors(p,r.shape) if r[q] and q not in ignore]


def source_heading(ed,p):
    """82(터널) 막다른 끝의 방향 근거. 지도 stub 이 4칸 미만이라 heading() 이 방향을 못 내는
    경우가 흔하다(산 입구가 짧게 잘린 결과). 그 셀을 지나는 실제 way 의 순서 있는 셀 중 아직
    지도에 없는 셀로 이어지는 방향만 후보로 삼고, 후보가 정확히 하나일 때만 그 방향을 쓴다.
    원자료 도로가 산속으로 계속되는데도 지도가 산 3에서 멈추던 부분을 여기서 푼다.
    근거(한 way 의 연속 셀 + edge)가 없으면 방향을 만들지 않는다."""
    if int(ed.grid[p])!=82: return None,None
    g=source(ed); r=roads(ed.grid); found={}
    for cid in sorted(g._chain_index.get(tuple(p),())):
        seq=g.chains[cid]
        for i,z in enumerate(seq):
            if z!=tuple(p): continue
            for j in (i+1,i-1):
                if not 0<=j<len(seq): continue
                q=seq[j]
                if abs(q[0]-p[0])+abs(q[1]-p[1])!=1: continue
                if r[q] or not legal(ed,q,True): continue
                found[(q[0]-p[0],q[1]-p[1])]=q
    if len(found)!=1: return None,None
    (dy,dx),q=next(iter(found.items()))
    v=unit(np.array([dy,dx],float))
    # 지도 쪽 stub(있으면)을 chain 으로 돌려준다. 없으면 시작 셀만.
    chain=walk(r,p,limit=WINDOW)
    return v,chain

@dataclass(frozen=True)
class Extension:
    cells: tuple  # new cells only
    hit: tuple   # actual road or border/facility access
    kind: str
    route: str|None=None
    evidence: tuple|None=None   # 문제 B: 보정 근거가 된 한 way 의 순서 있는 셀 슬라이스
    offset: tuple=(0,0)         # 5차: 원자료 edge 를 정렬한 평행이동(0,0 이면 정확 일치)


def route_matches(ed,chain,graph):
    # At least two consecutive incoming edges of this route are needed for
    # an immediate mapped bend exception. Loose matching only ranks candidates.
    ids=getattr(ed,'continuity_selected',())
    result=[]
    for ident in sorted(ids,key=str):
        arr=graph.named.get(str(ident))
        if arr is None: continue
        score=sum(bool(arr[p]) for p in chain[:8])
        if score>=min(3,len(chain)):
            exact=(int(arr[chain[0]]).bit_count()==2 and graph.has_path(chain[:min(5,len(chain))],arr))
            result.append((not exact,-score,str(ident),arr))
    return sorted(result,key=lambda x:x[:3])


def source_extension(ed,start,v,chain,graph,max_steps,ring,arr,route=None,exact_incoming=False):
    """Bounded BFS along actual edges. Named route tried before generic road.
    Exact source edges only; off-source repair is a separate bounded operation. Endpoint geometry is
    checked even for a one-cell repair. Do not stop at a lateral contact."""
    r=roads(ed.grid); own=set(chain); shape=r.shape
    # states (point, number of attachment cells, has entered actual edges)
    initial=(start,0,False); q=deque([initial]); parent={initial:None}; depth={initial:0}
    while q:
        state=q.popleft(); p,off,on=state; d=depth[state]
        if d>=max_steps+1: continue
        for k,n in neighbors(p,shape):
            if n==start or n in own: continue
            edge=bool(int(arr[p])&(1<<k)); noff=off+int(not edge)
            if not edge: continue
            # First approach must follow the incoming heading. After a
            # confirmed same-name source turn the original curvature wins.
            # Grid slack <=1 cell is only for true mapped staircases.
            bend=route is not None and exact_incoming and edge and off==0 and int(arr[p]).bit_count()<=2
            if not bend and (d<5 or route is None) and not forward(start,n,v,45,1.0 if edge else .5): continue
            if r[n]:
                if d==0: continue
                # No phantom side hit after an attachment; true junction needs
                # actual source edge, or a forward 1-cell dry quantization gap.
                if not bend and not forward(start,n,v,45 if edge else ANGLE,.5): continue
                if not edge and not on: continue
                path=[]; cur=state
                while cur!=initial: path.append(cur[0]); cur=parent[cur]
                path=path[::-1]
                if not path or len(path)>max_steps: continue
                if any(touch_roads(r,c,{start,n}) for c in path): continue
                return Extension(tuple(path),n,'named_source' if route else 'source',route)
            if not legal(ed,n,edge): continue
            if touch_roads(r,n,{start}):
                # Only an actual source edge into a road can terminate a
                # source path. Don't let adjacency silently create a side link.
                contacts=touch_roads(r,n,{start})
                if len(contacts)!=1: continue
                hit=contacts[0]
                kk=DIRS.index((hit[0]-n[0],hit[1]-n[1]))
                if hit in own or not (int(arr[n])&(1<<kk)): continue
                if not bend and not forward(start,hit,v,45,.5): continue
                path=[n]; cur=state
                while cur!=initial: path.append(cur[0]); cur=parent[cur]
                path=path[::-1]
                if len(path)<=max_steps and not any(touch_roads(r,c,{start,hit}) for c in path):
                    return Extension(tuple(path),hit,'named_source' if route else 'source',route)
                continue
            new=(n,noff,on or edge)
            if new in parent: continue
            parent[new]=state; depth[new]=d+1
            if (border(n,shape) or ring[n]) and (on or edge):
                path=[]; cur=new
                while cur!=initial: path.append(cur[0]); cur=parent[cur]
                path=path[::-1]
                if len(path)<=max_steps: return Extension(tuple(path),n,'named_source' if route else 'source',route)
            q.append(new)
    return None


def selected_names(ed,graph):
    return {graph.named_names.get(str(i),'') for i in getattr(ed,'continuity_selected',())}-{''}


def walk_name_road(ed,start,name,graph,ring,v,max_steps=MAX_NAMEFIX):
    """같은 이름 실제 way 의 셀만 따라 4-연결 경로를 만들고, 기존 도로/경계/시설에 닿는
    첫 지점에서 멈춘다. 이름은 way 경계를 넘어 계속될 수 있으므로(OSM way 분할) 체인이
    아니라 이름별 셀 집합을 쓴다. 지터 메우기 셀은 최대 1개, 나머지는 모두 실제 이름
    셀이어야 한다 — 이것이 '근거 있는 같은 이름 본선'과 '근거 없는 옆 연결'의 경계다.
    """
    r=roads(ed.grid); shape=r.shape
    on_name=name_main_cells(graph,name)
    if not on_name: return None
    behind={start}|{q for _,q in neighbors(start,shape) if r[q]}
    # (cells, current, bridge_cells_used, name_cells_used)
    q=[(tuple(),start,0,0)]; seen={(start,0)}; best=None
    while q:
        cells,cur,bridge,named=q.pop(0)
        if len(cells)>max_steps: continue
        for _,n in neighbors(cur,shape):
            if n in behind or n in cells: continue
            # 단계 방향: 이름 셀은 60도, 지터 메우기 셀은 72도 이내. 옆으로만 가는
            # 단계(평행 차로 잇기)는 여기서 걸러진다.
            step_dot=dot(direction(start,n),v)
            on=n in on_name
            if step_dot<(0.5 if on else 0.3): continue
            if r[n]:
                if not cells or abs(n[0]-cells[-1][0])+abs(n[1]-cells[-1][1])!=1: continue
                score=(dot(direction(start,n),v),-len(cells),named)
                if best is None or score>best[0]: best=(score,Extension(cells,n,'named_jitter',name))
                continue
            if not legal(ed,n,True): continue
            contact=touch_roads(r,n,{cur}|behind)
            if contact:
                if len(contact)!=1: continue
                hit=contact[0]
                if abs(hit[0]-n[0])+abs(hit[1]-n[1])!=1: continue
                score=(dot(direction(start,hit),v),-(len(cells)+1),named+int(on))
                if best is None or score>best[0]: best=(score,Extension(cells+(n,),hit,'named_jitter',name))
                continue
            nb=named
            if on: nb+=1
            else:
                if bridge>=1: continue          # 지터 메우기는 한 칸만
                if not any(z in on_name for _,z in neighbors(n,shape)): continue
            key=(n,bridge+int(not on))
            if key in seen: continue
            seen.add(key)
            if border(n,shape) or ring[n]:
                score=(dot(direction(start,n),v),-(len(cells)+1),nb)
                if best is None or score>best[0]: best=(score,Extension(cells+(n,),n,'named_jitter',name))
                continue
            q.append((cells+(n,),n,bridge+int(not on),nb))
    if best is None: return None
    candidate=best[1]
    if not candidate.cells or candidate.hit in behind: return None
    first_on=next((z for z in candidate.cells if z in on_name),None)
    if first_on is None: return None
    # 첫 실제 이름 셀은 진행 방향 45도 이내여야 한다: 평행 차로를 옆에서 끌어오는
    # 연결(2칸 옆 같은 이름 도로)은 여기서 걸러지고, 지터로 1칸 밀린 본선은 통과한다.
    if dot(direction(start,first_on),v)<0.7: return None
    off=sum(1 for z in candidate.cells if z not in on_name)
    if off>1 or len(candidate.cells)-off<1: return None
    if not forward(start,candidate.hit,v,ANGLE,1.0): return None
    return candidate


def name_repair(ed,start,v,graph,ring,max_steps=MAX_NAMEFIX):
    """문제 B: 열린 끝에서 같은 이름 본선의 실제 구간으로만 이어 본다.
    - 이름 근거: 그 끝을 지나는 선택된 본선 도로와 같은 이름의 실제 way 셀
    - 방향: 전체 코드가 진행 방향 30도 이내, 각 단계도 뒤로 가지 않음
    - 근거: 새로 칠하는 셀은 모두 실제 이름 셀(지터 메우기 1칸 예외)
    - 끝점: 기존 도로·경계·시설. 허공에서 끝나는 연장은 만들지 않는다.
    근거 없는 옆 연결은 여기서도 만들어지지 않는다(이름이 다르면 아예 시작하지 않음).
    """
    names=selected_names(ed,graph)
    if not names: return None
    best=None
    for nm in sorted(names):
        on=name_main_cells(graph,nm)
        if not on: continue
        if not on&({start}|{q for _,q in neighbors(start,ed.grid.shape)}): continue
        candidate=walk_name_road(ed,start,nm,graph,ring,v,max_steps)
        if not candidate: continue
        score=(dot(direction(start,candidate.hit),v),-len(candidate.cells),nm)
        if best is None or score>best[0]: best=(score,candidate)
    return best[1] if best else None


def plan_note(ed,start,candidate):
    """보정이 계획 밖(미선택) 실제 구간을 썼는지 기록한다. 썼을 때만 계획 보정이다.
    그 이름 도로의 전체 길이와 밀도 영향도 함께 남긴다.
    """
    g=source(ed); nm=candidate.route
    if nm and nm in g.named_names: nm=g.named_names[nm]   # named_source 는 카탈로그 ID 를 돌려준다
    if not nm or not candidate.cells: return None
    sel={str(x) for x in getattr(ed,'continuity_selected',())}
    ways=[k for k in g.way_cells if g.way_meta.get(k,{}).get('name')==nm]
    # 카탈로그 그룹 ID 가 있는 way(way: 키 포함)는 그 그룹이 선택돼 있으면 계획 안이다.
    outside=[k for k in ways if (g.way_meta[k].get('catalog') is None or str(g.way_meta[k]['catalog']) not in sel)]
    covered=sum(1 for p in candidate.cells if any(p in g.way_cells[k] for k in outside))
    if covered<MIN_NAME_RUN: return None
    cats=sorted({str(g.way_meta[k]['catalog']) for k in outside if g.way_meta[k].get('catalog')})
    return {'name':nm,'kind':candidate.kind,'added_tiles':len(candidate.cells),
            'outside_plan_tiles':covered,
            'ways':sorted({k.split(':',1)[-1] for k in outside})[:12],'catalog_ids':cats,
            'name_total_tiles':len(g.name_cells.get(nm,())),
            'density_delta':round(len(candidate.cells)/float(ed.grid.size),6),
            'from':ptxy(start),'to':ptxy(candidate.hit)}


def protect_plan(ed,cells):
    """계획 보정으로 그린 셀은 prune 대상이 아니다."""
    mask=getattr(ed,'plan_protected',None)
    if mask is None or getattr(mask,'shape',None)!=ed.grid.shape:
        mask=np.zeros(ed.grid.shape,bool); ed.plan_protected=mask
    for p in cells: mask[p]=True


def virtual_contact_ok(r,start,hit,v,previous):
    """A forward chord alone is insufficient: reject a last-metre turn onto
    a parallel axis. For a true intersection require a cross-axis leg; for
    end-to-end repair require facing ends on the same approximate axis.
    """
    if not forward(start,hit,v): return False
    approach=direction(previous,hit)
    if dot(approach,v)<.5: return False
    adjacent=[q for _,q in neighbors(hit,r.shape) if r[q]]
    if len(adjacent)==1:
        hv,_=heading(r,hit)
        delta=np.asarray(hit)-np.asarray(start)
        lateral=abs(float(delta[0]*v[1]-delta[1]*v[0]))
        return hv is not None and dot(hv,v)<=-.75 and lateral<=1.0
    for q in adjacent:
        leg=walk(r,hit,q,limit=LEG)
        if len(leg)>=4 and abs(dot(direction(hit,leg[-1]),v))<=.65: return True
    return False


def virtual_extension(ed,start,v,chain,max_new,ring):
    """Forward rays only. No nearest-neighbor BFS and no arbitrary L-turn.
    All new cells plain dry land, path <=8, endpoint chord <=30 degrees.
    """
    r=roads(ed.grid); own=set(chain); shape=r.shape
    proposals=[]
    for angle in (0,-10,10,-20,20,-30,30):
        a=math.radians(angle); vy,vx=v
        d=np.array([vy*math.cos(a)-vx*math.sin(a),vy*math.sin(a)+vx*math.cos(a)])
        for length in range(1,max_new+2):
            target=tuple(np.rint(np.asarray(start)+d*length).astype(int))
            if target==start: continue
            path=digital_line(start,target)[1:]; new=[]
            for p in path:
                if not inmap(p,shape): break
                if p in own: break
                if r[p]:
                    if new and virtual_contact_ok(r,start,p,v,new[-1]) and len(new)<=max_new and not any(touch_roads(r,c,{start,p}) for c in new):
                        proposals.append((abs(angle),len(new),Extension(tuple(new),p,'virtual')))
                    break
                if len(new)>=max_new or not legal(ed,p,False) or not forward(start,p,v,ANGLE,.71): break
                contacts=touch_roads(r,p,{start})
                new.append(p)
                if contacts:
                    if len(contacts)==1 and contacts[0] not in own and virtual_contact_ok(r,start,contacts[0],v,p) and not any(touch_roads(r,c,{start,contacts[0]}) for c in new):
                        proposals.append((abs(angle),len(new),Extension(tuple(new),contacts[0],'virtual')))
                    break
                if border(p,shape) or ring[p]:
                    if forward(start,p,v): proposals.append((abs(angle),len(new),Extension(tuple(new),p,'virtual')))
                    break
    return min(proposals,key=lambda t:(t[0],t[1],t[2].hit))[2] if proposals else None


def propose(ed,start,max_source=MAX_SOURCE,max_virtual=MAX_VIRTUAL):
    r=roads(ed.grid); ring=facility_ring(ed)
    if border(start,r.shape) or ring[start]: return None
    v,chain=heading(r,start)
    if v is None:
        v,chain=source_heading(ed,start)
    if v is None: return None
    g=source(ed)
    if max_source>0:
        for not_exact,_,ident,arr in route_matches(ed,chain,g):
            candidate=source_extension(ed,start,v,chain,g,max_source,ring,arr,ident,not not_exact)
            if candidate: return candidate
        candidate=source_extension(ed,start,v,chain,g,max_source,ring,g.edges)
        if candidate: return candidate
        # 5차: exact edge 로 출발조차 못 한 경우(1칸 래스터 지터), 같은 way edge 열을 한 번의
        # 평행이동으로 정렬해 다시 본다. 짧은 틈만, 그리고 실제 edge 만 따라간다.
        # 6차: 이 재시도는 세선화 뒤(jitter_offsets)에만 발동한다.
        for off in jitter_offsets(ed):
            candidate=source_extension(ed,start,v,chain,g,min(max_source,JITTER_STEPS),ring,
                                       shifted(g.edges,off))
            if candidate: return Extension(candidate.cells,candidate.hit,candidate.kind,candidate.route,
                                           candidate.evidence,off)
    # 같은 이름 본선의 실제 구간(계획 밖 포함)을 먼저 시도하고, 그 다음에야 가상 연장.
    candidate=name_repair(ed,start,v,g,ring,max_source)
    if candidate: return candidate
    return virtual_extension(ed,start,v,chain,min(MAX_VIRTUAL,max(0,max_virtual)),ring) if max_virtual>0 else None


# ─────────────────────────────────────────────────────────────────────────────
# 7차: 열린 끝 최종 정리 (end resolution).
# SEO 실측(실행 46765333313)에서 extend·prune 뒤에도 44개 끝이 남았다. 원인은 두 가지다.
#  ① 1~4칸 stub 은 heading() 이 방향을 못 내 propose() 가 아무것도 못 하고,
#     prune() 은 선택 도로 footprint 반경 1칸 안이라는 이유로 전부 건너뛰었다.
#  ② stub 방향과 원자료 도로의 진행 방향이 다른 끝(도로가 끝에서 꺾이는 곳)은
#     source_extension 이 방향 게이트에서 막혔다.
# 여기서는 검사 기준을 낮추지 않고, 근거가 있는 연결 → 물 위 실제 횡단 → 교차로까지
# 되돌리기(dead-end tip 정리) 순서로 끝을 없앤다. 되돌리기는 교차로가 있는 가지만,
# 상한(MAX_CUT) 안에서, 연결성·양안 교량·측면 연결·물 위 도로를 악화시키지 않을 때만 한다.
MAX_CUT = 96            # 되돌릴 수 있는 가지의 최대 길이(타일)
MAX_WATER_CROSS = 12    # 원자료 도로가 물을 건너는 끝에서 허용하는 최대 횡단 길이
END_ROUNDS = 6          # 연결→횡단→되돌리기 반복 상한
END_TIP_RADIUS = 8      # 되돌린 끝가지 때문에 드러난 노선 셀을 같은 tip 으로 인정하는 거리

# ─────────────────────────────────────────────────────────────────────────────
# 8차: 도로 인식(중심선 세선화) 직후 대각선·지그재그 정리 (linearize).
# 세선화된 중심선은 원자료 폴리라인의 작은 꺾임을 그대로 물려받아, 완만한 대각선이
# 1칸씩 어긋나는 계단(지지직)으로 남는다. 사용자 지시(2026-12-02): "도로 인식 후
# 대각선(특히 3~5칸의 완만한 대각선)을 직선과 1~2칸짜리 대각선, 직각으로 보정".
# 여기서는 검사 기준을 낮추지 않고 모양만 정리한다:
#   · 교차로(차수≠2)와 보호 셀(교량 81·터널 82·물·산·시설·지도 경계)은 고정한다.
#   · 고정점 사이의 마른 땅 구간을 [긴 직선] + [1~2칸 대각선/90도 직각] 으로 다시 그린다.
#     직선 하나가 흡수하는 옆 흔들림은 LINEAR_APART 칸까지다(그래서 지도가 통째로 움직이지 않는다).
#   · 진짜 대각선(45도)은 4-연결에서 정규 계단이 가장 곱은 선이므로 그대로 계단으로 그린다.
#   · 새로 칠하는 셀은 마른 땅이어야 하고, 기존 다른 도로에 새로 닿으면 안 된다.
# 9차(2026-12-02 사용자 지시 "지지직거리는 것 중 거의 수평 수준으로 가는데 조금 기울어진
# 것도 보정"): 8차는 옆 흔들림을 `apart` 칸까지 흡수한 뒤 그 차이를 digital_line 으로
# 다음 구간에 **분산**해 그렸다. 그래서 1:8~1:5 의 완만한 기울기는 `5칸 직선 → 1칸 → 5칸 →
# 1칸` 처럼 흔들림이 다시 흩어져 '거의 수평인데 살짝 기운' 선으로 남았다.
# 9차는 수평 level 을 **유지한 채 최대한 길게** 긋고, level 이 어긋나는 곳에서만
# 1~2칸짜리 **직각 한 번**으로 옮긴다. 그래서 같은 완만한 기울기가
# `긴 직선 + 2칸 직각 + 긴 직선` 이 된다(수평·거의 수직 대칭).
LINEAR_APART = 2        # 직선 한 구간이 흡수하는 옆 흔들림(타일)
LINEAR_LOOK = 8         # 진행 축을 정할 때 보는 앞쪽 칸 수(짧은 흔들림에 축이 바뀌지 않게)
LINEAR_MIN = 6          # 다시 그릴 최소 마른 땅 구간(타일)
LINEAR_EDGE = 3         # 구간 양 끝에서 손대지 않고 남기는 칸(교차로 접속부 보존)
LINEAR_RUN_MIN = 4      # 이보다 짧은 구간은 직선으로 보지 않고 원래 계단을 유지
LINEAR_RATIO_MAX = 0.4  # 옆/앞 비가 이보다 크면(약 22도 이상) 진짜 대각선으로 보고 손대지 않는다
LINEAR_STEP_MAX = 3     # level 을 옮길 때 허용하는 직각 이동(타일) — 이보다 크면 원본 계단 유지
LINEAR_PASS_MAX = 2     # auto() 한 번에 도는 정리 패스 수(세선화 직후 1 + 잔여 정리 1)


def end_run(r,p,limit=MAX_CUT+8):
    """degree-1 끝에서 첫 교차로까지의 한 줄. 교차로가 limit 안에 없으면 (None,1)."""
    path=[p]; prev=None; cur=p
    while len(path)<=limit:
        ns=[q for _,q in neighbors(cur,r.shape) if r[q] and q!=prev]
        if len(ns)!=1: return path,len(ns)
        prev,cur=cur,ns[0]; path.append(cur)
    return None,1


def stub_direction(path):
    """짧은 stub 이라도 끝에서 교차로 쪽으로의 방향은 1칸 단위로 정해진다."""
    if len(path)<2: return None
    far=path[min(len(path)-1,6)]
    return unit(np.subtract(path[0],far))


def evidence_direction(ed,p):
    """그 셀을 지나는 원자료 way 가 계속되는 방향. 후보가 정확히 하나일 때만 쓴다.
    source_heading(82 전용)을 모든 끝에 쓰도록 일반화한 것 — 근거 없이는 방향을 만들지 않는다."""
    r=roads(ed.grid); g=source(ed); found={}
    for cid in sorted(g._chain_index.get(tuple(p),())):
        seq=g.chains[cid]
        for i,z in enumerate(seq):
            if z!=tuple(p): continue
            for j in (i+1,i-1):
                if not 0<=j<len(seq): continue
                q=seq[j]
                if abs(q[0]-p[0])+abs(q[1]-p[1])!=1: continue
                if r[q] or not legal(ed,q,True): continue
                found[(q[0]-p[0],q[1]-p[1])]=q
    if len(found)!=1: return None
    (dy,dx),_=next(iter(found.items()))
    return unit(np.array([dy,dx],float))


def route_continuation(ed,p):
    """끝에서 이어지는 실제 way 방향을 찾아 source_extension 한다. stub 방향이 막힌
    경우(도로가 끝에서 꺾이는 곳)에도 근거 있는 길만 쓰며, 가장 짧게 닿는 방향을 고른다.
    원자료 edge 만 따라가므로 근거 없는 방향은 아예 후보가 되지 않는다."""
    g=source(ed); ring=facility_ring(ed); best=None
    for d in DIRS:
        cand=source_extension(ed,p,np.array(d,float),[p],g,MAX_SOURCE,ring,g.edges)
        if cand and (best is None or len(cand.cells)<len(best.cells)): best=cand
    return best


def water_crossing(ed,p,max_cross=MAX_WATER_CROSS):
    """물가에서 멈춘 끝을 원자료 도로가 실제로 건너는 물길(≤12칸)로 잇는다.
    지나가는 셀은 모두 물(terrain 2)이고 원자료 도로 edge 가 있어야 하며(지도가 못 그린
    실제 횡단), 반대편은 도로여야 한다. 횡단을 칠한 뒤 양안 교량 검사와 연결성을 확인한다.
    물 위에 근거 없이 다리를 놓는 경로는 여기 없다 — 물 셀에 원자료 edge 가 없으면 끝난다."""
    r=roads(ed.grid); g=source(ed)
    dirs=[]
    v,_=heading(r,p)
    if v is not None: dirs.append(v)
    v2=evidence_direction(ed,p)
    if v2 is not None: dirs.append(v2)
    dirs.extend(np.array(d,float) for d in DIRS)
    tried=set()
    for v in dirs:
        key=(round(float(v[0]),3),round(float(v[1]),3))
        if key in tried: continue
        tried.add(key)
        cells=[]; cur=p; hit=None
        for _ in range(max_cross):
            n=(int(round(cur[0]+v[0])),int(round(cur[1]+v[1])))
            if not inmap(n,r.shape) or n==p or n in cells: break
            if r[n]: hit=n; break
            if int(ed.terrain[n])!=2 or not g.edges[n] or ed.facility[n]: break
            cells.append(n); cur=n
        if hit is None or not cells: continue
        path=(p,)+tuple(cells)
        if any(abs(a[0]-b[0])+abs(a[1]-b[1])!=1 for a,b in zip(path,path[1:])): continue
        if any(touch_roads(r,c,{p,hit}) for c in cells): continue
        saved=snapshot(ed); bad=bridge_bad(ed); n0=component_count(r)
        paint(ed,cells)
        if bridge_bad(ed)>bad or component_count(roads(ed.grid))>n0 or \
           sum(roads(ed.grid)[q] for _,q in neighbors(p,ed.grid.shape))<2:
            restore(ed,saved); continue
        ed.log.append({'op':'route_first_water_crossing','from':ptxy(p),'to':ptxy(hit),'tiles':len(cells)})
        return True
    return False


def cut_dead_branch(ed,p,limit=MAX_CUT+8):
    """교차로에 매달린 막다른 가지를 교차로까지 되돌린다(게임 규칙: 들판에 끝난 도로 없음).
    선택 도로 footprint 보호(selected_support)는 여기서 쓰지 않는다 — 그 보호가 바로
    선택 도로 옆 raster 잔가지 44개를 전부 남긴 원인이었다. 대신 되돌린 셀을 end_pruned 로
    기록해 route_coverage 가 '끊긴 노선'으로 오인하지 않게 하고, 그 수를 audit 에 남긴다.
    연결성 분리·양안 교량 악화·측면 연결 증가·물 위 도로·밀도 하한·계획 보정 셀은 거부한다."""
    r=roads(ed.grid); ring=facility_ring(ed)
    path,deg=end_run(r,p,limit)
    if path is None: return None,'no junction'
    tail=path[-1]; cells=path[:-1]
    if not cells: return None,'empty'
    if len(cells)>MAX_CUT: return None,'too long'
    if degrees(r)[tail]<3: return None,'tail not junction'
    if any(ring[q] or border(q,r.shape) for q in path): return None,'facility/border'
    mask=getattr(ed,'plan_protected',None)
    if mask is not None and getattr(mask,'shape',None)==ed.grid.shape and any(mask[q] for q in cells):
        return None,'plan correction'
    try:
        import road_policy as rp
        lo=rp.density_band()[0]
    except Exception:
        lo=0.0375
    # 밀도 밴드가 적용되는 지도에서는 하한을 넘어서까지 깎지 않는다. 이미 하한 아래인
    # 지도(작은 fixture·희박한 도시)는 기존 prune 과 같이 현재 양만큼만 허용한다.
    size=float(ed.grid.size); current=int(roads(ed.grid).sum())
    if current>lo*size and current-len(cells)<lo*size: return None,'density floor'
    saved=snapshot(ed)
    n0=component_count(r); bad0=bridge_bad(ed)
    uns0=len([x for x in shortcut_audit(ed) if not x['mapped']])
    miss0=missing_route_mask(ed)
    erase(ed,cells)
    after=roads(ed.grid)
    why=[]
    tip=[]
    if component_count(after)>n0: why.append('components')
    if bridge_bad(ed)>bad0: why.append('half bridge')
    if any(int(ed.grid[q])==8 and int(ed.terrain[q])==2 for q in cells): why.append('road on water')
    if len([x for x in shortcut_audit(ed) if not x['mapped']])>uns0: why.append('side link')
    exposed=missing_route_mask(ed)&~miss0
    if exposed.any():
        # 되돌린 끝가지의 8칸 안쪽에서만 드러난 셀은 같은 tip 으로 본다. 그 밖에서
        # 노선이 사라진 것은 되돌리기로 설명할 수 없으므로 거부한다.
        far=[q for q in zip(*np.where(exposed)) if min(abs(q[0]-c[0])+abs(q[1]-c[1]) for c in cells)>END_TIP_RADIUS]
        if far: why.append('route hole')
        else: tip=[q for q in zip(*np.where(exposed))]
    if why:
        restore(ed,saved); return None,'+'.join(why)
    mark_end_pruned(ed,cells)
    if tip: mark_end_pruned(ed,tip)
    ed.log.append({'op':'route_first_cut_dead_end','from':ptxy(p),'junction':ptxy(tail),'tiles':len(cells)})
    return len(cells),tail


def mark_end_pruned(ed,cells):
    mask=getattr(ed,'end_pruned',None)
    if mask is None or getattr(mask,'shape',None)!=ed.grid.shape:
        mask=np.zeros(ed.grid.shape,bool); ed.end_pruned=mask
    for p in cells: mask[p]=True


def missing_route_mask(ed,radius=8):
    """route_coverage 와 같은 기준의 누락 셀 마스크(되돌리기 전후 비교용)."""
    r=roads(ed.grid)
    d=nd.distance_transform_edt(~r) if r.any() else np.full(r.shape,1e6)
    out=np.zeros(r.shape,bool)
    for ident,(mask,name) in getattr(ed,'route_footprints',{}).items():
        out|=np.asarray(mask,bool)&(d>radius)&~ed.facility
    return out


def resolve_ends(ed):
    """열린 끝을 근거 연결 → 실제 물 횡단 → 교차로까지 되돌리기 순서로 정리한다.
    검사 기준(open_ends 0)은 그대로이고, 각 단계는 자기 근거·안전 검사를 통과해야 한다."""
    total={'linked':0,'crossed':0,'cut':0,'stuck':0}
    for _ in range(END_ROUNDS):
        moved=0
        for p in list(bad_ends(ed)):
            if not roads(ed.grid)[p]: continue
            r=roads(ed.grid); ring=facility_ring(ed); g=source(ed)
            path,_=end_run(r,p,limit=64)
            chain=path or [p]
            v,_=heading(r,p)
            cand=None
            if v is not None:
                for not_exact,_,ident,arr in route_matches(ed,chain,g):
                    cand=source_extension(ed,p,v,chain,g,MAX_SOURCE,ring,arr,ident,not not_exact)
                    if cand: break
                if cand is None:
                    cand=source_extension(ed,p,v,chain,g,MAX_SOURCE,ring,g.edges)
                if cand is None:
                    cand=name_repair(ed,p,v,g,ring,MAX_SOURCE)
                if cand is None:
                    cand=virtual_extension(ed,p,v,chain,MAX_VIRTUAL,ring)
            if cand is None:
                sv=stub_direction(chain)
                if sv is not None:
                    cand=source_extension(ed,p,sv,chain,g,MAX_SOURCE,ring,g.edges)
                    if cand is None: cand=name_repair(ed,p,sv,g,ring,MAX_SOURCE)
                    if cand is None: cand=virtual_extension(ed,p,sv,chain,MAX_VIRTUAL,ring)
            if cand is None:
                cand=route_continuation(ed,p)
            if cand and commit_extension(ed,p,cand):
                total['linked']+=1; moved+=1
        for p in list(bad_ends(ed)):
            if not roads(ed.grid)[p]: continue
            if water_crossing(ed,p): total['crossed']+=1; moved+=1
        for p in list(bad_ends(ed)):
            if not roads(ed.grid)[p]: continue
            n,_=cut_dead_branch(ed,p)
            if n: total['cut']+=1; moved+=1
        if not moved: break
    # 끝이 모두 정리된 뒤에는 노선 위에 놓인 옆 연결도 같은 검사로 판정해 없앤다.
    repair_shortcuts(ed,respect_plan=False)
    total['stuck']=len(bad_ends(ed))
    if total['linked'] or total['crossed'] or total['cut']:
        ed.log.append({'op':'route_first_resolve_ends',**total})
    return total


def paint(ed,path):
    for p in path:
        t=int(ed.terrain[p]); code={0:8,2:81,3:82}[t]
        ed.grid[p]=code
        if code==81: ed.cross[p]=True
        if code==82 and hasattr(ed,'mountain'): ed.mountain[p]=True
        if hasattr(ed,'required_road'): ed.required_road[p]=True
        if hasattr(ed,'pruned'): ed.pruned[p]=False


def snapshot(ed):
    return {k:getattr(ed,k).copy() for k in ('grid','cross','mountain','required_road','pruned','end_pruned') if hasattr(ed,k)}
def restore(ed,saved):
    for k,v in saved.items(): getattr(ed,k)[:]=v

def bridge_bad(ed):
    return sum(not a['two_bank'] for a in ed.bridge_audit()) if hasattr(ed,'bridge_audit') else 0

def commit_extension(ed,start,candidate):
    if not candidate or not candidate.cells: return False
    path=(start,)+tuple(candidate.cells)
    if len(set(path))!=len(path) or any(not inmap(p,ed.grid.shape) for p in path): return False
    if any(abs(a[0]-b[0])+abs(a[1]-b[1])!=1 for a,b in zip(path,path[1:])): return False
    real=candidate.kind in ('named_source','source','named_jitter')
    if any(not legal(ed,p,real) for p in candidate.cells): return False
    if real:
        ok=source(ed).has_path(path)
        if not ok and getattr(candidate,'offset',(0,0))!=(0,0):
            # 5차: 하나의 평행이동으로 정렬되는 실제 edge 열인지 검증(경로 일부만 옮기는 것은 불가).
            ok=source(ed).has_path(path,shift=1)
        if not ok and candidate.evidence:
            # 1칸 지터: 같은 way 의 순서 있는 셀에 단조 대응할 때만 실제 edge 근거로 인정한다.
            ok=chain_matches(path,candidate.evidence,NAME_TOLERANCE)
        if not ok and candidate.kind=='named_jitter':
            # 같은 이름 본선 보정: 새로 칠하는 셀은 모두 그 이름의 실제 way 셀(지터 1칸 예외).
            on=name_main_cells(source(ed),candidate.route)
            ok=bool(on) and sum(1 for z in candidate.cells if z in on)>=max(1,len(candidate.cells)-1)
        if not ok: return False
    if not real and len(candidate.cells)>MAX_VIRTUAL: return False
    saved=snapshot(ed); before=bridge_bad(ed) if any(ed.terrain[p]==2 for p in candidate.cells) else 0
    paint(ed,candidate.cells)
    if any(ed.terrain[p]==2 for p in candidate.cells) and bridge_bad(ed)>before:
        restore(ed,saved); return False
    if sum(roads(ed.grid)[q] for _,q in neighbors(start,ed.grid.shape))<2:
        restore(ed,saved); return False
    return True


def extend(ed,max_source=MAX_SOURCE,max_virtual=MAX_VIRTUAL,budget=None):
    r=roads(ed.grid); ring=facility_ring(ed); done=[]; used=0
    if hasattr(ed,'cross') : ed.cross_evidence=(ed.cross|ed.connect_cross).copy()   # 이번 호출의 고정 횡단 근거
    cap=max(0,int(budget)) if budget is not None else max(48,int(r.sum()*.025))
    if not isinstance(getattr(ed,'plan_corrections',None),list): ed.plan_corrections=[]
    for y,x in zip(*np.where(r&(degrees(r)==1)&~ring)):
        p=int(y),int(x)
        if used>=cap: break
        c=propose(ed,p,max_source,max_virtual)
        if c and len(c.cells)<=cap-used and commit_extension(ed,p,c):
            used+=len(c.cells)
            note=plan_note(ed,p,c)
            if note:
                key=(note['kind'],tuple(note['from']),tuple(note['to']))
                if not any((z.get('kind'),tuple(z.get('from')),tuple(z.get('to')))==key for z in ed.plan_corrections):
                    ed.plan_corrections.append(note)
                protect_plan(ed,(p,)+tuple(c.cells))
            done.append({'from':ptxy(p),'to':ptxy(c.hit),'tiles':len(c.cells),'kind':c.kind,'route':c.route,'planned':bool(note),'path':[ptxy(q) for q in c.cells]})
    if done: ed.log.append({'op':'route_first_extend','links':done,'tiles':used})
    return done


def diagonal_repair(ed,max_tiles=64):
    """A diagonal pair alone does not prove the two roads should meet."""
    g=source(ed); added=0; r=roads(ed.grid)
    for dy,dx in ((1,1),(1,-1)):
        for y,x in zip(*np.where(r)):
            a=int(y),int(x); b=a[0]+dy,a[1]+dx
            if added>=max_tiles: break
            if not inmap(b,r.shape) or not r[b]: continue
            opts=((a[0]+dy,a[1]),(a[0],a[1]+dx))
            if any(r[p] for p in opts): continue
            for p in opts:
                if not g.has_path([a,p,b]) or not legal(ed,p,True) or touch_roads(r,p,{a,b}): continue
                saved=snapshot(ed); half=bridge_bad(ed) if ed.terrain[p]==2 else 0
                paint(ed,[p])
                if ed.terrain[p]==2 and bridge_bad(ed)>half:
                    restore(ed,saved); continue
                r[p]=True; added+=1; break
    if added: ed.log.append({'op':'route_first_diagonal','tiles':added})
    return added


def component_count(r): return int(nd.label(r,structure=CROSS)[1])


def _edge_link(ed,arr,root,goals,r,limit):
    """root 도로에서 출발해 `arr` 의 실제 edge 만 따라 goal 컴포넌트에 닿는 최단 경로.
    limit 은 이 탐색의 최대 걸음 수다(정확 edge 는 깊게, 1칸 지터 정렬은 짧게).
    """
    shape=r.shape
    frontier=root&(arr!=0)&nd.binary_dilation(~root,structure=CROSS)
    seeds=[(int(y),int(x)) for y,x in zip(*np.where(frontier))]
    if not seeds: return None
    q=deque(seeds); parent={p:None for p in seeds}; depth={p:0 for p in seeds}
    while q:
        p=q.popleft(); d=depth[p]
        if d>=limit: continue
        for k,z in neighbors(p,shape):
            if z in parent or not (int(arr[p])&(1<<k)) or root[z]: continue
            if not r[z] and not legal(ed,z,True): continue
            if r[z] and not goals[z]: continue
            parent[z]=p; depth[z]=d+1
            if goals[z]:
                path=[]; cur=z
                while cur is not None: path.append(cur); cur=parent[cur]
                return path[::-1]
            q.append(z)
    return None


def connect_components(ed,max_gap=8,target=None):
    """Search actual ordered raster edges, never a distance-dilated corridor.
    Exact edges first; when the map's thinned centre line sits one cell off the raw
    raster, the same edge set is retried under ONE uniform translation (JITTER_OFFSETS).
    The translation cannot invent an edge: a gap in the raw source stays a gap. Long
    real links are allowed; short off-source links are endpoint-forward only.
    Preserve every component for review instead of joining sideways.
    """
    g=source(ed); done=[]
    if hasattr(ed,'cross'): ed.cross_evidence=(ed.cross|ed.connect_cross).copy()
    shifted_cache={}
    def arr_for(off):
        if off not in shifted_cache: shifted_cache[off]=shifted(g.edges,off)
        return shifted_cache[off]
    offsets=((0,0),)+jitter_offsets(ed)
    for _ in range(40):
        r=roads(ed.grid); lab,n=nd.label(r,structure=CROSS)
        if n<=1: break
        sizes=np.bincount(lab.ravel()); sizes[0]=0; root=lab==int(np.argmax(sizes))
        goals=r&~root
        if target is not None: goals &= np.asarray(target,dtype=bool)
        if not goals.any(): break
        found=None
        for off in offsets:
            limit=900 if off==(0,0) else JITTER_STEPS
            path=_edge_link(ed,arr_for(off),root,goals,r,limit)
            if not path: continue
            if off!=(0,0) and not g.has_path(path,shift=1): continue
            found=(off,path); break
        if not found: break
        off,path=found; cells=[p for p in path if not r[p]]
        if not cells: break
        saved=snapshot(ed); bad=bridge_bad(ed)
        paint(ed,cells)
        if component_count(roads(ed.grid))>=n or bridge_bad(ed)>bad:
            restore(ed,saved); break
        done.append({'kind':'source_graph' if off==(0,0) else 'source_graph_jitter','tiles':len(cells),
                     'offset':list(off),'from':ptxy(path[0]),'to':ptxy(path[-1])})
    # Recover only an actual forward gap. Targeted requests may not touch a
    # different island; use the separate whole-route selection if unresolved.
    if component_count(roads(ed.grid))>1 and target is None and max_gap:
        done.extend(extend(ed,0,min(MAX_VIRTUAL,int(max_gap))))
    return done


def bbox(path):
    y,x=zip(*path); return [int(min(x)),int(min(y)),int(max(x)),int(max(y))]

def shortcut_audit(ed):
    """Trace short graph edges and short approach elbows at real raster junctions.
    A rung connects long parallel axes with a nearly perpendicular short edge.
    A hook turns across to a neighboring parallel road within <=8 cells.
    Mapped exact/consistently shifted paths are distinguished from unsupported
    ones. Never infer the crossing from a fat proximity mask.
    """
    r=roads(ed.grid); deg=degrees(r); g=source(ed); ring=facility_ring(ed)
    found={}
    def leg(p,q):
        z=walk(r,p,q,limit=LEG+4)
        if len(z)<LEG+1: return None
        return direction(p,z[min(LEG,len(z)-1)])
    def add(path,kind):
        if len(path)<2 or any(ring[p] or border(p,r.shape) for p in path): return
        # 7차: 교량(81)을 지나는 경로는 횡단이지 옆 연결이 아니다. 81 은 물 위에서만 칠해지고
        # (paint: terrain 2 → 81) 원자료 edge 또는 실제 횡단 근거가 있을 때만 생기므로, 두 강변
        # 도로를 잇는 짧은 다리는 이 검사의 대상이 아니다(짧은 물길 횡단이 rung 처럼 보인다).
        # 마른 땅의 옆 연결은 그대로 검사한다.
        if any(int(ed.grid[p])==81 for p in path): return
        key=min(tuple(path),tuple(path[::-1]))
        if key in found: return
        mapped=g.has_path(path,shift=1) or g.follows(path,shift=1,tolerance=1)
        found[key]={'kind':kind,'mapped':bool(mapped),'tiles':len(path)-1,'bbox':bbox(path),'path':[ptxy(p) for p in path]}
    for y,x in zip(*np.where(r&(deg>=3))):
        j=int(y),int(x); ns=[q for _,q in neighbors(j,r.shape) if r[q]]
        for first in ns:
            chain=walk(r,j,first,MAX_RUNG+LEG+3)
            other=[v for q in ns if q!=first for v in [leg(j,q)] if v is not None]
            if not other: continue
            # A short edge between two junctions, both with parallel long legs.
            end=chain[-1]; c=direction(j,end)
            if 1<=len(chain)-1<=MAX_RUNG and deg[end]>=3:
                dest=[v for _,q in neighbors(end,r.shape) if r[q] and q!=chain[-2] for v in [leg(end,q)] if v is not None]
                if any(abs(dot(a,b))>=.85 and abs(dot(a,c))<=.5 and abs(dot(b,c))<=.5 for a in other for b in dest): add(chain,'parallel_rung')
            # A short L-shaped final approach into a parallel road.
            elbows=[]
            for k in range(1,min(MAX_RUNG,len(chain)-LEG-1)+1):
                c=direction(j,chain[k]); tail=direction(chain[k],chain[k+LEG])
                if c is None or tail is None: continue
                if np.linalg.norm(np.subtract(chain[k+LEG],chain[k]))<LEG*.65: continue
                if abs(dot(c,tail))<=.45 and any(abs(dot(tail,a))>=.85 and abs(dot(c,a))<=.55 for a in other):
                    # Locate the elbow, not the first cell that looks sideways.
                    elbows.append((abs(dot(c,tail)),-k,k))
            if elbows: add(chain[:min(elbows)[2]+1],'side_hook')
    return list(found.values())


def route_coverage(ed,r=None,radius=8):
    """Count contiguous missing source runs, rather than allowing an arbitrary
    aggregate %. An accidental cut of a selected route stays visible here.
    The one recorded exception is a dead-end tip that the end resolver removed on
    purpose (`end_pruned`): the tip is logged tile by tile and its count is reported
    as pruned_route_tiles, so a route can never quietly lose a middle section.
    Route masks are still a geometric proxy, not a proof of OSM topology.
    """
    r=roads(ed.grid) if r is None else r
    d=nd.distance_transform_edt(~r) if r.any() else np.full(r.shape,1e6)
    tips=getattr(ed,'end_pruned',None)
    if tips is None or getattr(tips,'shape',None)!=r.shape: tips=np.zeros(r.shape,bool)
    results=[]; missing=0; total=0; pruned=0
    for ident,(mask,name) in getattr(ed,'route_footprints',{}).items():
        mask=np.asarray(mask,bool); total+=int(mask.sum())
        absent=mask&(d>radius)&~ed.facility
        pruned+=int((absent&tips).sum())
        absent=absent&~tips
        missing+=int(absent.sum())
        lab,n=nd.label(absent,structure=np.ones((3,3),bool))
        if not n: continue
        sizes=np.bincount(lab.ravel()); sizes[0]=0
        for k in np.flatnonzero(sizes>=8):
            yy,xx=np.where(lab==k)
            results.append({'id':str(ident),'name':str(name),'missing_tiles':int(sizes[k]),'bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]})
    return {'missing':missing,'total':total,'runs':results,'pruned_tips':pruned}


def bad_ends(ed):
    r=roads(ed.grid); deg=degrees(r); ring=facility_ring(ed)
    return [(int(y),int(x)) for y,x in zip(*np.where(r&(deg<=1)&~ring)) if not border((y,x),r.shape)]


def selected_support(ed,cells,radius=1):
    # Conservative: do not prune within one tile of a selected source line.
    # 계획 보정으로 그린 셀(문제 B)도 같은 보호를 받는다.
    mask=getattr(ed,'plan_protected',None)
    if mask is not None and getattr(mask,'shape',None)==ed.grid.shape:
        for y,x in cells:
            if mask[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1].any(): return True
    for f,_ in getattr(ed,'route_footprints',{}).values():
        for y,x in cells:
            if f[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1].any(): return True
    return False


def erase(ed,cells):
    for p in cells:
        ed.grid[p]=ed.terrain[p]
        if hasattr(ed,'required_road'): ed.required_road[p]=False
        if hasattr(ed,'pruned'): ed.pruned[p]=True


def prune(ed,max_tiles=None,min_length=1):
    """Only unselected, short dry stubs. Long main-route ends stay unresolved.
    세선화가 남긴 고립 1칸(deg 0)은 어떤 재연결로도 이을 수 없고 TEST_PLAN 이 금지하는
    '고립된 단일 셀'이므로, 근거 보호(선택 footprint·계획 보정) 밖일 때만 지운다.
    """
    cap=64 if max_tiles is None else max(0,int(max_tiles)); done=[]; used=0
    ring=facility_ring(ed)
    removed=[]; kept=[]
    for p in bad_ends(ed):
        r=roads(ed.grid); deg=degrees(r)
        if not r[p]: continue
        if deg[p]==0:
            if (ed.terrain[p]!=0 and ed.grid[p]!=82) or ring[p]: continue
            if selected_support(ed,[p]): kept.append(p); continue
            erase(ed,[p]); removed.append(p); continue
        if deg[p]!=1: continue
        chain=walk(r,p,limit=5)
        cells=chain[:-1]
        if not min_length<=len(cells)<=4 or deg[chain[-1]]<3 or used+len(cells)>cap: continue
        if any(ed.grid[q]!=8 or ed.terrain[q]!=0 or ring[q] for q in cells) or selected_support(ed,cells): continue
        erase(ed,cells); used+=len(cells); done.append({'from':ptxy(p),'junction':ptxy(chain[-1]),'tiles':len(cells)})
    if done: ed.log.append({'op':'prune_dead_ends','branches':done,'removed':len(done),'tiles':used,'not_pruned':[]})
    if removed:
        ed.log.append({'op':'prune_isolated_cells','removed':len(removed),'cells':[ptxy(p) for p in removed],
                       'kept_selected':[ptxy(p) for p in kept]})
    return done


def road_chains(r):
    """4-연결 도로망을 교차로(차수≠2) 사이의 사슬로 나눈다. 순수 순환은 마지막에 모은다."""
    deg=degrees(r); shape=r.shape; seen=set(); out=[]
    def step_list(p):
        return [q for _,q in neighbors(p,shape) if r[q]]
    def walk(a,b):
        path=[a,b]; prev,cur=a,b
        while deg[cur]==2:
            nxt=[q for q in step_list(cur) if q!=prev]
            if len(nxt)!=1: break
            prev,cur=cur,nxt[0]; path.append(cur)
        return path
    for y,x in zip(*np.where(r&(deg!=2))):
        p=(int(y),int(x))
        for q in step_list(p):
            if (p,q) in seen: continue
            path=walk(p,q)
            for a,b in zip(path,path[1:]):
                seen.add((a,b)); seen.add((b,a))
            out.append(path)
    rest={(int(y),int(x)) for y,x in zip(*np.where(r))}-{c for ch in out for c in ch}
    while rest:
        a=min(rest); path=[a]; prev=None; cur=a
        while True:
            nxt=[q for q in step_list(cur) if q!=prev]
            if not nxt: break
            prev,cur=cur,nxt[0]; path.append(cur)
            if cur==a: break
        rest.difference_update(path); out.append(path)
    return out


def turn_count(path):
    """경로의 방향 전환 횟수(같은 방향 연속 구간 수 - 1). 0 이면 완전한 직선."""
    dirs=[(b[0]-a[0],b[1]-a[1]) for a,b in zip(path,path[1:])]
    return sum(1 for a,b in zip(dirs,dirs[1:]) if a!=b)


def _straight_to(out,along,end):
    """out[-1] 과 같은 줄(level)에서 `along` 축 방향으로 end 까지 직선을 긋는다."""
    pos=out[-1]; s=1 if end>pos[along] else -1
    for _ in range(abs(end-pos[along])):
        pos=(pos[0]+(s if along==0 else 0),pos[1]+(s if along==1 else 0))
        out.append(pos)
    return out


def _jog_to(out,fixed,level):
    """`fixed` 축 방향으로 level 까지 90도 직각 한 번(1~3칸). level 을 옮기는 유일한 방법이다."""
    pos=out[-1]; d=level-pos[fixed]
    if not d: return out
    s=1 if d>0 else -1
    for _ in range(abs(d)):
        pos=(pos[0]+(s if fixed==0 else 0),pos[1]+(s if fixed==1 else 0))
        out.append(pos)
    return out


def linear_runs(cells,apart=LINEAR_APART,look=LINEAR_LOOK):
    """한 사슬을 [긴 직선] + [1~3칸 직각] 으로 다시 그린다(양 끝 고정).

    수평(또는 거의 수직) level 을 **유지한 채** 그 level 에서 `apart` 칸 안에 있는 원본 셀을
    최대한 길게 흡수해 하나의 긴 직선으로 긋고, level 이 어긋나는 곳에서만 1~3칸
    **직각 한 번**으로 level 을 옮긴다. 그래서 `3~5칸마다 1칸씩` 흔들리던 완만한 기울기가
    `5칸 직선 → 1칸 → 5칸 → 1칸`(분산)이 아니라 `긴 직선 → 2칸 직각 → 긴 직선` 이 된다.
    같은 규칙이 거의 수직 구간에도 그대로 적용된다(대칭).
    진행 축은 앞쪽 `look` 칸을 보고 정하므로 짧은 흔들림에 축이 바뀌지 않고,
    옆/앞 비가 LINEAR_RATIO_MAX 를 넘는 진짜 대각선은 원래 계단을 유지한다.
    """
    n=len(cells)
    if n<3: return list(cells)
    out=[cells[0]]; i=0; guard=0
    while i<n-1 and guard<4*n:
        guard+=1
        j=min(n-1,i+look)
        dy=cells[j][0]-cells[i][0]; dx=cells[j][1]-cells[i][1]
        ady,adx=abs(dy),abs(dx)
        if max(ady,adx)==0 or min(ady,adx)/float(max(ady,adx))>LINEAR_RATIO_MAX:
            # 진짜 대각선은 4-연결에서 정규 계단이 가장 곱은 선이다: 그대로 따라간다.
            out+=digital_line(out[-1],cells[i+1])[1:]
            i+=1
            continue
        vertical=ady>adx
        fixed=1 if vertical else 0          # 고정하는 좌표(세로 진행이면 x, 가로 진행이면 y)
        along=1-fixed                       # 진행하는 좌표
        base=out[-1][fixed]                 # 지금의 직선 level 을 유지한다
        k=i+1; last=i
        while k<n and abs(cells[k][fixed]-base)<=apart:
            last=k; k+=1
        # 이 level 로 흡수할 칸이 직선으로 볼 만큼 없으면(45도 대각선·급한 꺾임)
        # level 을 원본 쪽으로 한 칸 옮기거나 원래 계단을 그대로 따라간다.
        if last-i<LINEAR_RUN_MIN:
            d=cells[i+1][fixed]-base
            if d and abs(d)<=LINEAR_STEP_MAX:
                out=_jog_to(out,fixed,base+d)
            else:
                out+=digital_line(out[-1],cells[i+1])[1:]
                i+=1
            continue
        # ① 이 level 에서 축 방향 긴 직선(완만한 기울기는 여기서 흡수된다)
        out=_straight_to(out,along,cells[last][along])
        i=last
    if out[-1]!=cells[-1]:
        # 마지막 한 칸: 작은 차이면 직각 하나로, 아니면 원본 계단을 따라 붙인다.
        dy=cells[-1][0]-out[-1][0]; dx=cells[-1][1]-out[-1][1]
        if abs(dy)<=LINEAR_STEP_MAX and abs(dx)<=LINEAR_STEP_MAX:
            out=_jog_to(out,0,cells[-1][0])
            out=_straight_to(out,1,cells[-1][1])
        else:
            out+=digital_line(out[-1],cells[-1])[1:]
    return out


def linear_commit(ed,cells,new):
    """한 구간만 원자적으로 다시 그린다. 새 셀은 마른 땅, 기존 다른 도로와 새 접촉 없음.
    양 끝(교차로·보호 셀에 붙는 셀)은 그대로 두므로 연결성과 열린 끝은 바뀌지 않는다.
    """
    if not new or len(new)<2 or new[0]!=cells[0] or new[-1]!=cells[-1]: return False
    if len(set(new))!=len(new): return False
    r=roads(ed.grid); shape=ed.grid.shape
    if any(not r[p] for p in cells): return False
    if any(not inmap(p,shape) for p in new): return False
    if any(abs(a[0]-b[0])+abs(a[1]-b[1])!=1 for a,b in zip(new,new[1:])): return False
    mask=r.copy()
    for p in cells: mask[p]=False
    ring=facility_ring(ed)
    for p in new[1:-1]:
        if int(ed.terrain[p])!=0 or int(ed.grid[p]) not in (0,8): return False
        if ed.facility[p] or ring[p] or mask[p]: return False
        for _,q in neighbors(p,shape):
            if mask[q]: return False        # 다른 도로에 새로 닿으면 옆 연결(지름길)이 될 수 있다
    for p in cells:
        ed.grid[p]=ed.terrain[p]; ed.required_road[p]=False
    for p in new:
        ed.grid[p]=8; ed.required_road[p]=True
    return True


def _linear_pass(ed,skip=()):
    """정리 단계 한 번. skip 에 든 상자(교차로 옆 연결이 생긴 곳)는 건드리지 않는다."""
    r=roads(ed.grid)
    if not r.any(): return []
    shape=ed.grid.shape; ring=facility_ring(ed)
    def fixed(p):
        if p[0] in (0,shape[0]-1) or p[1] in (0,shape[1]-1): return True
        return int(ed.grid[p])!=8 or int(ed.terrain[p])!=0 or bool(ed.facility[p] or ring[p])
    def skipped(cells):
        y0=min(p[0] for p in cells)-1; y1=max(p[0] for p in cells)+1
        x0=min(p[1] for p in cells)-1; x1=max(p[1] for p in cells)+1
        return any(not (y1<a or y0>b or x1<c or x0>d) for a,b,c,d in skip)
    applied=[]
    for chain in road_chains(r):
        parts=[]; cur=[]
        for p in chain:
            if fixed(p):
                if len(cur)>=2: parts.append(cur)
                cur=[]
            else: cur.append(p)
        if len(cur)>=2: parts.append(cur)
        for cells in parts:
            if len(cells)>=LINEAR_EDGE*2+LINEAR_MIN:
                head=list(cells[:LINEAR_EDGE]); core=cells[LINEAR_EDGE:-LINEAR_EDGE]; tail=list(cells[-LINEAR_EDGE:])
                new=head+list(linear_runs(core))+tail
            elif len(cells)>=LINEAR_MIN:
                new=list(linear_runs(cells))
            else: continue
            if new==cells or skipped(cells): continue
            # 9차: 더 곧아지는 구간만 바꾼다. 꺾임이 줄지 않는 재작성은 버린다 — 이 규칙이
            #  정리 패스를 여러 번 돌려도 지도가 조금씩 밀리지 않게 하는 고정점이다.
            if turn_count(new)>turn_count(cells): continue
            if linear_commit(ed,cells,new):
                applied.append((cells,new)); r=roads(ed.grid)
    return applied


def _linear_state(ed):
    """정리 전후 비교용 최소 상태: 옆 연결·열린 끝·연결성·노선 누락."""
    links=[x for x in shortcut_audit(ed) if not x['mapped']]
    cov=route_coverage(ed,roads(ed.grid),8)
    return {'unsupported':len(links),'open_ends':len(bad_ends(ed)),
            'components':component_count(roads(ed.grid)),
            'missing_runs':len(cov['runs']),'missing':cov['missing'],'issues':links}


def linearize_roads(ed):
    """도로 인식(중심선 세선화) 직후: 대각선·지그재그를 직선 + 짧은 직각으로 보정.
    교량·터널·물·시설·지도 경계 셀은 고정점으로 두고 그 사이의 마른 땅 구간만 다시 그린다.
    한 번에 하나씩 원자적으로 적용하고, 정리 때문에 새 옆 연결(지름길)이 생기면 그 자리를
    빼고 다시 한 번만 시도한다. 그래도 검사가 나빠지면 정리 전체를 되돌린다(검사 기준 유지).
    auto() 한 번에 최대 LINEAR_PASS_MAX 회(세선화 직후 1 + 잇기·정리 뒤 1) 돈다 — 뒤 패스가
    잇기/막다른가지 정리가 새로 남긴 1칸 흔들림을 마저 편다. 더 곧아지는 구간만 바꾸고
    (turn_count 가 늘면 거부) 이미 편 지도에서는 아무것도 바꾸지 않으므로 반복해도 멱등이다.
    """
    used=int(getattr(ed,'_rf_linearize_passes',0))
    if used>=LINEAR_PASS_MAX: return {'runs':0,'skipped':True}
    saved_grid=ed.grid.copy(); saved_req=ed.required_road.copy(); saved_log=len(ed.log)
    base=_linear_state(ed)
    skip=[]; applied=[]; attempt=0
    stats={'runs':0,'tiles_in':0,'tiles_out':0,'moved':0,'rolled_back':False}
    while attempt<2:
        attempt+=1
        applied=_linear_pass(ed,skip)
        repair_shortcuts(ed,respect_plan=False)
        now=_linear_state(ed)
        if now['unsupported']<=base['unsupported'] and now['open_ends']<=base['open_ends'] \
           and now['components']<=base['components'] and now['missing_runs']<=base['missing_runs']:
            stats.update({'runs':len(applied),'tiles_in':sum(len(c) for c,_ in applied),
                          'tiles_out':sum(len(n) for _,n in applied),
                          'moved':sum(len({p for p in c if p not in set(n)}) for c,n in applied)})
            ed._rf_linearized=True
            ed._rf_linearize_passes=used+1
            if stats['runs']:
                ed.log.append({'op':'route_first_linearize',**stats})
            return stats
        # 나빠진 곳: 새 옆 연결이 생긴 자리를 건드리지 않고 다시 시도한다.
        bad=[(min(p[0] for p in [(y,x) for x,y in i['path']]),
              max(p[0] for p in [(y,x) for x,y in i['path']]),
              min(p[1] for p in [(y,x) for x,y in i['path']]),
              max(p[1] for p in [(y,x) for x,y in i['path']])) for i in now['issues']][:8]
        ed.grid[:]=saved_grid; ed.required_road[:]=saved_req
        del ed.log[saved_log:]
        if not bad: break
        skip=bad
    ed.grid[:]=saved_grid; ed.required_road[:]=saved_req
    del ed.log[saved_log:]
    stats['rolled_back']=True
    ed.log.append({'op':'route_first_linearize','rolled_back':True,'reason':'linearize would worsen the audit'})
    return stats


def repair_shortcuts(ed,respect_plan=True):
    """Remove unsupported short side connector only transactionally. If this
    exposes a true road end, try to restore its route; never cut a long axis.
    If no safe repair exists leave the problem visible to the hard audit.
    `respect_plan=False` is used after the end resolver has already settled every
    end: a rung inside a selected footprint is then judged by the same
    transactional checks (components, new ends, route coverage, re-audit) instead
    of being skipped because a selected route runs over its cells.
    """
    done=[]
    for issue in shortcut_audit(ed):
        if issue['mapped']: continue
        path=[(p[1],p[0]) for p in issue['path']]; cells=path[1:-1]
        if not cells or any(ed.grid[p]!=8 or ed.terrain[p]!=0 for p in cells): continue
        if respect_plan and selected_support(ed,cells,radius=0): continue
        # Evaluate the fixed same named source plan before/after.
        r=roads(ed.grid); count=component_count(r); ends=set(bad_ends(ed)); cov=route_coverage(ed,r,3)['missing']; saved=snapshot(ed)
        if any(not r[p] for p in path): continue
        erase(ed,cells)
        for p in (path[0],path[-1]):
            if p in bad_ends(ed):
                c=propose(ed,p); commit_extension(ed,p,c)
        after=roads(ed.grid); newends=set(bad_ends(ed))
        if component_count(after)>count or newends-ends or route_coverage(ed,after,3)['missing']>cov or any(not x['mapped'] and x['path']==issue['path'] for x in shortcut_audit(ed)):
            restore(ed,saved); continue
        done.append(issue)
    if done: ed.log.append({'op':'route_first_remove_shortcuts','issues':done})
    return done


def audit(ed):
    r=roads(ed.grid); links=shortcut_audit(ed); bad=[x for x in links if not x['mapped']]
    # Detailed offsets are included but bounded for AI input.
    cov=route_coverage(ed,r,8); nearcov=route_coverage(ed,r,3); ends=bad_ends(ed)
    plan=list(getattr(ed,'plan_corrections',[]) or [])
    return {'version':POLICY_VERSION,'source_edges_available':bool(source(ed).edges.any()),
            'unsupported_short_links':len(bad),'mapped_short_links':len(links)-len(bad),
            'open_ends':len(ends),'open_end_points':[ptxy(p) for p in ends[:24]],
            'plan_corrections':plan[:12],'plan_correction_tiles':sum(int(x.get('added_tiles',0)) for x in plan),
            'missing_route_runs':len(cov['runs']),'missing_route_cells':cov['missing'],
            'pruned_route_tiles':int(cov.get('pruned_tips',0)),
            'source_route_cells':cov['total'],'missing_within_3_tile_tolerance':nearcov['missing'],
            'issues':bad[:24],'route_gaps':cov['runs'][:24],
            'road_components':component_count(r),'road_tiles':int(r.sum())}


def apply_plan_corrections(plan,corrections,catalog_ids=()):
    """문제 B: 원자료 edge 로 확인한 같은 이름 본선 구간을 계획 JSON 에도 반영한다.
    카탈로그 ID 가 있는(계획에 올릴 수 있는) 도로만 더하고, 실제로 그린 타일은 바꾸지 않는다.
    반환: (plan, 실제로 더한 ID 목록).
    """
    known={str(i) for i in catalog_ids}
    plan=copy.deepcopy(plan) if corrections else plan
    have={str(x.get('id')) for x in plan.get('roads',[])}
    added=[]
    for c in corrections or ():
        for ident in c.get('catalog_ids') or ():
            ident=str(ident)
            if ident in known and ident not in have:
                plan.setdefault('roads',[]).append({'id':ident,'width':1})
                have.add(ident); added.append(ident)
    return plan,added


def install(Editor):
    """Surgical adapter for 2.2.2. Existing facility/river/AI/HTML engine kept.
    The installer adds only a bottom-of-file call, not a stale file replacement.
    """
    if getattr(Editor,'_route_first_installed',False): return
    required=('auto','metrics','local','link_components','close_open_ends','close_short_gaps','short_gap_ends','extend_ends','prune_dead_ends','trim_short_stubs')
    absent=[k for k in required if not hasattr(Editor,k)]
    if absent: raise RuntimeError('route-first integration incompatible: '+', '.join(absent))
    old_auto,old_metrics,old_local,old_clone=Editor.auto,Editor.metrics,Editor.local,Editor.clone
    old_thin=getattr(Editor,'thin_to_centerline',None)
    def thin_to_centerline(self,*a,**k):
        # 6차: 지터 재연결은 세선화 뒤에만 유효한 근거다. 세선화가 실제로 돌았다는 사실을
        # 편집기에 표시해 jitter_offsets() 가 그 뒤부터 1칸 정렬을 쓰게 한다.
        r=old_thin(self,*a,**k)
        self._rf_thinned=True
        return r
    def clone(self):
        z=old_clone(self)
        # The upstream clone shallow-copies crossing and some auxiliary arrays.
        # A rejected transaction must not mutate the previous editor.
        for k,v in vars(self).items():
            if isinstance(v,np.ndarray): setattr(z,k,v.copy())
        for k in ('plan_corrections',):
            if hasattr(self,k): setattr(z,k,copy.deepcopy(getattr(self,k)))
        return z
    def links(self,max_gap=8,target=None): return connect_components(self,max_gap,target)
    def close(self,max_span=16,max_links=None,direction_cos=0.0,straight_cos=.3,straight_after=6):
        return extend(self,min(MAX_SOURCE,max(0,int(max_span))),0,max_links)
    def short(self,max_gap=6,budget=None,direction_cos=-1.0):
        return extend(self,0,min(MAX_VIRTUAL,max(0,int(max_gap))),budget)
    def extend_ends(self,max_fraction=.5,min_length=4,window=20,max_extension=48,budget=None,angles=(0,-4,4,-8,8)):
        # L/2 no longer blocks recovery of an actual road. Virtual limit is
        # fixed at 8 independent of caller's request. Legacy args kept for API.
        return extend(self,min(MAX_SOURCE,max(0,int(max_extension))),MAX_VIRTUAL,budget)
    def short_ends(self,max_gap=6):
        # Diagnostics only for a VALID forward gap, never the nearest road.
        result=[]
        for p in bad_ends(self):
            c=propose(self,p,0,min(MAX_VIRTUAL,max_gap))
            if c: result.append([*ptxy(p),len(c.cells)])
        return result
    def trim(self,*args,**kwargs):
        # Old respect_source=False calls cannot cut a selected main corridor.
        # Same safe pruning rules, return count for legacy call sites.
        return sum(z['tiles'] for z in prune(self))
    def auto(self,*args,**kwargs):
        # 9차: 정리 패스 상한은 auto() 호출 단위다. 세선화 직후 1회(edit_engine.auto 안) +
        # 잇기·막다른가지 정리 뒤 1회(아래) — 호출이 끝나면 초기화되어 다음 auto() 에서 다시 돈다.
        self._rf_linearize_passes=0
        result=old_auto(self,*args,**kwargs)
        extend(self); repair_shortcuts(self); prune(self)
        # 7차: 위 pass 들이 남긴 열린 끝을 근거 연결·물 횡단·교차로 되돌리기로 정리한다.
        resolve_ends(self)
        # 9차: 잇기·정리 패스가 새로 남긴 1칸 흔들림을 마저 편다(같은 검사·되돌림 규칙).
        linearize_roads(self)
        return result
    def local(self,action):
        if action.get('op')=='draw_road':
            # Explicit AI coordinates were a second route to fake side links.
            # It can request directed repairs or select whole actual roads.
            raise ValueError('route-first: draw_road disabled; use close_ends, extend_ends, connect_component or select named road')
        saved={k:(v.copy() if isinstance(v,np.ndarray) else copy.deepcopy(v)) for k,v in vars(self).items() if isinstance(v,np.ndarray) or k in ('airports','details','notes','log','initial_errors')}
        pre=audit(self)
        try:
            result=old_local(self,action); post=audit(self)
            if post['unsupported_short_links']>pre['unsupported_short_links'] or post['missing_route_runs']>pre['missing_route_runs']:
                raise ValueError('route-first: local edit introduced a side shortcut or lost a named route')
            return result
        except Exception:
            for k,v in saved.items(): setattr(self,k,v)
            raise
    def metrics(self):
        m=old_metrics(self); a=audit(self); m['road_continuity']=a
        m['open_road_ends']=a['open_ends']
        errors=list(m.get('errors',[]))
        if (a['road_tiles'] or getattr(self,'continuity_selected',())) and not a['source_edges_available']: errors.append('route-first: raw road edge evidence unavailable')
        if a['road_components']!=1 and (a['road_tiles'] or getattr(self,'continuity_selected',())): errors.append('route-first: expected one connected road network')
        if a['unsupported_short_links']: errors.append('route-first: unsupported lateral road links: '+str(a['unsupported_short_links']))
        if a['open_ends']: errors.append('route-first: unallowed road ends: '+str(a['open_ends']))
        if a['missing_route_runs']: errors.append('route-first: selected route missing runs: '+str(a['missing_route_runs']))
        m['errors']=list(dict.fromkeys(errors)); return m
    Editor.link_components=links; Editor.close_open_ends=close; Editor.close_short_gaps=short
    Editor.extend_ends=extend_ends; Editor.short_gap_ends=short_ends; Editor.prune_dead_ends=prune
    Editor.linearize_roads=linearize_roads
    Editor.thin_to_centerline=thin_to_centerline if old_thin is not None else old_thin
    Editor.trim_short_stubs=trim; Editor.link_diagonal_touches=diagonal_repair; Editor.auto=auto; Editor.local=local; Editor.metrics=metrics; Editor.clone=clone
    Editor._route_first_installed=True
