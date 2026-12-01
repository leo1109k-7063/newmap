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

POLICY_VERSION = 'route-first-1.0'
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
# Only straight dry-land abstractions may use unrecorded edges. Actual roads
# can curve; source-backed paths require a sequence of edges, not a union mask.
DRIVABLE = {'motorway','trunk','primary','secondary','tertiary','unclassified',
            'residential','living_street','service','motorway_link','trunk_link',
            'primary_link','secondary_link','tertiary_link'}
PROMPT = '''Route continuity is a HARD condition, not a density trick. Preserve each chosen named road's full main alignment and its natural heading. Follow a real source edge path first. Never join an end sideways to a nearby parallel road merely to hide a dead end. A short invented extension is at most 8 new dry-land tiles, forward within 30 degrees of the last 10–20 tiles (quantized staircase permitted); no invented crossing or tunnel. A genuine mapped curve or junction may be retained. No deletion of a selected main route just to pass endpoint checks. If blocked, select an entire actual connecting named road, restore its real path or leave REVIEW_REQUIRED. The fixed density band is not permission to invent roads. road_continuity contains exact offending coordinates and counts. Do not use draw_road to bypass the constrained route repair.''' 


def roads(g): return np.isin(g, ROAD)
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
    def add_path(self,path,ident=None):
        arr=None
        if ident is not None:
            key=str(ident)
            if key not in self.named: self.named[key]=np.zeros(self.shape,np.uint8)
            arr=self.named[key]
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
            index=self._chain_index
            for p in seq: index.setdefault(p,set()).add(cid)
    def add_geometry(self,g,ident=None):
        if g is None or g.is_empty: return
        if g.geom_type not in ('LineString','LinearRing'):
            for sub in getattr(g,'geoms',()): self.add_geometry(sub,ident)
            return
        # geometry already clipped to frame by caller. Use original vertices.
        H,W=self.shape
        cells=[(min(H-1,max(0,math.floor(y))),min(W-1,max(0,math.floor(x)))) for x,y,*_ in g.coords]
        for a,b in zip(cells,cells[1:]): self.add_path(digital_line(a,b),ident)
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


def build_evidence(groups,rest,frame,geom,shape=(500,500)):
    graph=SourceGraph(shape)
    def add(e,ident=None):
        tags=e.get('tags',{}); h=tags.get('highway')
        if h not in DRIVABLE or tags.get('access') in ('no','private') or tags.get('motor_vehicle') in ('no','private') or tags.get('service') in ('parking_aisle','driveway'): return
        g=geom(e,frame)
        if g is not None: graph.add_geometry(g.intersection(frame.domain),ident)
    for ident,group in groups.items():
        if group.get('kind')=='road':
            for e,_ in group.get('elements',()): add(e,ident)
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
        return bool(getattr(ed,'connect_cross',ed.cross)[p] or ed.cross[p])
    if int(ed.terrain[p])==3:
        return True # only reached via a raw mapped edge; 82 iff underlying mountain
    return False

def touch_roads(r,p,ignore): return [q for _,q in neighbors(p,r.shape) if r[q] and q not in ignore]

@dataclass(frozen=True)
class Extension:
    cells: tuple  # new cells only
    hit: tuple   # actual road or border/facility access
    kind: str
    route: str|None=None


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
    if v is None: return None
    g=source(ed)
    if max_source>0:
        for not_exact,_,ident,arr in route_matches(ed,chain,g):
            candidate=source_extension(ed,start,v,chain,g,max_source,ring,arr,ident,not not_exact)
            if candidate: return candidate
        candidate=source_extension(ed,start,v,chain,g,max_source,ring,g.edges)
        if candidate: return candidate
    return virtual_extension(ed,start,v,chain,min(MAX_VIRTUAL,max(0,max_virtual)),ring) if max_virtual>0 else None


def paint(ed,path):
    for p in path:
        t=int(ed.terrain[p]); code={0:8,2:81,3:82}[t]
        ed.grid[p]=code
        if code==81: ed.cross[p]=True
        if code==82 and hasattr(ed,'mountain'): ed.mountain[p]=True
        if hasattr(ed,'required_road'): ed.required_road[p]=True
        if hasattr(ed,'pruned'): ed.pruned[p]=False


def snapshot(ed):
    return {k:getattr(ed,k).copy() for k in ('grid','cross','mountain','required_road','pruned') if hasattr(ed,k)}
def restore(ed,saved):
    for k,v in saved.items(): getattr(ed,k)[:]=v

def bridge_bad(ed):
    return sum(not a['two_bank'] for a in ed.bridge_audit()) if hasattr(ed,'bridge_audit') else 0

def commit_extension(ed,start,candidate):
    if not candidate or not candidate.cells: return False
    path=(start,)+tuple(candidate.cells)
    if len(set(path))!=len(path) or any(not inmap(p,ed.grid.shape) for p in path): return False
    if any(abs(a[0]-b[0])+abs(a[1]-b[1])!=1 for a,b in zip(path,path[1:])): return False
    real=candidate.kind in ('named_source','source')
    if any(not legal(ed,p,real) for p in candidate.cells): return False
    if real and not source(ed).has_path(path): return False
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
    cap=max(0,int(budget)) if budget is not None else max(48,int(r.sum()*.025))
    for y,x in zip(*np.where(r&(degrees(r)==1)&~ring)):
        p=int(y),int(x)
        if used>=cap: break
        c=propose(ed,p,max_source,max_virtual)
        if c and len(c.cells)<=cap-used and commit_extension(ed,p,c):
            used+=len(c.cells); done.append({'from':ptxy(p),'to':ptxy(c.hit),'tiles':len(c.cells),'kind':c.kind,'route':c.route,'path':[ptxy(q) for q in c.cells]})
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

def connect_components(ed,max_gap=8,target=None):
    """Search actual ordered raster edges, never a distance-dilated corridor.
    Long real links are allowed; short off-source links are endpoint-forward
    only. Preserve every component for review instead of joining sideways.
    """
    g=source(ed); done=[]
    for _ in range(40):
        r=roads(ed.grid); lab,n=nd.label(r,structure=CROSS)
        if n<=1: break
        sizes=np.bincount(lab.ravel()); sizes[0]=0; root=lab==int(np.argmax(sizes))
        goals=r&~root
        if target is not None: goals &= np.asarray(target,dtype=bool)
        if not goals.any(): break
        frontier=root&(g.edges!=0)&nd.binary_dilation(~root,structure=CROSS)
        seeds=[(int(y),int(x)) for y,x in zip(*np.where(frontier))]
        q=deque(seeds); parent={p:None for p in seeds}; depth={p:0 for p in seeds}; hit=None
        while q and hit is None:
            p=q.popleft(); d=depth[p]
            if d>=900: continue
            for k,z in neighbors(p,r.shape):
                if z in parent or not (int(g.edges[p])&(1<<k)) or root[z]: continue
                if not r[z] and not legal(ed,z,True): continue
                if r[z] and not goals[z]: continue
                parent[z]=p; depth[z]=d+1
                if goals[z]: hit=z; break
                q.append(z)
        if hit is None: break
        path=[]; p=hit
        while p is not None: path.append(p); p=parent[p]
        path=path[::-1]; cells=[p for p in path if not r[p]]
        if not cells: break
        saved=snapshot(ed); bad=bridge_bad(ed)
        paint(ed,cells)
        if component_count(roads(ed.grid))>=n or bridge_bad(ed)>bad:
            restore(ed,saved); break
        done.append({'kind':'source_graph','tiles':len(cells),'from':ptxy(path[0]),'to':ptxy(path[-1])})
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
    """No exemption for deliberately pruned main roads. Count contiguous
    missing source runs, rather than allowing an arbitrary aggregate %.
    Route masks are still a geometric proxy, not a proof of OSM topology.
    """
    r=roads(ed.grid) if r is None else r
    d=nd.distance_transform_edt(~r) if r.any() else np.full(r.shape,1e6)
    results=[]; missing=0; total=0
    for ident,(mask,name) in getattr(ed,'route_footprints',{}).items():
        mask=np.asarray(mask,bool); total+=int(mask.sum())
        absent=mask&(d>radius)&~ed.facility; missing+=int(absent.sum())
        lab,n=nd.label(absent,structure=np.ones((3,3),bool))
        if not n: continue
        sizes=np.bincount(lab.ravel()); sizes[0]=0
        for k in np.flatnonzero(sizes>=8):
            yy,xx=np.where(lab==k)
            results.append({'id':str(ident),'name':str(name),'missing_tiles':int(sizes[k]),'bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]})
    return {'missing':missing,'total':total,'runs':results}


def bad_ends(ed):
    r=roads(ed.grid); deg=degrees(r); ring=facility_ring(ed)
    return [(int(y),int(x)) for y,x in zip(*np.where(r&(deg<=1)&~ring)) if not border((y,x),r.shape)]


def selected_support(ed,cells,radius=1):
    # Conservative: do not prune within one tile of a selected source line.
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
    """Only unselected, short dry stubs. Long main-route ends stay unresolved."""
    cap=64 if max_tiles is None else max(0,int(max_tiles)); done=[]; used=0
    ring=facility_ring(ed)
    for p in bad_ends(ed):
        r=roads(ed.grid); deg=degrees(r)
        if not r[p] or deg[p]!=1: continue
        chain=walk(r,p,limit=5)
        cells=chain[:-1]
        if not min_length<=len(cells)<=4 or deg[chain[-1]]<3 or used+len(cells)>cap: continue
        if any(ed.grid[q]!=8 or ed.terrain[q]!=0 or ring[q] for q in cells) or selected_support(ed,cells): continue
        erase(ed,cells); used+=len(cells); done.append({'from':ptxy(p),'junction':ptxy(chain[-1]),'tiles':len(cells)})
    if done: ed.log.append({'op':'prune_dead_ends','branches':done,'removed':len(done),'tiles':used,'not_pruned':[]})
    return done


def repair_shortcuts(ed):
    """Remove unsupported short side connector only transactionally. If this
    exposes a true road end, try to restore its route; never cut a long axis.
    If no safe repair exists leave the problem visible to the hard audit.
    """
    done=[]
    for issue in shortcut_audit(ed):
        if issue['mapped']: continue
        path=[(p[1],p[0]) for p in issue['path']]; cells=path[1:-1]
        if not cells or any(ed.grid[p]!=8 or ed.terrain[p]!=0 for p in cells) or selected_support(ed,cells,radius=0): continue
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
    return {'version':POLICY_VERSION,'source_edges_available':bool(source(ed).edges.any()),
            'unsupported_short_links':len(bad),'mapped_short_links':len(links)-len(bad),
            'open_ends':len(ends),'open_end_points':[ptxy(p) for p in ends[:24]],
            'missing_route_runs':len(cov['runs']),'missing_route_cells':cov['missing'],
            'source_route_cells':cov['total'],'missing_within_3_tile_tolerance':nearcov['missing'],
            'issues':bad[:24],'route_gaps':cov['runs'][:24],
            'road_components':component_count(r),'road_tiles':int(r.sum())}


def install(Editor):
    """Surgical adapter for 2.2.2. Existing facility/river/AI/HTML engine kept.
    The installer adds only a bottom-of-file call, not a stale file replacement.
    """
    if getattr(Editor,'_route_first_installed',False): return
    required=('auto','metrics','local','link_components','close_open_ends','close_short_gaps','short_gap_ends','extend_ends','prune_dead_ends','trim_short_stubs')
    absent=[k for k in required if not hasattr(Editor,k)]
    if absent: raise RuntimeError('route-first integration incompatible: '+', '.join(absent))
    old_auto,old_metrics,old_local,old_clone=Editor.auto,Editor.metrics,Editor.local,Editor.clone
    def clone(self):
        z=old_clone(self)
        # The upstream clone shallow-copies crossing and some auxiliary arrays.
        # A rejected transaction must not mutate the previous editor.
        for k,v in vars(self).items():
            if isinstance(v,np.ndarray): setattr(z,k,v.copy())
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
        result=old_auto(self,*args,**kwargs)
        extend(self); repair_shortcuts(self); prune(self)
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
    Editor.trim_short_stubs=trim; Editor.link_diagonal_touches=diagonal_repair; Editor.auto=auto; Editor.local=local; Editor.metrics=metrics; Editor.clone=clone
    Editor._route_first_installed=True
