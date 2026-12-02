"""Persistent, constrained tile editor. AI supplies data commands, never executable code."""
import collections, copy, heapq, math
import numpy as np
from scipy import ndimage as nd
import build as b
import road_policy as rp
from connectivity import components, orthogonalize, connected_network

ROAD_CODES=[8,81,82]

def roads(g): return np.isin(g,ROAD_CODES)
def water(g): return np.isin(g,[2,81])
def near(m,n=1): return nd.binary_dilation(m,structure=b.CROSS,iterations=n) if n else m.copy()

def four_connect(seq):
    """Keep an eight-neighbour cell sequence (a rounded ray) walkable with four neighbours.
    A diagonal step gets the one orthogonal cell that keeps the line where it was drawn."""
    out=[]
    for c in seq:
        if not out:
            out.append(c); continue
        py,px=out[-1]; cy,cx=c
        if (py,px)==(cy,cx): continue
        while (py,px)!=(cy,cx):
            if abs(cy-py)>=abs(cx-px): py+=1 if cy>py else -1
            else: px+=1 if cx>px else -1
            out.append((py,px))
    return out

def shortest(start,goal,allowed,preferred,max_new=8,limit=400,pad=40):
    """Bounded 4-neighbor path, minimizing invented cells first. No arbitrary water crossing.
    `preferred` cells are real mapped road evidence and cost nothing; only cells outside it
    count against `max_new`, so a long detour along real roads is allowed when necessary.
    """
    if not start.any() or not goal.any(): return []
    # Restrict the search to the neighbourhood of both sides; a real route may exceed the
    # straight-line gap, so the window is padded rather than distance-clipped.
    ys,xs=np.where(start|goal)
    y0=max(0,int(ys.min())-pad); y1=min(start.shape[0],int(ys.max())+pad+1)
    x0=max(0,int(xs.min())-pad); x1=min(start.shape[1],int(xs.max())+pad+1)
    allowed=allowed.copy(); allowed[:y0,:]=False; allowed[y1:,:]=False; allowed[:,:x0]=False; allowed[:,x1:]=False
    start=start & allowed; goal=goal & allowed
    h,w=start.shape; n=h*w
    sf=start.ravel(); gf=goal.ravel(); af=allowed.ravel(); pf=preferred.ravel()
    d=np.full(n,2**30,np.int32); steps=np.full(n,2**30,np.int32); parent=np.full(n,-1,np.int32)
    frontier=start&near(allowed&~start); seeds=np.flatnonzero(frontier.ravel())
    d[seeds]=0; steps[seeds]=0
    heap=[(0,0,int(i)) for i in seeds]; heapq.heapify(heap)
    while heap:
        invented,dist,i=heapq.heappop(heap)
        if (invented,dist)!=(d[i],steps[i]): continue
        if gf[i]:
            path=[]
            while i>=0:
                path.append(divmod(i,w)); i=int(parent[i])
            return path[::-1]
        if dist>=limit: continue
        y,x=divmod(i,w)
        for j in (i-w if y else -1,i+w if y<h-1 else -1,i-1 if x else -1,i+1 if x<w-1 else -1):
            if j<0 or not af[j]: continue
            a=invented+int(not pf[j]); z=dist+1
            if a>max_new or z>limit or (a,z)>=(d[j],steps[j]): continue
            d[j]=a; steps[j]=z; parent[j]=i; heapq.heappush(heap,(a,z,j))
    return []

class Editor:
    def __init__(self,grid,terrain,frame,airports,notes=(),errors=()):
        self.grid=grid.copy(); self.terrain=terrain.copy(); self.airports=copy.deepcopy(airports)
        self.notes=list(notes); self.initial_errors=list(errors); self.log=[]
        self.hidden=getattr(frame,'hidden_rivers',np.zeros_like(grid,bool)).copy()
        self.river_source=getattr(frame,'river_source',water(grid)|self.hidden).copy()
        self.road_source=getattr(frame,'road_source',roads(grid)).copy()
        self.corridor=getattr(frame,'road_candidate_corridor',roads(grid)).copy()
        self.cross=getattr(frame,'road_allowed_crossings',grid==81).copy()|(grid==81)
        self.mountain=getattr(frame,'road_allowed_mountains',grid==82).copy()|(grid==82)
        self.facility=np.isin(grid,[5,51,6]); self.facility_grid=grid.copy()
        self.pruned=np.zeros(grid.shape,bool)  # road cells cut back on purpose by prune_dead_ends()
        self.required_road=roads(grid).copy()  # never erase selected raster route via local commands
        self.required_water=water(grid).copy()
        # Real mapped roads of every drivable class are the connection evidence.
        self.connect=getattr(frame,'road_connect_corridor',self.corridor).copy()|self.corridor
        self.connect_cross=getattr(frame,'road_connect_crossings',np.zeros_like(grid,bool)).copy()
        self.road_preferred=self.corridor|self.road_source|self.connect|roads(grid)
        # Actual separate drainage systems are allowed. Quantization gaps up to 2 cells
        # are considered potentially connected only when both sides have source evidence.
        self.source_water=orthogonalize(self.river_source|self.hidden|self.required_water,self.terrain!=1)
        self.source_water=nd.binary_closing(self.source_water,structure=b.CROSS,iterations=1)|self.source_water
        self.source_labels=components(self.source_water)[0]
    def clone(self):
        z=copy.copy(self); z.grid=self.grid.copy(); z.required_road=self.required_road.copy(); z.facility=self.facility.copy(); z.facility_grid=self.facility_grid.copy(); z.airports=copy.deepcopy(self.airports); z.details=copy.deepcopy(getattr(self,"details",{})); z.log=copy.deepcopy(self.log); z.pruned=self.pruned.copy(); return z
    def allowed_road(self):
        return ~self.facility & ((self.terrain==0)|self.cross|self.mountain)
    def paint_road(self,path):
        for y,x in path:
            t=self.terrain[y,x]
            if t==2 and self.cross[y,x]: self.grid[y,x]=81
            elif t==3 and self.mountain[y,x]: self.grid[y,x]=82
            elif t==0 and self.grid[y,x] in (2,81) and self.cross[y,x]: self.grid[y,x]=81
            elif t==0 and self.grid[y,x] not in (2,81): self.grid[y,x]=8
            elif t==0 and self.grid[y,x]==81: continue
            else: raise ValueError('road path violates terrain')
    def road_allowed_now(self): return self.allowed_road() & (~water(self.grid)|self.cross)
    def allowed_connect(self):
        """Legal cells for a real-road connector: land, mapped road over mountain, real crossings."""
        mountain_road=(self.terrain==3)&(self.connect|self.corridor|self.mountain|roads(self.grid))
        return ~self.facility & ((self.terrain==0)|mountain_road|self.cross|self.connect_cross)
    def connect_code(self,y,x):
        """Road code a connector cell takes, or None when the terrain forbids it."""
        if self.facility[y,x]: return None
        t=self.terrain[y,x]
        if t==3: return 82
        if t==2 or self.grid[y,x] in (2,81):
            return 81 if (self.connect_cross[y,x] or self.cross[y,x]) else None
        if t==0: return 8
        return None
    def paint_connect(self,path):
        """Paint a path that follows mapped road evidence; classification stays evidence-based."""
        changed=0
        for y,x in path:
            code=self.connect_code(y,x)
            if code is None: continue
            if code==81: self.cross[y,x]=True
            if self.grid[y,x]!=code: self.grid[y,x]=code; changed+=1
        return changed
    def link_components(self,max_gap=8,target=None):
        """Join disconnected road components along real mapped roads, not straight inventions."""
        g=self.grid; links=[]
        allowed=self.allowed_connect(); preferred=self.connect|self.corridor|self.road_source|roads(g)
        sel=roads(g)
        # 1) Real corridor repair (quantization gaps, mapped connecting roads).
        joined,_=connected_network(sel,preferred,allowed,preserve=True)
        add=joined&~sel
        if add.any(): links.append({'kind':'corridor','tiles':self.paint_connect(zip(*np.where(add)))})
        # 2) Bounded links for whatever is still separate.
        for _ in range(40):
            lab,n,sizes=components(roads(g))
            if n<=1: break
            root=lab==int(np.argmax(sizes)); others=(lab>0)&~root
            if target is not None: others=others&target
            if not others.any(): break
            path=shortest(root,others,allowed,preferred|roads(g),max_gap,400,pad=60)
            if not path:
                path=shortest(root,others,allowed,preferred|roads(g),max_gap,900,pad=500)
            if not path: break
            before=int(roads(g).sum()); self.paint_connect(path)
            if int(roads(g).sum())<=before: break
            links.append({'kind':'link','tiles':len(path)})
        return links
    def road_geodesic(self,sources):
        """4-neighbour walking distance inside the current road network (-1 = other part)."""
        r=roads(self.grid); h,w=r.shape; d=np.full((h,w),-1,np.int32)
        q=collections.deque()
        for y,x in sources:
            if r[y,x] and d[y,x]<0: d[y,x]=0; q.append((y,x))
        while q:
            y,x=q.popleft()
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                v,u=y+dy,x+dx
                if 0<=v<h and 0<=u<w and r[v,u] and d[v,u]<0:
                    d[v,u]=d[y,x]+1; q.append((v,u))
        return d
    def open_ends(self):
        """Degree-one road cells that are not frame exits: a road that simply stops."""
        r=roads(self.grid); h,w=r.shape
        if not r.any(): return []
        deg=nd.convolve(r.astype(np.uint8),b.CROSS.astype(np.uint8),mode='constant')-r
        return [(int(y),int(x)) for y,x in zip(*np.where(r&(deg==1))) if 0<y<h-1 and 0<x<w-1]
    def facility_touch(self):
        """Cells in the one-cell ring around every airport, port and pier."""
        return near(self.facility) if self.facility.any() else np.zeros_like(self.facility)
    def open_end_allowed(self,y,x,ring=None):
        """An end that rule 1 accepts: a frame exit, or a road that stops against an
        airport, port or pier boundary. `open_ends()` already drops frame exits."""
        ring=self.facility_touch() if ring is None else ring
        return bool(ring[y,x])
    def unallowed_open_ends(self,ring=None):
        """Open ends that rule 1 forbids: a road that stops in open ground with nothing
        (no junction, border or facility) at the end of it."""
        ring=self.facility_touch() if ring is None else ring
        return [(y,x) for y,x in self.open_ends() if not ring[y,x]]
    def _end_tangent(self,y,x,road,steps=5):
        """Direction the road was heading when it stopped."""
        h,w=road.shape; prev=None; cur=(y,x); chain=[cur]
        while len(chain)<=steps:
            ns=[(cur[0]+dy,cur[1]+dx) for dy,dx in ((-1,0),(1,0),(0,-1),(0,1))
                if 0<=cur[0]+dy<h and 0<=cur[1]+dx<w and road[cur[0]+dy,cur[1]+dx] and (cur[0]+dy,cur[1]+dx)!=prev]
            if len(ns)!=1: break
            prev,cur=cur,ns[0]; chain.append(cur)
        ref=chain[min(len(chain)-1,steps)]
        v=np.array([x-ref[1],y-ref[0]],float); n=np.linalg.norm(v)
        return (v/n if n else None),max(1,len(chain)-1)
    def close_open_ends(self,max_span=16,max_links=None,direction_cos=0.0,straight_cos=0.3,straight_after=6):
        """Join a road that stops short of the road it heads into, using only real mapped road
        evidence (any drivable class, including unnamed ramps and named minor streets).
        Frame exits stay open and no new geometry is invented: the connector must already exist
        in the source roads, so only an unselected piece of the real network is added. Longer
        connectors are allowed only when they run roughly straight on from the stopped road.
        """
        h,w=self.grid.shape; gap=max(1,min(16,int(max_span)))
        budget=max(48,int(max_links)) if max_links is not None else max(48,int(roads(self.grid).sum()*.02))
        corridor=(self.connect|self.corridor)&self.allowed_connect()
        links=[]; skipped=[]
        for ey,ex in self.open_ends():
            if len(links)>=72: skipped.append([ex,ey]); continue
            road=roads(self.grid)
            if not road[ey,ex]: continue
            # An earlier connector may already have joined this end; only a real end is extended.
            if int(road[ey-1,ex])+int(road[ey+1,ex])+int(road[ey,ex-1])+int(road[ey,ex+1])!=1: continue
            if self.facility[max(0,ey-1):ey+2,max(0,ex-1):ex+2].any(): continue
            tangent,seen=self._end_tangent(ey,ex,road)
            if tangent is None: continue
            geo=self.road_geodesic([(ey,ex)])
            # Bounded search along mapped road evidence, forward first.
            start=(ey,ex); dist={start:0}; parent={start:None}; q=collections.deque([start]); best=None
            while q:
                cur=q.popleft(); d=dist[cur]
                if d>=gap: continue
                for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                    v,u=cur[0]+dy,cur[1]+dx
                    if not (0<=v<h and 0<=u<w) or (v,u) in dist: continue
                    if road[v,u]:
                        # A junction must lead to a part of the network this end cannot
                        # already reach shortly: not its own last few cells, not a hairpin.
                        far=geo[v,u]<0 or geo[v,u]>seen+4
                        if far and (best is None or d+1<best[0]):
                            best=(d+1,(v,u),cur)
                        continue
                    if not corridor[v,u]: continue
                    if d==0 and float(np.dot((np.array([u-ex,v-ey],float))/np.hypot(u-ex,v-ey),tangent))<direction_cos: continue
                    dist[(v,u)]=d+1; parent[(v,u)]=cur; q.append((v,u))
                if best is not None and best[0]==d+1: break
            if best is None: continue
            length,target,cur=best; path=[]
            while cur is not None: path.append(cur); cur=parent[cur]
            path=path[::-1][1:]  # drop the endpoint itself
            if not path or len(path)>gap: continue
            if len(path)>straight_after:
                # A long connector must be the road's own continuation, not a detour.
                v=np.array([target[1]-ex,target[0]-ey],float); n=np.linalg.norm(v)
                if not n or float(v@tangent)/n<straight_cos: continue
            if sum(x['tiles'] for x in links)+len(path)>budget: skipped.append([ex,ey]); continue
            if any(self.connect_code(y,x) is None for y,x in path): continue
            changed=self.paint_connect(path)
            if not changed: continue
            links.append({'from':[ex,ey],'to':[int(target[1]),int(target[0])],'tiles':int(changed),'span':len(path)})
        if links or skipped:
            self.log.append({'op':'close_open_ends','links':links,'closed':len(links),'not_closed':skipped,'remaining_open_ends':len(self.open_ends()),'max_span':gap})
        return links
    def bridge_audit(self):
        """Every bridge (81) must reach a road on both banks. A run whose road contact all
        sits on one side is a bridge that stops over the water and is not acceptable.
        """
        # A diagonal staircase of 81 cells is one bridge deck, so label it with 8 neighbours
        # (the game still needs a 4-neighbour deck, which link_diagonal_touches fills).
        bm=self.grid==81; lab,n=nd.label(bm,structure=np.ones((3,3),bool))
        land_road=np.isin(self.grid,[8,82]); out=[]
        for i in range(1,n+1):
            m=lab==i; ys,xs=np.where(m)
            cx,cy=float(xs.mean()),float(ys.mean())
            touch=nd.binary_dilation(m,structure=b.CROSS)&land_road
            ty,tx=np.where(touch); contacts=[(float(y),float(x)) for y,x in zip(ty,tx)]
            two_bank=False
            # A one-cell deck is a crossing at a corner of a narrow diagonal river: its two
            # banks can sit at right angles, so the angle test is relaxed for that deck.
            limit=-0.2 if int(m.sum())>1 else 0.0
            for a in range(len(contacts)):
                if two_bank: break
                for z in range(a+1,len(contacts)):
                    v1=np.array([contacts[a][1]-cx,contacts[a][0]-cy]); v2=np.array([contacts[z][1]-cx,contacts[z][0]-cy])
                    n1=np.linalg.norm(v1); n2=np.linalg.norm(v2)
                    if n1 and n2 and float(v1@v2)/(n1*n2)<=limit: two_bank=True; break
            out.append({'id':int(i),'cells':int(m.sum()),'contacts':len(contacts),'two_bank':bool(two_bank),
                        'bbox':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]})
        return out
    def _bridge_reach(self,ey,ex,d,comp,max_steps=14):
        """Last resort for a bridge that stops in the water: walk over water and onto the bank
        to the nearest road ahead (the far bank is often offset from the bridge's own line).
        Returns (water_cells, land_cells, target) or None.
        """
        H,W=self.grid.shape; road=np.isin(self.grid,[8,82])
        dist={(ey,ex):0}; parent={(ey,ex):None}; q=collections.deque([(ey,ex)])
        while q:
            cur=q.popleft(); dd=dist[cur]
            if dd>=max_steps: continue
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                v,u=cur[0]+dy,cur[1]+dx
                if not (0<=v<H and 0<=u<W) or (v,u) in dist or comp[v,u] or self.facility[v,u]: continue
                if self.terrain[v,u] not in (0,2): continue
                if road[v,u]:
                    vec=np.array([u-ex,v-ey],float); n=np.linalg.norm(vec)
                    if n and float(vec@d)/n<0.3: continue
                    path=[]; c=cur
                    while c is not None and c!=(ey,ex): path.append(c); c=parent[c]
                    path=path[::-1]
                    water=[q2 for q2 in path if self.terrain[q2]==2]
                    land=[q2 for q2 in path if self.terrain[q2]!=2]
                    return water,land,(v,u)
                dist[(v,u)]=dd+1; parent[(v,u)]=cur; q.append((v,u))
        return None
    def _complete_bridge_span(self,comp,max_steps=8):
        """A one- or two-cell bridge often sits one cell from the road on the far bank, or
        corner-to-corner with it. Walk straight over the water from the bridge to that road.
        Returns (water_cells, target) or None.
        """
        road=np.isin(self.grid,[8,82]); H,W=self.grid.shape
        for y,x in zip(*np.where(comp)):
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                water=[]; land=[]
                for k in range(1,max_steps+1):
                    v,u=y+dy*k,x+dx*k
                    if not (0<=v<H and 0<=u<W) or comp[v,u]: break
                    if road[v,u] and self.terrain[v,u] in (0,3):
                        # The road must lie beyond water, never along the same bank.
                        if water: return water,land,(v,u)
                        break
                    t=self.terrain[v,u]
                    if not road[v,u] and not self.facility[v,u] and t==2: water.append((v,u)); continue
                    if not road[v,u] and not self.facility[v,u] and t==0: land.append((v,u)); continue
                    break
        return None
    def fix_bridges(self,max_span=30):
        """Bridge rule: finish the crossing to the opposite bank, or remove the pointless
        protrusion and restore the river. Never leave a bridge hanging over water.
        """
        extended=[]; removed=[]; unresolved=[]
        self.link_diagonal_touches()
        for _ in range(4):
            lab,n=nd.label(self.grid==81,structure=np.ones((3,3),bool))
            bad=[a for a in self.bridge_audit() if not a['two_bank']]
            if not bad: break
            progress=False
            for a in bad:
                m=lab==a['id']
                if not m.any(): continue
                land_road=np.isin(self.grid,[8,82])
                deg=nd.convolve(m.astype(np.uint8),b.CROSS.astype(np.uint8),mode='constant')-m
                ends=[(int(y),int(x)) for y,x in np.argwhere(m&(deg<=1))]
                ys,xs=np.where(m); cx,cy=float(xs.mean()),float(ys.mean())
                done=False
                for ey,ex in ends:
                    if any(0<=v<500 and 0<=u<500 and land_road[v,u] for v,u in ((ey-1,ex),(ey+1,ex),(ey,ex-1),(ey,ex+1))): continue
                    d,_=self._end_tangent(ey,ex,m)
                    if d is None: continue
                    path=[]; hit=None
                    for step in range(1,max_span+1):
                        y=int(round(ey+d[1]*step)); x=int(round(ex+d[0]*step))
                        if not (0<=y<self.grid.shape[0] and 0<=x<self.grid.shape[1]): break
                        t=self.terrain[y,x]
                        if t in (0,3): hit=(y,x); break
                        if t!=2: break  # sea or facility: never bridge over it
                        path.append((y,x))
                    if hit is None: continue
                    if not path and abs(hit[0]-ey)+abs(hit[1]-ex)>1: continue
                    road=np.isin(self.grid,[8,82])
                    allowed=(~self.facility)&(self.terrain==0)
                    start=np.zeros_like(road); start[hit]=True
                    # The landfall is often a few tiles off the far-bank road: reach it along
                    # real road evidence, with at most eight invented cells on dry land.
                    goal=road&np.isin(self.terrain,[0,3])
                    if goal[hit]:
                        join=[hit]; target=hit
                    else:
                        join=shortest(start,goal,allowed,roads(self.grid),max_new=8,limit=12,pad=16)
                        target=tuple(join[-1]) if join else None
                    if not join or target is None: continue
                    for y,x in path:
                        self.grid[y,x]=81; self.cross[y,x]=True; self.required_road[y,x]=True
                    for y,x in join:
                        t=self.terrain[y,x]
                        if t==0: self.grid[y,x]=8; self.required_road[y,x]=True
                        elif t==3 and self.mountain[y,x]: self.grid[y,x]=82; self.required_road[y,x]=True
                    extended.append({'bridge':a['id'],'from':[int(ex),int(ey)],'to':[int(target[1]),int(target[0])],'added':len(path)+len(join)})
                    done=True; progress=True; break
                if done: continue
                # The far bank may be offset from the bridge line: reach it over the water.
                land_road=np.isin(self.grid,[8,82])
                for ey,ex in ends:
                    if any(0<=v<500 and 0<=u<500 and land_road[v,u] for v,u in ((ey-1,ex),(ey+1,ex),(ey,ex-1),(ey,ex+1))): continue
                    d,_=self._end_tangent(ey,ex,m)
                    if d is None: continue
                    reach=self._bridge_reach(ey,ex,d,m)
                    if not reach: continue
                    water,land,target=reach
                    if not water and not land: continue
                    if any(self.connect_code(y,x) is None for y,x in water): continue
                    for y,x in water:
                        self.grid[y,x]=81; self.cross[y,x]=True; self.required_road[y,x]=True
                    for y,x in land:
                        t=self.terrain[y,x]
                        if t==0: self.grid[y,x]=8
                        elif t==3 and self.mountain[y,x]: self.grid[y,x]=82
                        else: continue
                        self.required_road[y,x]=True
                    extended.append({'bridge':a['id'],'from':[int(ex),int(ey)],'to':[int(target[1]),int(target[0])],'added':len(water)+len(land)})
                    done=True; progress=True; break
                if done: continue
                # A short bridge may only be one or two cells from the far-bank road.
                span=self._complete_bridge_span(m)
                if span:
                    water,land,target=span
                    for y,x in water:
                        self.grid[y,x]=81; self.cross[y,x]=True; self.required_road[y,x]=True
                    for y,x in land:
                        if self.terrain[y,x]==0: self.grid[y,x]=8; self.required_road[y,x]=True
                    extended.append({'bridge':a['id'],'from':a['bbox'][:2],'to':[int(target[1]),int(target[0])],'added':len(water)+len(land)})
                    progress=True; continue
                # No opposite bank can be reached: this protrusion leads nowhere.
                before=int(components(roads(self.grid))[1])
                saved=[(int(y),int(x),int(self.grid[y,x])) for y,x in zip(*np.where(m))]
                for y,x,_ in saved: self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
                if int(components(roads(self.grid))[1])>before:
                    for y,x,v in saved: self.grid[y,x]=v
                    unresolved.append({'bridge':a['id'],'bbox':a['bbox'],'cells':a['cells']})
                else:
                    removed.append({'bridge':a['id'],'bbox':a['bbox'],'cells':a['cells']}); progress=True
            if not progress: break
        if extended or removed or unresolved:
            self.log.append({'op':'fix_bridges','extended':extended,'removed':removed,'unresolved':unresolved})
        return {'extended':extended,'removed':removed,'unresolved':unresolved}
    def short_gap_ends(self,max_gap=6):
        """Road ends that could be joined to another road over plain dry land within `max_gap`
        cells. Zero means no road visibly stops just short of the road it heads into."""
        h,w=self.grid.shape; out=[]
        allowed=(~self.facility)&(self.terrain==0)
        for ey,ex in self.open_ends():
            road=roads(self.grid)
            geo=self.road_geodesic([(ey,ex)]); _,seen=self._end_tangent(ey,ex,road)
            dist={(ey,ex):0}; q=collections.deque([(ey,ex)]); hit=None
            while q and hit is None:
                cur=q.popleft(); d=dist[cur]
                if d>=max_gap: continue
                for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                    v,u=cur[0]+dy,cur[1]+dx
                    if not (0<=v<h and 0<=u<w) or (v,u) in dist: continue
                    if road[v,u]:
                        if geo[v,u]<0 or geo[v,u]>seen+2: hit=(v,u,d+1); break
                        continue
                    if not allowed[v,u]: continue
                    dist[(v,u)]=d+1; q.append((v,u))
            if hit: out.append([int(ex),int(ey),int(hit[2])])
        return out
    def close_short_gaps(self,max_gap=6,budget=None,direction_cos=-1.0):
        """A road that stops a very short distance from another road must not look cut off.
        Where the ground between them is plain dry land, add at most `max_gap` cells along a
        nearly straight continuation of the stopping road. This is the only case where cells
        outside the mapped road evidence are painted, and the total stays within `budget`.
        """
        gap=max(2,min(8,int(max_gap)))
        budget=max(24,int(budget)) if budget is not None else max(24,int(roads(self.grid).sum()*.02))
        h,w=self.grid.shape; links=[]; spent=0
        allowed=(~self.facility)&(self.terrain==0)
        for ey,ex in self.open_ends():
            if spent>=budget: break
            road=roads(self.grid)
            if not road[ey,ex]: continue
            tangent,seen=self._end_tangent(ey,ex,road)
            if tangent is None: continue
            geo=self.road_geodesic([(ey,ex)])
            dist={(ey,ex):0}; parent={(ey,ex):None}; q=collections.deque([(ey,ex)]); found=None
            while q and found is None:
                cur=q.popleft(); d=dist[cur]
                if d>=gap: continue
                for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                    v,u=cur[0]+dy,cur[1]+dx
                    if not (0<=v<h and 0<=u<w) or (v,u) in dist: continue
                    if road[v,u]:
                        # Another branch of the network, not this road's own last cells.
                        if geo[v,u]<0 or geo[v,u]>seen+2:
                            found=(v,u,cur,d+1); break
                        continue
                    if not allowed[v,u]: continue
                    vx,vy=(u-ex),(v-ey); n=math.hypot(vx,vy)
                    if n and float(np.dot(np.array([vx,vy])/n,tangent))<direction_cos: continue
                    dist[(v,u)]=d+1; parent[(v,u)]=cur; q.append((v,u))
            if not found: continue
            ty,tx,cur,length=found
            vx,vy=(tx-ex),(ty-ey); n=math.hypot(vx,vy)
            if not n or float(np.dot(np.array([vx,vy])/n,tangent))<direction_cos: continue
            path=[]
            while cur is not None: path.append(cur); cur=parent[cur]
            path=path[::-1][1:]
            if not path or len(path)>gap or spent+len(path)>budget: continue
            if any(self.grid[y,x]!=0 or self.facility[y,x] for y,x in path): continue
            changed=self.paint_connect(path)
            if not changed: continue
            spent+=int(changed); links.append({'from':[int(ex),int(ey)],'to':[int(tx),int(ty)],'tiles':int(changed)})
        if links: self.log.append({'op':'close_short_gaps','links':links,'closed':len(links),'tiles':int(spent),'remaining_open_ends':len(self.open_ends())})
        return links
    def protect_facilities(self):
        """A facility tile is never a road tile. Every painting pass already excludes
        airport, port and pier cells; this is the last-line restore if one ever slips
        through, followed by a repair of that facility's road access."""
        if not self.facility.any(): return 0
        bad=roads(self.grid)&self.facility
        if not bad.any(): return 0
        self.grid[bad]=self.facility_grid[bad]
        self.required_road[bad]=False
        self.log.append({'op':'protect_facilities','restored':int(bad.sum())})
        self.facility_fix()
        return int(bad.sum())
    def prune_dead_ends(self,max_tiles=None,min_length=1):
        """Rule 1, last word: every road ends at a junction, a frame exit, or an airport,
        port or pier boundary. Ends left in open ground after the joining passes are cut
        back to the first junction they came from, so no branch dangles in a field.
        A branch that serves a facility, would split the network, would leave a bridge deck
        on one bank only, or would drop the fixed density band below its floor is left for
        the report instead of being cut.
        """
        lo=rp.density_band()[0]; size=self.grid.size
        current=int(roads(self.grid).sum()); floor=math.ceil(lo*size)
        room=max(0,current-floor) if current>floor else current
        cap=room if max_tiles is None else max(0,min(room,int(max_tiles)))
        ring=self.facility_touch(); road=roads(self.grid)
        removed=[]; skipped=[]; spent=0
        for ey,ex in self.unallowed_open_ends(ring):
            if spent>=cap:
                skipped.append({'from':[int(ex),int(ey)],'reason':'density floor'}); continue
            if not road[ey,ex] or self.degree(ey,ex,road)!=1: continue
            chain,junction=self.road_run(ey,ex)
            if not junction:
                # The whole component is one open-ended line: there is no junction to cut
                # back to, and deleting a road that is the network cannot be the repair.
                skipped.append({'from':[int(ex),int(ey)],'reason':'no junction to cut back to'}); continue
            cells=chain[:-1]
            if len(cells)<min_length:
                continue
            if any(ring[y,x] for y,x in cells):
                skipped.append({'from':[int(ex),int(ey)],'reason':'facility access'}); continue
            if any(self.grid[y,x] not in (8,81,82) for y,x in cells):
                skipped.append({'from':[int(ex),int(ey)],'reason':'not a plain road run'}); continue
            before=int(components(roads(self.grid))[1])
            half_before=sum(1 for a in self.bridge_audit() if not a['two_bank'])
            accepted=None; saved=None
            # Cut the branch. If that leaves a bridge deck reaching one bank only, take the
            # whole deck with it and look again; a deck that carries a road on the far bank
            # then splits the network and the whole cut is rolled back.
            for _ in range(3):
                if spent+len(cells)>cap:
                    skipped.append({'from':[int(ex),int(ey)],'reason':'density floor'}); accepted=False; break
                saved=[(int(y),int(x),int(self.grid[y,x]),bool(self.required_road[y,x]),bool(self.cross[y,x])) for y,x in cells]
                for y,x,_,_,_ in saved:
                    self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
                    self.pruned[y,x]=True
                    if self.cross[y,x]: self.cross[y,x]=False
                split=int(components(roads(self.grid))[1])>before
                half=sum(1 for a in self.bridge_audit() if not a['two_bank'])>half_before
                if not split and not half:
                    accepted=True; break
                for y,x,v,q,k in saved:
                    self.grid[y,x]=v; self.required_road[y,x]=q; self.pruned[y,x]=False; self.cross[y,x]=k
                if split: accepted=False; break
                deck=nd.label(self.grid==81,structure=np.ones((3,3),bool))[0]
                near_cut=set()
                for y,x in cells:
                    for dy in (-1,0,1):
                        for dx in (-1,0,1):
                            v,u=y+dy,x+dx
                            if 0<=v<self.grid.shape[0] and 0<=u<self.grid.shape[1] and deck[v,u]: near_cut.add(int(deck[v,u]))
                extra=[c for i in near_cut for c in zip(*np.where(deck==i)) if c not in set(cells)]
                if not extra: accepted=False; break
                cells=cells+extra
            if accepted is not True:
                skipped.append({'from':[int(ex),int(ey)],'reason':'would split the network or a bridge'}); continue
            spent+=len(cells)
            removed.append({'from':[int(ex),int(ey)],'junction':[int(chain[-1][1]),int(chain[-1][0])],'tiles':len(cells)})
        if removed or skipped:
            self.log.append({'op':'prune_dead_ends','branches':removed,'removed':len(removed),'tiles':int(spent),
                             'not_pruned':skipped,'remaining_open_ends':len(self.unallowed_open_ends())})
        return removed
    def facility_road_crossings(self):
        """A road that ran into an airport, port or pier and out the other side: two road
        ends facing each other across one facility component, each continuing outward.
        Parallel roads flanking the facility are not crossings.
        """
        fac=self.facility
        if not fac.any(): return []
        road=roads(self.grid); H,W=road.shape
        lab,n=nd.label(fac,structure=b.CROSS)
        out=[]
        def outward(y,x,axis,sign):
            """The road reaches the facility here and continues away from it, and is not a
            road running along the boundary."""
            if axis=='h':
                v,u=y,x+sign; par=[(y-1,x),(y+1,x)]
            else:
                v,u=y+sign,x; par=[(y,x-1),(y,x+1)]
            if not (0<=y<H and 0<=x<W) or not road[y,x]: return False
            if not (0<=v<H and 0<=u<W) or not road[v,u]: return False
            return not any(0<=a<H and 0<=b<W and road[a,b] for a,b in par)
        for i in range(1,n+1):
            m=lab==i; ys,xs=np.where(m)
            if not len(ys): continue
            y0,y1,x0,x1=int(ys.min()),int(ys.max()),int(xs.min()),int(xs.max())
            for y in range(y0,y1+1):
                xs_row=np.flatnonzero(m[y])
                for run in np.split(xs_row,np.flatnonzero(np.diff(xs_row)>1)+1):
                    if not len(run): continue
                    a,z=int(run[0])-1,int(run[-1])+1
                    if a<0 or z>=W: continue
                    if not outward(y,a,'h',-1) or not outward(y,z,'h',1): continue
                    out.append({'facility':int(i),'axis':'h','from':[a,y],'to':[z,y]})
            for x in range(x0,x1+1):
                xs_col=np.flatnonzero(m[:,x])
                for run in np.split(xs_col,np.flatnonzero(np.diff(xs_col)>1)+1):
                    if not len(run): continue
                    a,z=int(run[0])-1,int(run[-1])+1
                    if a<0 or z>=H: continue
                    if not outward(a,x,'v',-1) or not outward(z,x,'v',1): continue
                    out.append({'facility':int(i),'axis':'v','from':[x,a],'to':[x,z]})
        return out
    def _ring_path(self,lab_id,a,z,max_steps=600):
        """Shortest walk in the one-cell ring around facility `lab_id` from a to z, kept on
        legal road terrain (plain land or a mapped mountain road), outside every facility.
        The ring is eight-connected so its corners join, and the painted path is made
        four-connected afterwards (the game needs four-neighbour access).
        """
        fac=nd.label(self.facility,structure=b.CROSS)[0]==lab_id
        ring=nd.binary_dilation(fac,structure=np.ones((3,3),bool))
        ring&=~self.facility&self.allowed_road()&~water(self.grid)
        if not ring[a] or not ring[z]: return []
        H,W=ring.shape; dist={a:0}; parent={a:None}; q=collections.deque([a]); raw=None
        while q:
            cur=q.popleft(); d=dist[cur]
            if d>=max_steps: continue
            for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                v,u=cur[0]+dy,cur[1]+dx
                if not (0<=v<H and 0<=u<W) or not ring[v,u] or (v,u) in dist: continue
                dist[(v,u)]=d+1; parent[(v,u)]=cur
                if (v,u)==z:
                    path=[]; c=(v,u)
                    while c is not None: path.append(c); c=parent[c]
                    raw=path[::-1]; break
                q.append((v,u))
            if raw: break
        if not raw: return []
        path=four_connect(raw)
        if not all(ring[y,x] for y,x in path): return []
        return path
    def connect_around_facilities(self,max_tiles=None):
        """Rule 2: a road may not point through an airport or a port. Where a road was cut by
        a facility and shows up on both sides, join the two sides along the facility's own
        one-cell outer ring instead of through it, so the 40x16/16x40 rectangle and the port
        and pier footprints stay exactly as they are.
        """
        crossings=self.facility_road_crossings()
        if not crossings: return []
        hi=rp.density_band()[1]
        headroom=max(0,int(hi*self.grid.size-roads(self.grid).sum()))
        cap=headroom if max_tiles is None else max(0,min(headroom,int(max_tiles)))
        done=[]; skipped=[]; spent=0
        for c in crossings:
            a=(c['from'][1],c['from'][0]); z=(c['to'][1],c['to'][0])
            path=self._ring_path(c['facility'],a,z)
            if not path:
                skipped.append({**c,'reason':'no ring route'}); continue
            new=[(y,x) for y,x in path if not roads(self.grid)[y,x]]
            if spent+len(new)>cap:
                skipped.append({**c,'reason':'density budget'}); continue
            codes=[]
            for y,x in new:
                code=self.connect_code(y,x)
                if code is None: codes=[]; break
                codes.append((y,x,code))
            if new and not codes and len(new):
                skipped.append({**c,'reason':'ring terrain'}); continue
            changed=0
            for y,x,code in codes:
                if self.grid[y,x]!=code:
                    self.grid[y,x]=code; changed+=1
            spent+=changed
            done.append({**c,'tiles':int(len(path)),'added':int(changed)})
        if done or skipped:
            self.log.append({'op':'connect_around_facilities','detours':done,'not_detoured':skipped,
                             'remaining':len(self.facility_road_crossings())})
        return done
    def degree(self,y,x,road=None):
        """How many four-neighbour road cells touch this cell."""
        road=roads(self.grid) if road is None else road
        h,w=road.shape
        return sum(1 for dy,dx in ((-1,0),(1,0),(0,-1),(0,1))
                   if 0<=y+dy<h and 0<=x+dx<w and road[y+dy,x+dx])
    def road_run(self,ey,ex,max_len=600):
        """The run of road that a dead end belongs to: from that end back to the nearest junction
        (a cell with three or more road neighbours) or to the run's other end. chain[0] is the
        end cell, so len(chain) is the run's current length L."""
        road=roads(self.grid); h,w=road.shape
        chain=[(ey,ex)]; prev=None; cur=(ey,ex)
        while len(chain)<max_len:
            ns=[(cur[0]+dy,cur[1]+dx) for dy,dx in ((-1,0),(1,0),(0,-1),(0,1))
                if 0<=cur[0]+dy<h and 0<=cur[1]+dx<w and road[cur[0]+dy,cur[1]+dx] and (cur[0]+dy,cur[1]+dx)!=prev]
            if len(ns)!=1: return chain,bool(len(ns)>=2)
            prev,cur=cur,ns[0]; chain.append(cur)
        return chain,False
    def end_extension(self,ey,ex,max_fraction=0.5,min_length=4,window=20,max_extension=48,angles=(0,-4,4,-8,8)):
        """What one open end would do under the L/2 rule, without changing the map.

        Returns a dict: `cells` are the tiles to paint up to `hit` (the road cell it meets),
        `run_length` is L, `limit` is floor(L/2), and `reason` says why an end stays open.
        The run's overall heading is tried first, then the nearest heading inside the small
        allowed angle range (degrees), so a road need not be exactly on the leading line.
        """
        h,w=self.grid.shape; road=roads(self.grid)
        out={'from':[int(ex),int(ey)],'cells':[],'hit':None,'run_length':0,'limit':0,'reason':None,'angle':0}
        if not road[ey,ex] or self.degree(ey,ex,road)!=1:
            out['reason']='not an open end'; return out
        # A map-border exit or a road touching an airport, port or pier stays as it is.
        if self.facility[ey,ex] or near(self.facility)[ey,ex]:
            out['reason']='border or facility'; return out
        chain,junction=self.road_run(ey,ex)
        length=len(chain); out['run_length']=int(length); out['junction']=bool(junction)
        if length<min_length:
            out['reason']='run too short'; return out
        ref=chain[min(length-1,int(window))]
        # Overall heading of the whole run: the chord from the far end of the window to the end cell.
        v=np.array([ey-ref[0],ex-ref[1]],float); n=float(np.linalg.norm(v))
        if n<1:
            out['reason']='no heading'; return out
        base=v/n
        limit=int(min(int(max_extension),math.floor(length*float(max_fraction))))
        out['limit']=int(limit)
        if limit<1:
            out['reason']='no room in half the run'; return out
        geo=self.road_geodesic([(ey,ex)]); own=set(chain)
        worst='no road within half the run'
        for deg in angles:
            a=math.radians(float(deg))
            d=np.array([base[0]*math.cos(a)-base[1]*math.sin(a),base[0]*math.sin(a)+base[1]*math.cos(a)])
            ray=four_connect([(int(round(ey+d[0]*k)),int(round(ex+d[1]*k))) for k in range(1,limit+1)])
            seg=[]
            for cy,cx in ray:
                if not (0<=cy<h and 0<=cx<w):
                    worst='map border'; break
                if road[cy,cx]:
                    # A ray that comes back onto its own run is a hairpin, not a continuation.
                    if (cy,cx) in own or (geo[cy,cx]>=0 and geo[cy,cx]<=length+2):
                        worst='own run loops back'; break
                    if seg: out.update({'hit':[int(cx),int(cy)],'cells':seg,'angle':int(deg),'reason':None}); return out
                    worst='already beside a road'; break
                if self.facility[cy,cx]:
                    worst='facility in the way'; break
                if self.terrain[cy,cx] not in (0,2,3):
                    worst='sea or unusable terrain'; break
                seg.append((cy,cx))
        out['reason']=worst
        return out
    def extend_ends(self,max_fraction=0.5,min_length=4,window=20,max_extension=48,budget=None,angles=(0,-4,4,-8,8)):
        """Look at the overall direction the road was travelling, not the last one or two cells.

        For every interior dead end, take the run it belongs to (back to its nearest junction or
        its other end), measure that run's length L, and continue the road along the run's own
        overall heading for at most floor(L/2) cells. If that ray meets another road tile
        (8/81/82) first, the road is drawn up to that meeting point and joined there; if it meets
        nothing inside L/2, or a map border, a facility, the sea, or its own run looping back, the
        end is left open. Terrain decides the tile: plain 0 -> 8, mountain 3 -> 82 tunnel, river 2
        -> 81 bridge, and a bridge is only built when the ray reaches a road on the far bank inside
        the same limit (a deck is never left standing in the water). The total stays inside the
        fixed density band's remaining room, so this rule cannot push a map over 4.25%.
        """
        hi=rp.density_band()[1]
        headroom=max(0,int(hi*self.grid.size-roads(self.grid).sum()))
        cap=max(48,int(roads(self.grid).sum()*0.02)) if budget is None else max(0,int(budget))
        budget=max(0,min(cap,headroom))
        spent=0; done=[]; rejected=[]; skipped=[]
        for ey,ex in self.open_ends():
            r=self.end_extension(ey,ex,max_fraction,min_length,window,max_extension,angles)
            if r['hit'] is None or not r['cells']:
                if r['reason'] not in (None,'not an open end'): skipped.append({'from':r['from'],'reason':r['reason']})
                continue
            seg=r['cells']; hit=(r['hit'][1],r['hit'][0]); length=r['run_length']
            # The joined cell must be a road on land: a bridge ends at the far bank, not in water.
            if self.terrain[hit] not in (0,3):
                skipped.append({'from':r['from'],'reason':'far bank is water'}); continue
            if spent+len(seg)>budget:
                skipped.append({'from':r['from'],'reason':'density budget'}); continue
            codes=[]; bridge=0; tunnel=0
            for cy,cx in seg:
                t=self.terrain[cy,cx]
                if t==3: code=82; tunnel+=1
                elif t==2 or self.grid[cy,cx] in (2,81): code=81; bridge+=1
                else: code=8
                codes.append((cy,cx,code))
            keep=(self.grid.copy(),self.cross.copy()) if bridge else None
            half_before=sum(1 for a in self.bridge_audit() if not a['two_bank']) if bridge else 0
            changed=0
            for cy,cx,code in codes:
                if code==81: self.cross[cy,cx]=True
                if self.grid[cy,cx]!=code: self.grid[cy,cx]=code; changed+=1
            if not changed: continue
            if bridge and sum(1 for a in self.bridge_audit() if not a['two_bank'])>half_before:
                # A deck that only touches one bank (often because it merges into an existing
                # bridge) is never left behind: undo this extension and keep the end open.
                self.grid[:,:]=keep[0]; self.cross[:,:]=keep[1]
                rejected.append({'from':r['from'],'reason':'bridge would not reach both banks'})
                continue
            spent+=int(changed)
            done.append({'from':r['from'],'to':r['hit'],'run_length':int(length),'limit':int(r['limit']),'angle':int(r.get('angle',0)),
                         'tiles':int(changed),'bridge_tiles':int(bridge),'tunnel_tiles':int(tunnel)})
        if done or rejected or skipped:
            self.log.append({'op':'extend_ends','links':done,'rejected':rejected,'not_extended':skipped,
                             'extended':len(done),'tiles':int(spent),'budget':int(budget),
                             'max_fraction':float(max_fraction),'remaining_open_ends':len(self.open_ends())})
        return done
    def trim_short_stubs(self,max_length=2,respect_source=True):
        """Remove a short protrusion that only exists because carriageways were merged.
        Real mapped road ends stay untouched unless `respect_source` is off (after thinning,
        where a one- or two-cell tick is a skeleton artifact)."""
        removed=0
        for _ in range(2):
            this=0; road=roads(self.grid)
            for ey,ex in list(self.open_ends()):
                if not road[ey,ex] or self.grid[ey,ex]!=8: continue
                if min(ex,ey,self.grid.shape[1]-1-ex,self.grid.shape[0]-1-ey)<2: continue
                if (respect_source and self.road_source[ey,ex]) or near(self.facility)[ey,ex]: continue
                chain=[(ey,ex)]; prev=None; cur=(ey,ex); junction=False
                for _ in range(max_length):
                    ns=[(cur[0]+dy,cur[1]+dx) for dy,dx in ((-1,0),(1,0),(0,-1),(0,1))
                        if 0<=cur[0]+dy<self.grid.shape[0] and 0<=cur[1]+dx<self.grid.shape[1] and road[cur[0]+dy,cur[1]+dx] and (cur[0]+dy,cur[1]+dx)!=prev]
                    if len(ns)!=1: junction=len(ns)>=2; break
                    prev,cur=cur,ns[0]; chain.append(cur)
                if not junction or len(chain)>max_length: continue
                if any((respect_source and self.road_source[y,x]) or self.grid[y,x] in (81,82) or near(self.facility)[y,x] for y,x in chain): continue
                for y,x in chain: self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
                this+=len(chain)
            removed+=this
            if not this: break
        if removed: self.log.append({'op':'trim_stubs','tiles':int(removed)})
        return removed
    def merge_loop_ladders(self,max_area=60,min_aspect=2.0):
        """A long thin pocket between two parallel lanes joined at both ends is one road:
        keep one side of the ladder and drop the other. Rounds and blocks stay for
        simplify_loops()."""
        done=[]
        for hole in rp.enclosed_loops(roads(self.grid),max_area):
            x0,y0,x1,y1=hole['bbox']; wdt=x1-x0+1; hgt=y1-y0+1
            if max(wdt,hgt)<min_aspect*min(wdt,hgt) or max(wdt,hgt)<4: continue
            l=max(0,x0-1); r=min(self.grid.shape[1]-1,x1+1); t=max(0,y0-1); z=min(self.grid.shape[0]-1,y1+1)
            road=roads(self.grid); deg=nd.convolve(road.astype(np.uint8),b.CROSS.astype(np.uint8),mode='constant')-road
            ring=[(y,x) for y in range(t,z+1) for x in range(l,r+1) if road[y,x]]
            if wdt<=hgt:
                sides={'left':[c for c in ring if c[1]==l],'right':[c for c in ring if c[1]==r]}
            else:
                sides={'top':[c for c in ring if c[0]==t],'bottom':[c for c in ring if c[0]==z]}
            a,b2=('left','right') if wdt<=hgt else ('top','bottom')
            if not sides[a] or not sides[b2]: continue
            keep=set(sides[max(sides,key=lambda k:len(sides[k]))])
            erase=[c for c in ring if c not in keep and self.grid[c] in (8,81,82) and deg[c]<=2 and not near(self.facility)[c]]
            if not erase: continue
            before=int(components(roads(self.grid))[1]); saved=[(y,x,int(self.grid[y,x])) for y,x in erase]
            for y,x in erase: self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
            if int(components(roads(self.grid))[1])>before:
                for y,x,v in saved: self.grid[y,x]=v
                continue
            done.append({'area':int(hole['area']),'erased':len(erase)})
        if done: self.log.append({'op':'merge_loop_ladders','loops':len(done),'tiles':int(sum(d['erased'] for d in done))})
        return done
    def thin_to_centerline(self):
        """One road is one line: collapse two- and three-cell thick corridors and paired
        carriageways into a single 1-cell centre line. Bridge (81) and mountain (82) cells keep
        their terrain class; facility access and frame exits are kept.
        """
        from skimage.morphology import skeletonize
        r=roads(self.grid)
        if not r.any(): return 0
        keep=r&near(self.facility,1)
        # Keep the landfall of every bridge: thinning the bank road away from a bridge end
        # would leave the crossing hanging over water.
        keep|=nd.binary_dilation(self.grid==81,structure=b.CROSS)&r
        edges=np.zeros_like(r); edges[[0,-1],:]=True; edges[:,[0,-1]]=True
        S=skeletonize(r)|keep|(r&edges)
        allowed=(~self.facility)&np.isin(self.terrain,[0,2,3])
        S=orthogonalize(S&allowed,allowed)|(S&keep)
        removed=r&~S; added=S&~r
        if not removed.any() and not added.any(): return 0
        for y,x in zip(*np.where(removed)):
            self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
        for y,x in zip(*np.where(added)):
            code=self.connect_code(y,x)
            if code is None: continue
            if code==81: self.cross[y,x]=True
            self.grid[y,x]=code; self.required_road[y,x]=True
        if removed.any():
            self.log.append({'op':'thin_to_centerline','removed':int(removed.sum()),'added':int(added.sum())})
        return int(removed.sum())
    def merge_parallel_lanes(self,min_run=10,offsets=(2,3)):
        """Two centre lines one to three cells apart are one road: keep a single line.
        Bridges, tunnels, facility access and junctions are preserved; a run that would split
        the network is rolled back."""
        road=roads(self.grid); shielded=(self.grid==81)|(self.grid==82)|near(self.facility)
        runs=rp.parallel_runs(road,min_run,offsets,skip=shielded)
        merges=[]; removed=0; h,w=self.grid.shape
        for run in sorted(runs,key=lambda z:-z['length']):
            ax=run['axis']; d=run['offset']; fixed=run['fixed']; y0=run['start']; ln=run['length']
            def cell(lane,pos):
                z=fixed if lane==0 else fixed+d
                return (pos,z) if ax==0 else (z,pos)
            road=roads(self.grid)
            live=lambda lane: sum(1 for p in range(y0,y0+ln) if road[cell(lane,p)])
            if min(live(0),live(1))<min_run: continue
            imp=[sum(1 for p in range(y0,y0+ln) if shielded[cell(lane,p)]) for lane in (0,1)]
            tot=[sum(1 for p in range(y0,y0+ln) if road[cell(lane,p)]) for lane in (0,1)]
            drop=1 if (imp[0],tot[0])>=(imp[1],tot[1]) else 0
            deg=nd.convolve(road.astype(np.uint8),b.CROSS.astype(np.uint8),mode='constant')-road
            erase=[cell(drop,p) for p in range(y0,y0+ln)]
            erase=[c for c in erase if road[c] and self.grid[c]==8 and not shielded[c] and deg[c]<=2]
            if not erase: continue
            before=int(components(roads(self.grid))[1])
            saved=[(y,x,int(self.grid[y,x])) for y,x in erase]
            for y,x in erase: self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
            self.link_diagonal_touches()
            after=int(components(roads(self.grid))[1])
            if after>before:
                for y,x,v in saved: self.grid[y,x]=v
                continue
            removed+=len(erase); merges.append({'axis':'v' if ax==0 else 'h','offset':d,'start':[int(fixed),int(y0)],'length':int(ln),'tiles':len(erase)})
        if merges: self.log.append({'op':'merge_parallel_lanes','runs':len(merges),'tiles':int(removed)})
        return merges
    def simplify_loops(self,max_area=40):
        """A small ramp ring or roundabout must read as one simple junction: keep the road
        that crosses the ring from side to side and drop the rest of the ring. A ring with no
        opposite entry is a pointless loop and is dropped entirely. Large blocks are ignored.
        """
        done=[]; H,W=self.grid.shape
        def straight(a,z):
            if a[0]==z[0]: return [(a[0],x) for x in range(min(a[1],z[1]),max(a[1],z[1])+1)]
            if a[1]==z[1]: return [(y,a[1]) for y in range(min(a[0],z[0]),max(a[0],z[0])+1)]
            return [(a[0],x) for x in range(a[1],z[1],1 if z[1]>a[1] else -1)]+[(y,z[1]) for y in range(a[0],z[0],1 if z[0]>a[0] else -1)]
        for hole in rp.enclosed_loops(roads(self.grid),max_area):
            x0,y0,x1,y1=hole['bbox']
            l=max(0,x0-1); r=min(W-1,x1+1); t=max(0,y0-1); z=min(H-1,y1+1)
            road=roads(self.grid)
            deg=nd.convolve(road.astype(np.uint8),b.CROSS.astype(np.uint8),mode='constant')-road
            ring=[(y,x) for y in range(t,z+1) for x in range(l,r+1) if road[y,x]]
            if not ring: continue
            outside=set()
            for y,x in ring:
                for v,u in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                    if 0<=v<H and 0<=u<W and road[v,u] and (v,u) not in ring: outside.add((v,u))
            cx,cy=hole['center']; keep=None
            for a in sorted(outside):
                for c2 in sorted(outside):
                    if a>=c2: continue
                    v1=np.array([a[1]-cx,a[0]-cy]); v2=np.array([c2[1]-cx,c2[0]-cy])
                    n1=np.linalg.norm(v1); n2=np.linalg.norm(v2)
                    if not n1 or not n2 or float(v1@v2)/(n1*n2)>-0.3: continue
                    line=straight(a,c2)
                    if any(self.facility[y,u] or self.terrain[y,u]!=0 for y,u in line): continue
                    if any(road[y,u] and (y,u) not in ring and (y,u) not in outside for y,u in line): continue
                    keep=set(line); break
                if keep: break
            erase=[q for q in ring if (keep is None or q not in keep) and self.grid[q]==8 and deg[q]<=2 and not near(self.facility)[q]]
            if not erase: continue
            was_road=roads(self.grid)
            before=int(components(roads(self.grid))[1]); saved=[(y,x,int(self.grid[y,x]),bool(self.required_road[y,x])) for y,x in erase]
            for y,x in erase: self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
            painted=[(y,x) for y,x in (keep or []) if not was_road[y,x] and self.terrain[y,x]==0 and not self.facility[y,x]]
            for y,x in painted: self.grid[y,x]=8; self.required_road[y,x]=True
            if int(components(roads(self.grid))[1])>before:
                for y,x,v,q in saved: self.grid[y,x]=v; self.required_road[y,x]=q
                for y,x in painted: self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
                continue
            done.append({'area':int(hole['area']),'erased':len(erase),'crossing':bool(keep)})
        if done: self.log.append({'op':'simplify_loops','loops':len(done),'tiles':int(sum(d['erased'] for d in done))})
        return done
    def link_diagonal_touches(self,max_tiles=64):
        """Roads that meet corner-to-corner look joined to a person but a four-neighbour walk
        cannot pass between them; fill the one cell the same road already occupies.
        A mountain road (82) keeps its terrain class; rivers are never bridged implicitly."""
        added=0; h,w=self.grid.shape
        for _ in range(2):
            road=roads(self.grid); added_here=0
            pairs=[]
            for y,x in zip(*np.where(road[:-1,:-1]&road[1:,1:]&~road[:-1,1:]&~road[1:,:-1])):
                pairs.append(((y,x),(y+1,x+1),((y,x+1),(y+1,x))))
            for y,x in zip(*np.where(road[:-1,1:]&road[1:,:-1]&~road[:-1,:-1]&~road[1:,1:])):
                pairs.append(((y,x+1),(y+1,x),((y,x),(y+1,x+1))))
            for (ay,ax),(by,bx),gaps in pairs:
                if added>=max_tiles: break
                codes={int(self.grid[ay,ax]),int(self.grid[by,bx])}
                for v,u in gaps:
                    if road[v,u] or self.facility[v,u]: continue
                    if self.terrain[v,u]==0: code=8
                    elif self.terrain[v,u]==3 and 82 in codes: code=82
                    elif self.terrain[v,u]==2 and 81 in codes and (self.cross[v,u] or self.river_source[v,u]):
                        # A diagonal staircase bridge is still one deck: fill its own cell. A deck
                        # that meets the far-bank road corner-to-corner gets the same one cell,
                        # so the crossing is four-neighbour walkable on both banks.
                        self.grid[v,u]=81; self.cross[v,u]=True; added+=1; added_here+=1; break
                    else: continue
                    self.grid[v,u]=code; added+=1; added_here+=1; break
            if not added_here: break
        if added: self.log.append({'op':'join_diagonal_touches','tiles':int(added)})
        return added
    def network_fix(self,max_gap=8,target=None):
        max_gap=max(0,min(8,int(max_gap)))
        g=self.grid; before=g.copy()
        links=self.link_components(max_gap,target)
        remaining=int(components(roads(g))[1])
        if remaining<=1: self.notes=[n for n in self.notes if '도로망 연결 미완료' not in n]
        self.log.append({'op':'connect_roads','changed':int((g!=before).sum()),'max_off_source':max_gap,'links':links,'remaining_components':remaining})
    def drop_unlinkable_fragments(self,limit=6):
        """Remove only tiny raster leftovers that no real road can reach and that carry no
        selected route; a mapped named corridor is never deleted this way."""
        removed=[]; g=self.grid; labs,n,sizes=components(roads(g))
        if n<=1: return removed
        root=int(np.argmax(sizes)); footprints=getattr(self,'route_footprints',{})
        for i in range(1,n+1):
            if i==root or sizes[i]>limit: continue
            m=labs==i
            if any((m&f).any() for f,_ in footprints.values()): continue
            ys,xs=np.where(m)
            for y,x in zip(ys,xs):
                self.grid[y,x]=self.terrain[y,x]; self.required_road[y,x]=False
            removed.append({'tiles':int(sizes[i]),'bbox':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]})
        if removed: self.log.append({'op':'drop_fragments','removed':removed})
        return removed
    def facility_fix(self):
        for code in (5,6):
            lab,n,_=components(self.grid==code)
            for i in range(1,n+1):
                m=lab==i; touch=near(m)&~m
                if (touch&roads(self.grid)).any(): continue
                goal=touch&self.road_allowed_now()
                path=shortest(roads(self.grid),goal,self.road_allowed_now(),self.road_preferred|roads(self.grid),8,200)
                if path: self.paint_road(path)
                self.log.append({'op':'facility_access','code':code,'component':i,'path_tiles':len(path)})
    def river_fix(self):
        before=self.grid.copy(); current=water(self.grid)|self.hidden
        # Connect selected pieces only within mapped river evidence; do not join independent basins.
        for sid in np.unique(self.source_labels[current]):
            if not sid: continue
            allowed=(self.source_labels==sid)&~self.facility&np.isin(self.terrain,[0,2])&(~roads(self.grid)|self.cross)
            sel=current & (self.source_labels==sid)
            joined,_=connected_network(sel,self.source_water,allowed|sel,preserve=True)
            for y,x in zip(*np.where(joined&~current)):
                if self.grid[y,x]==8 and self.cross[y,x]: self.grid[y,x]=81
                elif self.grid[y,x] in (0,2): self.grid[y,x]=2
            current=water(self.grid)|self.hidden
        self.log.append({'op':'connect_rivers','changed':int((self.grid!=before).sum())})
    def auto(self):
        self.protect_facilities()
        self.river_fix(); self.network_fix(); self.facility_fix()
        if components(roads(self.grid))[1]>1: self.network_fix()
        self.drop_unlinkable_fragments()
        if components(roads(self.grid))[1]>1: self.network_fix()
        # Two carriageways one to three cells apart are one road: collapse them before
        # junctions and open ends are judged. Ramp rings become simple junctions.
        self.link_diagonal_touches(); self.merge_parallel_lanes(); self.thin_to_centerline()
        self.merge_loop_ladders(); self.simplify_loops()
        # route-first 8차: 도로 인식(중심선) 직후·끊어진 길을 잇기 전에 대각선과 지그재그를
        # 직선 + 1~2칸 대각선 + 직각으로 정리한다(설치된 경우에만).
        if hasattr(self,'linearize_roads'): self.linearize_roads()
        if components(roads(self.grid))[1]>1: self.network_fix()
        # A network can be one component and still show roads that stop just short of the
        # road they run into, or meet it only corner-to-corner. Close those where the real
        # mapped road already continues, then close very short gaps on plain dry land.
        # First, though: a run that ends in open ground carries on in its own overall heading
        # for at most half its own length and joins the first road it meets (L/2 rule).
        self.extend_ends()
        self.link_diagonal_touches(); self.close_open_ends(); self.close_open_ends(max_span=6)
        self.close_short_gaps(); self.trim_short_stubs(3,respect_source=False)
        # Every bridge must reach the opposite bank; the passes above can expose or cut one.
        self.fix_bridges()
        # A bridge removed for not reaching the far bank can leave a run that now runs on in
        # its heading, so the L/2 rule gets the last word before the map is measured.
        self.extend_ends()
        # A joined gap or a finished bridge can enclose a new one-cell pocket, and clearing a
        # ring can expose a short end: settle both rules before the map is measured.
        for _ in range(2):
            self.close_short_gaps(); self.trim_short_stubs(2)
            self.merge_loop_ladders(); self.simplify_loops(); self.trim_short_stubs(2,respect_source=False)
        self.fix_bridges(); self.close_short_gaps()
        if components(roads(self.grid))[1]>1: self.network_fix()
        # Rule 2 before rule 1: a road cut by an airport or port is taken around the
        # facility's outer ring, never through it. Then no branch is left dangling in a
        # field: one that cannot be joined to a road, border or facility is cut back to
        # its junction, and a facility tile is never allowed to become a road tile.
        self.connect_around_facilities()
        self.prune_dead_ends()
        self.protect_facilities()
        # A cut can leave a bridge deck that now reaches one bank only, so the bridge rule
        # gets the next word, and any end a removed deck leaves is settled once more.
        self.fix_bridges(); self.prune_dead_ends(); self.protect_facilities()
        if len(self.unallowed_open_ends())>0: self.prune_dead_ends()
        # The fixed band has a floor too: when the cut took the map under it, the road that
        # can still reach another road is extended inside the band's room (it only joins to
        # existing roads, so it cannot create a new open end).
        lo=rp.density_band()[0]
        if float(roads(self.grid).mean())<lo:
            need=int(lo*self.grid.size-roads(self.grid).sum())
            if need>0:
                self.extend_ends(budget=max(48,need)); self.close_short_gaps(budget=max(24,need//2))
                self.link_diagonal_touches(); self.fix_bridges()
        # The 'not connected' note belongs to the pre-repair draft; a fragment dropped since then
        # must not leave it behind in an approved report.
        if components(roads(self.grid))[1]<=1:
            self.notes=[n for n in self.notes if '도로망 연결 미완료' not in n]
        return self
    def point(self,p):
        if not isinstance(p,list) or len(p)!=2 or any(type(x)!=int or not 0<=x<500 for x in p): raise ValueError('tile coordinate [x,y] required')
        return p[1],p[0]
    def local(self,action):
        op=action.get('op')
        before=self.grid.copy()
        self._local(action)
        # A command that changes nothing must not be repeated forever instead of fixing the map.
        if np.array_equal(self.grid,before) and op in ('connect_roads','connect_component','connect_rivers','facility_access','draw_road','draw_river','trim_spur','close_ends','extend_ends','short_gaps','merge_lanes','simplify_loops','fix_bridges','prune_ends','route_facilities'):
            raise ValueError('action produced no tile change')
    def _local(self,action):
        op=action.get('op')
        if op=='connect_roads': self.network_fix(action.get('max_gap',8)); return
        if op=='close_ends': self.link_diagonal_touches(); self.close_open_ends(action.get('max_span',8)); return
        if op=='extend_ends': self.extend_ends(float(action.get('max_fraction',0.5)),int(action.get('min_length',4))); return
        if op=='short_gaps': self.close_short_gaps(action.get('max_gap',6)); return
        if op=='merge_lanes': self.merge_parallel_lanes(); return
        if op=='simplify_loops': self.simplify_loops(); return
        if op=='fix_bridges': self.fix_bridges(); return
        if op=='prune_ends': self.prune_dead_ends(); return
        if op=='route_facilities': self.connect_around_facilities(); return
        if op=='connect_component':
            target=None; point=action.get('point'); box=action.get('bbox')
            labs,n,_=components(roads(self.grid))
            if point is not None:
                y,x=self.point(point)
                if not 1<=labs[y,x]<=n: raise ValueError('point is not on a road component')
                target=labs==int(labs[y,x])
            elif isinstance(box,list) and len(box)==4 and all(type(v)==int for v in box):
                x0,y0,x1,y1=box; m=np.zeros_like(self.grid,bool); m[max(0,y0):y1+1,max(0,x0):x1+1]=True
                target=roads(self.grid)&m
                if not target.any(): raise ValueError('bbox contains no road')
            else: raise ValueError('connect_component needs point or bbox')
            self.network_fix(action.get('max_gap',8),target=target); return
        if op=='connect_rivers': self.river_fix(); return
        if op=='facility_access': self.facility_fix(); return
        if op=='move_airport':
            from shapely.geometry import Point
            if not hasattr(self,'frame'): raise ValueError('facility source evidence unavailable')
            name=action.get('name'); records=self.details.get('airport_details',[])
            record=next((a for a in records if a.get('name')==name),None)
            if record is None: raise ValueError('unknown existing airport')
            old=list(record['rectangle']); ox,oy,w,h=old; y,x=self.point(action.get('top_left'))
            if min(x,y,500-x-w,500-y-h)<5: raise ValueError('airport edge margin')
            actual=Point(*record['actual_tile']); target=Point(x+w/2,y+h/2)
            permitted=name in getattr(self.frame,'airport_relocation_names',set()) and record.get('relocated') is True
            if not b.allowed_facility_move(self.frame,actual,target,7000 if permitted else 200): raise ValueError('airport relocation exceeds evidence/distance or crosses main river')
            trial=self.grid.copy(); trial[oy:oy+h,ox:ox+w]=self.terrain[oy:oy+h,ox:ox+w]
            if not np.all(trial[y:y+h,x:x+w]==0): raise ValueError('airport must occupy free land, not road/water/mountain')
            trial[y:y+h,x:x+w]=6; self.grid=trial
            self.airports[self.airports.index(old)]=[x,y,w,h]
            record.update(b.relocation_record(self.frame,name,'airport',actual,target)); record['rectangle']=[x,y,w,h]; record['relocated']=bool(permitted)
            self.details['facility_relocations']=[a for a in self.details.get('facility_relocations',[]) if not(a.get('kind')=='airport' and a.get('name')==name)]
            if permitted: self.details['facility_relocations'].append(copy.deepcopy(record))
            self.facility=np.isin(trial,[5,51,6]); self.facility_grid=trial.copy()
            self.log.append({'op':op,'name':name,'from':old,'to':[x,y,w,h]}); return
        if op=='trim_spur':
            y,x=self.point(action.get('point')); r=roads(self.grid); path=[]; prev=None
            if not r[y,x]: raise ValueError('spur endpoint is not road')
            def neighbors(y,x):
                return [(v,u) for v,u in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)) if 0<=v<500 and 0<=u<500 and r[v,u]]
            if len(neighbors(y,x))!=1: raise ValueError('spur must start at a degree-one endpoint')
            for _ in range(9):
                if self.grid[y,x]!=8 or min(x,y,499-x,499-y)<2 or near(self.facility)[y,x]: raise ValueError('protected road endpoint')
                ns=neighbors(y,x)
                if len(ns)>2: break
                path.append((y,x)); nxt=[p for p in ns if p!=prev]
                if len(nxt)!=1: raise ValueError('not a branch attached to a junction')
                prev=(y,x); y,x=nxt[0]
            if not 1<=len(path)<=8 or len(neighbors(y,x))<3: raise ValueError('not a short spur')
            # Only an unsupported raster spur may be removed, not a mapped named segment.
            if any(self.road_source[v,u] for v,u in path): raise ValueError('mapped source road cannot be trimmed locally')
            for v,u in path: self.grid[v,u]=self.terrain[v,u]; self.required_road[v,u]=False
            self.log.append({'op':op,'point':action['point'],'tiles':len(path)}); return
        if op not in ('draw_road','draw_river'): raise ValueError('unsupported edit')
        pts=[self.point(p) for p in action.get('points',[])]
        if not 2<=len(pts)<=32: raise ValueError('2–32 waypoints required')
        # AI may draw a local line with explicit waypoints; no remote code, no arbitrary terrain overwrite.
        path=[]
        for (y,x),(v,u) in zip(pts,pts[1:]):
            if abs(x-u)+abs(y-v)>32: raise ValueError('waypoint span >32 tiles')
            while (y,x)!=(v,u):
                if abs(u-x)>=abs(v-y) and x!=u: x+=1 if u>x else -1
                elif y!=v: y+=1 if v>y else -1
                path.append((y,x))
        path=[pts[0]]+path
        if len(path)>100: raise ValueError('edit too long')
        if op=='draw_road':
            a=self.road_allowed_now(); existing=roads(self.grid)
            if not all(a[y,x] for y,x in path): raise ValueError('illegal road terrain')
            if sum(not self.road_preferred[y,x] and not existing[y,x] for y,x in path)>8: raise ValueError('too many invented road cells')
            if not all(near(existing)[y,x] for y,x in (path[0],path[-1])): raise ValueError('road edit must join existing road ends')
            self.paint_road(path)
        else:
            if not all(self.source_water[y,x] and not self.facility[y,x] and self.grid[y,x] in (0,2,81) for y,x in path): raise ValueError('river edit outside mapped water')
            if not all(near(water(self.grid)|self.hidden)[y,x] for y,x in (path[0],path[-1])): raise ValueError('river edit must join mapped water ends')
            if self.source_labels[path[0]]!=self.source_labels[path[-1]]: raise ValueError('different water systems')
            for y,x in path:
                if self.grid[y,x]==0: self.grid[y,x]=2
        self.log.append({'op':op,'points':action['points'],'tiles':len(path)})
    def metrics(self):
        g=self.grid; r=roads(g); w=water(g)|self.hidden; rl,rn,rs=components(r); wl,wn,ws=components(w)
        errors=b.validate(g,self.airports)
        errors.extend(x for x in self.initial_errors if x not in errors and x not in ('강 연결 오류','원자료 수역과 불일치','원자료 산지와 불일치','산 이외의 지형에 82 생성'))
        if rn>1: errors.append('도로망 분리: '+str(rn))
        if (self.required_road&~r).any(): errors.append('선택된 도로 삭제')
        if (self.required_water&~water(g)).any(): errors.append('선택된 수면 삭제')
        if ((self.terrain==1)&~np.isin(g,[1,51])).any(): errors.append('바다 지형 훼손')
        if ((self.terrain==2)&~np.isin(g,[2,81])).any(): errors.append('강 지형 훼손')
        if ((self.terrain==3)&~np.isin(g,[3,82])).any(): errors.append('산 지형 훼손')
        if ((g==81)&~(self.cross&((self.terrain==2)|self.river_source))).any(): errors.append('근거 없는 교량')
        if ((g==82)&(self.terrain!=3)).any(): errors.append('산 외 터널')
        if (g[self.facility]!=self.facility_grid[self.facility]).any(): errors.append('시설 임의 변경')
        route_gaps=[]
        # Cells cut on purpose by prune_dead_ends(), and their 8-cell neighbourhood, are not
        # counted as a lost route: the painted line can sit a few cells off the source line.
        near_pruned=nd.binary_dilation(self.pruned,structure=b.CROSS,iterations=8) if self.pruned.any() else self.pruned
        if getattr(self,'route_footprints',{}):
            d=nd.distance_transform_edt(~r) if r.any() else np.full(g.shape,1000)
            for ident,(footprint,name) in self.route_footprints.items():
                absent=footprint&(d>8)&~near_pruned; total=int(footprint.sum()); lost=int(absent.sum())
                if lost>=max(8,math.ceil(total*.08)):
                    yy,xx=np.where(absent)
                    route_gaps.append({'id':ident,'name':name,'missing_tiles':lost,'source_tiles':total,'bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]})
            if route_gaps: errors.append('선택 도로 주요 구간 누락: '+str(len(route_gaps)))
        # Cells removed on purpose by prune_dead_ends() are excluded from that check above;
        # they are reported here so a large cut is never invisible in the record.
        pruned_route_tiles=int(sum((footprint&self.pruned).sum() for footprint,_ in getattr(self,'route_footprints',{}).values()))
        river_gaps=[]
        for sid in np.unique(self.source_labels[w]):
            if not sid: continue
            ids=np.unique(wl[w&(self.source_labels==sid)]); ids=ids[ids>0]
            if len(ids)>1: river_gaps.append({'source_system':int(sid),'parts':int(len(ids))})
        if river_gaps: errors.append('동일 수계 단절: '+str(len(river_gaps)))
        access=[]
        for code in (5,6):
            labels,n,_=components(g==code)
            for i in range(1,n+1):
                if not (near(labels==i)&r).any(): access.append({'code':code,'component':i})
        if access: errors.append('도로 미연결 시설: '+str(len(access)))
        bridges=self.bridge_audit()
        half=[a for a in bridges if not a['two_bank']]
        if half: errors.append('양안 미연결 교량: '+str(len(half)))
        # Rule 1: no road may stop in open ground. A frame exit or a road that stops against
        # an airport, port or pier boundary is the only permitted open end.
        ring=self.facility_touch()
        bad_ends=[(y,x) for y,x in self.open_ends() if not ring[y,x]]
        # A branch that hangs off a junction can be cut back; a network that is a single
        # open-ended line has no junction anywhere and is reported separately.
        branch_ends=[(y,x) for y,x in bad_ends if self.road_run(y,x)[1]]
        if branch_ends: errors.append('허용되지 않은 막다른 도로 끝: '+str(len(branch_ends)))
        # Rule 2: no road may run into a facility on one side and out the other; the detour
        # follows the facility's outer ring. An unresolved pair is a hard error.
        facility_crossings=self.facility_road_crossings()
        if facility_crossings: errors.append('공항·항구 관통 도로: '+str(len(facility_crossings)))
        prune_events=[x for x in self.log if x.get('op')=='prune_dead_ends']
        pruned={'branches':sum(int(x['removed']) for x in prune_events),'tiles':sum(int(x['tiles']) for x in prune_events),
                'not_pruned':sum(len(x.get('not_pruned') or []) for x in prune_events)}
        detours=[d for x in self.log if x.get('op')=='connect_around_facilities' for d in x.get('detours') or []]
        facility_detour={'connected':len(detours),'tiles':sum(int(d.get('added',0)) for d in detours),'unresolved':len(facility_crossings)}
        lane_runs=rp.parallel_runs(r,10,(2,3))
        duplicate=int(rp.lane_cells_from_runs(lane_runs,r.shape).sum())
        loops=len(rp.enclosed_loops(r,40))
        short_gaps=self.short_gap_ends(6)
        ext=[x for x in self.log if x.get('op')=='extend_ends']
        extended={'events':len(ext),'links':sum(len(x['links']) for x in ext),'tiles':sum(int(x['tiles']) for x in ext),
                  'bridge_tiles':sum(int(l.get('bridge_tiles',0)) for x in ext for l in x['links']),
                  'tunnel_tiles':sum(int(l.get('tunnel_tiles',0)) for x in ext for l in x['links']),
                  'longest_run':max([int(l['run_length']) for x in ext for l in x['links']] or [0])}
        frac=float(r.mean()); lo,hi=rp.density_band()
        density={'road_fraction':round(frac,5),'target':rp.ROAD_FRACTION_TARGET,'band':[lo,hi],'in_band':bool(lo<=frac<=hi),
                 'road_tiles':int(r.sum()),'target_tiles':rp.density_target(),'surplus_tiles':int(max(0,r.sum()-hi*r.size))}
        if frac>hi: errors.append('도로 밀도 고정 상한 초과: %.3f > %.3f'%(frac,hi))
        def regions(labels,sizes):
            ret=[]
            for i in np.argsort(sizes)[::-1][:16]:
                if i==0 or sizes[i]==0: continue
                y,x=np.where(labels==i); ret.append({'id':int(i),'tiles':int(sizes[i]),'bbox':[int(x.min()),int(y.min()),int(x.max()),int(y.max())]})
            return ret
        return {'errors':errors,'road_components':int(rn),'river_components':int(wn),'river_gaps':river_gaps,'route_gaps':route_gaps,'facility_access_missing':access,'road_fraction':float(r.mean()),'open_road_ends':len(branch_ends),'open_ends_at_facility':len(self.open_ends())-len(bad_ends),'open_ends_no_junction':len(bad_ends)-len(branch_ends),'counts':{str(int(k)):int(v) for k,v in zip(*np.unique(g,return_counts=True))},'road_regions':regions(rl,rs),'river_regions':regions(wl,ws),'independent_source_systems':int(len(np.unique(self.source_labels[w]))-int((self.source_labels[w]==0).any())),
                'density':density,'bridges':{'components':len(bridges),'two_bank':len(bridges)-len(half),'half_connected':len(half),'cells':int((g==81).sum()),'unresolved':[a['bbox'] for a in half]},
                'parallel':{'runs':len(lane_runs),'duplicate_cells':duplicate},'small_loops':loops,
                'short_gap_ends':short_gaps,'open_ends':len(self.open_ends()),'extend_ends':extended,
                'prune_dead_ends':pruned,'pruned_route_tiles':pruned_route_tiles,'facility_detour':facility_detour,'facility_crossings':facility_crossings[:12],
                'open_end_tiles':[[int(x),int(y)] for y,x in branch_ends[:40]]}
