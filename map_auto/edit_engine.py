"""Persistent, constrained tile editor. AI supplies data commands, never executable code."""
import collections, copy, heapq, math
import numpy as np
from scipy import ndimage as nd
import build as b
from connectivity import components, orthogonalize, connected_network

ROAD_CODES=[8,81,82]

def roads(g): return np.isin(g,ROAD_CODES)
def water(g): return np.isin(g,[2,81])
def near(m,n=1): return nd.binary_dilation(m,structure=b.CROSS,iterations=n) if n else m.copy()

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
        z=copy.copy(self); z.grid=self.grid.copy(); z.required_road=self.required_road.copy(); z.facility=self.facility.copy(); z.facility_grid=self.facility_grid.copy(); z.airports=copy.deepcopy(self.airports); z.details=copy.deepcopy(getattr(self,"details",{})); z.log=copy.deepcopy(self.log); return z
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
        self.river_fix(); self.network_fix(); self.facility_fix()
        if components(roads(self.grid))[1]>1: self.network_fix()
        self.drop_unlinkable_fragments()
        if components(roads(self.grid))[1]>1: self.network_fix()
        # A network can be one component and still show roads that stop just short of the
        # road they run into, or meet it only corner-to-corner. Close those where the real
        # mapped road already continues, then re-check that nothing was left dangling.
        self.link_diagonal_touches(); self.close_open_ends()
        self.close_open_ends(max_span=6)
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
        if np.array_equal(self.grid,before) and op in ('connect_roads','connect_component','connect_rivers','facility_access','draw_road','draw_river','trim_spur','close_ends'):
            raise ValueError('action produced no tile change')
    def _local(self,action):
        op=action.get('op')
        if op=='connect_roads': self.network_fix(action.get('max_gap',8)); return
        if op=='close_ends': self.link_diagonal_touches(); self.close_open_ends(action.get('max_span',8)); return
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
        if getattr(self,'route_footprints',{}):
            d=nd.distance_transform_edt(~r) if r.any() else np.full(g.shape,1000)
            for ident,(footprint,name) in self.route_footprints.items():
                absent=footprint&(d>8); total=int(footprint.sum()); lost=int(absent.sum())
                if lost>=max(8,math.ceil(total*.08)):
                    yy,xx=np.where(absent)
                    route_gaps.append({'id':ident,'name':name,'missing_tiles':lost,'source_tiles':total,'bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]})
            if route_gaps: errors.append('선택 도로 주요 구간 누락: '+str(len(route_gaps)))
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
        def regions(labels,sizes):
            ret=[]
            for i in np.argsort(sizes)[::-1][:16]:
                if i==0 or sizes[i]==0: continue
                y,x=np.where(labels==i); ret.append({'id':int(i),'tiles':int(sizes[i]),'bbox':[int(x.min()),int(y.min()),int(x.max()),int(y.max())]})
            return ret
        return {'errors':errors,'road_components':int(rn),'river_components':int(wn),'river_gaps':river_gaps,'route_gaps':route_gaps,'facility_access_missing':access,'road_fraction':float(r.mean()),'open_road_ends':len(self.open_ends()),'counts':{str(int(k)):int(v) for k,v in zip(*np.unique(g,return_counts=True))},'road_regions':regions(rl,rs),'river_regions':regions(wl,ws),'independent_source_systems':int(len(np.unique(self.source_labels[w]))-int((self.source_labels[w]==0).any()))}
