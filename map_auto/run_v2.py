#!/usr/bin/env python3
"""MAP AUTO 2.0: draft -> deterministic repair -> AI-directed transaction -> final audit."""
import argparse, copy, hashlib, io, json, os, re, sys, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import ai_agent as ai
import build as b
import prepare_v2 as prep
from prepare_v2 import prepare_city
from edit_engine import Editor as LegacyEditor, roads, water
import road_continuity_v1 as rc
# ROUTE_FIRST_V1: use a dedicated subclass, preserving legacy editor and tests.
class RouteFirstEditor(LegacyEditor):
    pass
rc.install(RouteFirstEditor)
Editor=RouteFirstEditor

VERSION='2.2.2'
RULES=ai.RULES.replace('all retained rivers must be logically connected (including river cells under roads)','retained rivers must be connected within each actual water system; independently mapped systems may remain separate').replace('not invented straight links','short land-only abstract links up to 8 off-source cells are allowed where necessary')+' Every bridge (81) must be joined to a road on both banks; a bridge hanging over water is a hard error, not a style note. Only source-backed or forward-directional end repairs are allowed. Short lateral links and ramp rings must not be used to hide missing route sections. The road network is thinned to one-cell centre lines and its density is locked to the fixed 3.75-4.25% band; do not request a thicker line or a denser/sparser network. Airport footprint must stay >=5 tiles from every edge; all airports and ports must touch the road network. Map size fixed 25km. No forced river links between independent systems. Every road tile (8/81/82) must form ONE four-neighbor network. Every road must end at a junction, the map frame, or an airport, port or pier boundary: an end left in open ground is a hard defect unless it is an unselected short raster spur that can safely be removed. Restore important named routes instead of cutting them back. A road is never drawn through an airport, port or pier; where a road ran into a facility from both sides it is taken around the facility one-cell outer ring instead, so the 40x16/16x40 airport rectangle and every port and pier footprint stay exactly as they are. metrics.open_road_ends and metrics.facility_detour.unresolved must both be 0 before any approval; an error named 허용되지 않은 막다른 도로 끝 or 공항·항구 관통 도로 is a hard error. A road that stops at an airport, port or pier boundary is that facility access road: the spec requires every airport and port to touch the road network, so such a road is correct and is never a crossing and never a defect. A crossing exists only when one road reaches the same facility on two opposite sides; metrics.facility_crossings lists exactly those pairs, so an empty list means there is none. prune_ends and route_facilities are automatic repair steps that change nothing when nothing is wrong: never request them when metrics shows open_road_ends 0 or facility_crossings empty, and never withhold approval for a facility access road. connect_roads and connect_component link separate road parts along real mapped roads of any drivable class (long real-road connections are allowed, at most 8 invented off-source cells); they never invent a long straight road. A connected network may still have a broken main alignment. Report such defects using road_continuity; frame exits and genuine facility accesses are valid ends. Never repeat a command that changed no tile and never re-review an identical map: analyze why it failed and use a different tool or a different named road.'

# Keep other original rules, but remove the inherited nearest-road obligation.
RULES=RULES.replace('A road end that stops within 6 cells of another road on dry land must be joined; short raster protrusions are trimmed.', 'A nearby road alone is never evidence that a route should join sideways.')
RULES=RULES+'\n'+rc.PROMPT
ai.RULES=RULES
prep.RULES=RULES

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)

def cache_mode(no_ai_cache=False):
    """Apply the workflow's use_cache choice before any AI call: reuse answers from the cache,
    or run with a fresh AI cache where every stage is a real model call (new answers are still
    written back to the cache, and the OSM/terrain cache is untouched)."""
    if no_ai_cache: os.environ['NEWMAP_NO_AI_CACHE']='1'
    else: os.environ.pop('NEWMAP_NO_AI_CACHE',None)
    return 'fresh' if not ai.ai_cache_enabled() else 'reuse'

def ai_mode():
    return 'fresh' if not ai.ai_cache_enabled() else 'reuse'

def progress(out,code,stage,round=0,**kwargs):
    obj={'version':VERSION,'city':code,'stage':stage,'round':round,'max_rounds':10,'ai_cache':ai_mode(),'updated':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs}
    write(out/'run-status.json',obj); print('MAPAUTO',json.dumps(obj,ensure_ascii=False),flush=True)

def digest(g): return hashlib.sha256(g.tobytes()).hexdigest()

def crop_pair(raw,g,regions):
    # Explicit pixel coordinates for the AI; raw reference is rendered at same frame.
    ref=Image.open(io.BytesIO(raw)).convert('RGB').resize((500,500),Image.Resampling.NEAREST)
    made=Image.open(io.BytesIO(ai.png(g))).convert('RGB')
    tiles=[]
    for reg in regions[:4]:
        x,y,u,v=reg['bbox']; cx=(x+u)//2; cy=(y+v)//2
        l=max(0,min(420,cx-40)); t=max(0,min(420,cy-40)); box=(l,t,l+80,t+80)
        panel=Image.new('RGB',(480,264),'white'); draw=ImageDraw.Draw(panel)
        panel.paste(ref.crop(box).resize((240,240),Image.Resampling.NEAREST),(0,24)); panel.paste(made.crop(box).resize((240,240),Image.Resampling.NEAREST),(240,24)); draw.text((4,4),f'OSM ({l},{t}) to ({l+79},{t+79})',fill='black'); draw.text((244,4),'GAME / same coordinates',fill='black')
        f=io.BytesIO(); panel.save(f,format='PNG'); tiles.append(f.getvalue())
    return tiles

def score(m):
    # Hard errors first, then how many defects sit behind one error string; density is not a
    # universal quality cutoff but it must stay inside the fixed band.
    broken=(m.get('bridges') or {}).get('half_connected',0)+max(0,m['road_components']-1)+sum(x['parts']-1 for x in m['river_gaps'])+len(m['facility_access_missing'])+sum(x['missing_tiles'] for x in m.get('route_gaps',[]))+(len(m.get('short_gap_ends') or []))
    continuity=m.get('road_continuity') or {}
    broken+=sum(int(continuity.get(k,0)) for k in ('unsupported_short_links','open_ends','missing_route_runs'))
    return (len(m['errors']),broken,max(0,m['road_fraction']-ai.rp.density_band()[1]))

def review_valid(r):
    return isinstance(r,dict) and type(r.get('approved')) is bool and isinstance(r.get('issues'),list) and isinstance(r.get('actions'),list) and type(r.get('quality')) in (int,float) and 0<=r['quality']<=100

def audit_valid(r):
    return isinstance(r,dict) and type(r.get('approved')) is bool and isinstance(r.get('issues'),list) and type(r.get('quality')) in (int,float) and 0<=r['quality']<=100

def review_context(ctx):
    """Keep every catalog ID and the evidence needed for edits, without repeated field names."""
    c={k:v for k,v in ctx.items() if k!='catalog'}
    cat=ctx.get('catalog') or {}
    c['catalog']={k:[r[:9] for r in v] for k,v in cat.items()}
    c['sources']=[{'title':s.get('title',''),'url':s.get('url','')} for s in (ctx.get('sources') or [])[:6]]
    return c

def review_metrics(m):
    keep={k:m.get(k) for k in ('errors','road_components','river_components','river_gaps','route_gaps','facility_access_missing','road_fraction','independent_source_systems','open_road_ends','open_ends_at_facility','prune_dead_ends','facility_detour','facility_crossings')}
    keep['road_regions']=(m.get('road_regions') or [])[:6]
    keep['river_regions']=(m.get('river_regions') or [])[:4]
    counts=m.get('counts') or {}
    keep['counts']={k:counts[k] for k in ('8','81','82','2','3','5','51','6') if k in counts}
    keep['road_continuity']=m.get('road_continuity',{})
    return keep

def review_history(history):
    out=[]
    for h in history[-2:]:
        r=h.get('review') or {}
        out.append({'round':h.get('round'),'issues':(r.get('issues') or [])[:3],'actions':(r.get('actions') or [])[:3],'rejected':(h.get('transaction') or {}).get('reason')})
    return out

def command_plan(plan,actions,ctx):
    p=copy.deepcopy(plan); rebuild=False
    for a in actions:
        if not isinstance(a,dict): raise ValueError('action must be object')
        op=a.get('op'); field=a.get('field')
        if op not in ('select','drop','width'): continue
        if field not in ('roads','rivers'): raise ValueError('invalid field')
        rows=ctx['catalog']['road' if field=='roads' else 'river']; ident=a.get('id')
        if ident not in {r[0] for r in rows}: raise ValueError('unknown feature ID')
        items={x['id']:x for x in p[field]}
        if op=='drop': items.pop(ident,None)
        else:
            if op=='width' and ident not in items: raise ValueError('width for unselected feature')
            item={'id':ident,'width':a.get('width',1)}
            if field=='rivers': item['banks']=a.get('banks',items.get(ident,{}).get('banks','actual'))
            items[ident]=item
        checked=ai.checked_subset(list(items.values()),rows,field)
        if checked is None: raise ValueError('invalid named feature command')
        p[field]=checked; rebuild=True
    p=ai.preserve_main_rivers(p,plan,ctx)
    return p,rebuild and ai.plan_signature(p)!=ai.plan_signature(plan)

def run_city(city,out,rounds=10):
    code=str(city['code']); progress(out,code,'research')
    frame,center,anchors,groups,rest,elev,raw,ctx,plan,required,folder=prepare_city(city,25,out)
    # Hold indispensable accepted landmarks and actual facility placement evidence across revisions.
    static_errors=[]
    if set(center['omitted'])&set(center['accepted_landmarks']): static_errors.append('필수 유명 지역 미포함')
    if elev is None: static_errors.append('고도 자료 없음')
    ctx['center_policy']['accepted_facilities']=center['accepted_facilities']
    # One immutable raw-edge graph per city and final frame; reused by density builds.
    continuity_source=rc.build_evidence(groups,rest,frame,b.geom)
    def build_editor(p,lock=True):
        # Fixed density: the plan's named roads are trimmed or extended until the repaired
        # map sits inside the same band for every city and every run.
        if lock:
            def measure(q):
                ed=build_editor(q,lock=False); ed.auto(); m=ed.metrics()
                # The density band is measured on the repaired map (after the dead-end cut),
                # so pruning a branch is compensated by the named-road budget the lock keeps:
                # every run still lands inside the same fixed band.
                return ed,m
            previous=(p.get('density_lock') or {}).get('roads')
            if isinstance(previous,list) and previous==[x['id'] for x in p.get('roads',[])]:
                # This exact road set is already inside the band: one build, no lock loop.
                ed=build_editor(p,lock=False); ed.auto()
                ed.details=dict(getattr(ed,'details',{}) or {}); ed.details['density_lock']=p.get('density_lock')
                return ed,p
            e,used,mm,info=ai.lock_road_density(p,ctx,measure)
            e.details=dict(getattr(e,'details',{}) or {}); e.details['density_lock']=info
            return e,used
        filtered=ai.choose(groups,rest,p)
        frame.ai_airports=[anchors[x['id']] for x in p.get('airports',[]) if x['id'] in anchors]
        frame.airport_relocation_names={v[2] for v in frame.relocatable_facilities.values() if v[1]=='airport'}
        grid,airports,ports,notes,errors,terrain=b.build(frame,filtered,elev)
        unresolved=list(frame.facility_unresolved)
        if len(airports)!=len(frame.ai_airports): unresolved.append('선택된 공항 미배치')
        if any('해안선이 닫히지' in n or '항구/부두 배치 실패' in n for n in notes): unresolved.append('해안선 또는 항구 배치 확인 필요')
        if required is None and any(str(x).startswith('A') for x in center['accepted_facilities']): unresolved.append('중요 공항 미선택')
        for item in unresolved: errors.append(str(item))
        if ctx['catalog'].get('road') and not p['roads']: errors.append('실제 도로 후보가 있으나 선택된 도로 없음')
        e=Editor(grid,terrain,frame,airports,notes,errors+static_errors)
        # Verify that each selected named route survives rasterization, allowing up to
        # 8 cells for riverside shifts and merged carriageways.
        footprints={}
        for item in p['roads']:
            z=groups[item['id']]; footprint=np.zeros_like(grid,bool)
            for source,_ in z['elements']:
                tags=source.get('tags',{})
                if tags.get('highway') in ai.rp.LINKS: continue
                geom=b.geom(source,frame)
                if geom is not None: footprint|=b.line_mask(geom)
            if footprint.any(): footprints[item['id']]=(footprint,z['name'])
        e.route_footprints=footprints
        e.continuity_source=continuity_source
        e.continuity_selected=frozenset(str(x['id']) for x in p['roads'])
        e.frame=frame
        e.details={'airport_details':copy.deepcopy(frame.airport_details),'facility_relocations':copy.deepcopy(frame.facility_relocations),'ports':ports,'source_road_stats':copy.deepcopy(frame.network_stats['roads']),'source_river_stats':copy.deepcopy(frame.network_stats['rivers'])}
        return e
    history=[]; seen=set(); accepted_actions=[]
    # Deterministic repair runs before any AI review, so a review costs quota only when the
    # hard rules are already satisfied or a genuinely new correction is needed.
    def report(e,p,m,status,i,review=None,reason=None):
        return {'version':VERSION,'city':city,'status':status,'round':i,'max_rounds':rounds,'ai_cache':ai_mode(),'center':[frame.lat,frame.lon],'center_policy':{k:center[k] for k in ('original_center','final_center','shift_km','omitted','main_river_guards')},'km':25,'tile_m':50,'tile_px':32,'model_trace':list(ai.MODEL_TRACE),'metrics':{**m,**e.details,'airports':e.airports,'notes':e.notes},'review':review,'stop_reason':reason,'plan':p,'edit_log':e.log,'map_sha256':digest(e.grid),'hidden_river_tiles':np.flatnonzero(e.hidden.ravel()).tolist(),'tunnel_underlying':{str(int(i)):3 for i in np.flatnonzero(e.grid.ravel()==82)},'sources':['OpenStreetMap contributors','AWS Terrain Tiles','Wikipedia contributors (research.json)']}
    def save(e,p,m,status,i,review=None,reason=None):
        r=report(e,p,m,status,i,review,reason); b.save(out,city,e.grid,r); write(folder/'history.json',history); return r
    def do_review(e,p,m,i,stage,extra=''):
        # Include full map plus localized pair of images for small disconnected regions.
        cc=m.get('road_continuity',{})
        regions=cc.get('issues',[])[:2]+cc.get('route_gaps',[])[:2]+m.get('route_gaps',[])[:2]+sorted(m['road_regions'][1:],key=lambda r:r['tiles'])[:3]+m['river_regions'][1:2]
        imgs=[ai.small_image(raw),ai.png(e.grid)]+crop_pair(raw,e.grid,regions)
        schema='{"approved":false,"quality":0,"issues":["specific reason with coordinates/name"],"actions":[{"op":"connect_roads","max_gap":8}]}'
        prompt=RULES+'\nReview the actual current tile map, not only its plan. Image 1 source OSM, 2 current map, remaining crop pairs annotated with tile coordinates. Score quality 0–100 based on geography, visible road clarity and density, water, facility and playability. If errors nonempty NEVER approve. Use concrete edits only, max 12 actions. Supported actions: connect_roads max_gap 0..8 (links separate road parts along real mapped roads, so it also closes long gaps); close_ends max_span 0..16 (extends a road that stops short of the road it heads into, along real mapped roads only); short_gaps max_gap 0..6 (joins a road end on plain dry land); merge_lanes (folds duplicate parallel carriageways into one line); simplify_loops (turns a small ramp ring into a simple junction); fix_bridges (finishes or removes a bridge that does not reach both banks); prune_ends (automatic; only changes tiles when a road end is left in open ground); route_facilities (automatic; only changes tiles when metrics.facility_crossings lists a road facing a facility from both sides); connect_component point [x,y] or bbox [x0,y0,x1,y1] max_gap 0..8 (targets one isolated part); connect_rivers; facility_access; trim_spur point [x,y] (unsupported short raster spur only); move_airport name, top_left [x,y] (existing airport, unchanged orientation, evidence and 5 tile margin checked); draw_river points [[x,y],...] joining existing mapped water ends, each span <=32, total <=100; draw_road disabled: choose constrained close_ends, short_gaps, connect_component or select a complete named route; select/drop/width field roads or rivers, id from catalog, width 1..2 roads or 1..20 rivers, banks actual/narrow for rivers. Named road commands apply full named road. No arbitrary coordinates outside evidence. A command that changes no tile is rejected automatically, so never repeat one. If previous edit rejected, propose a different approach. Return only JSON '+schema+'\n'+extra+'\n'+ai.packed({'context':review_context(ctx),'plan':p,'metrics':review_metrics(m),'previous_attempts':review_history(history)})
        r=ai.call(prompt,imgs,stage=stage,max_tokens=3072)
        if not review_valid(r):
            r=ai.call(prompt+'\nPrevious response invalid. Return exact review object with boolean approved, numeric quality, list issues and list actions; not a full plan.',imgs,stage=stage+'_schema_retry',max_tokens=2048)
        if not review_valid(r): raise ValueError('invalid AI review schema')
        return r
    progress(out,code,'initial_draft'); e,plan=build_editor(plan); (folder/'initial.png').write_bytes(ai.png(e.grid))
    progress(out,code,'algorithm_repair'); e.auto(); m=e.metrics()
    # 문제 B: 실제 원자료 edge 로 확인된 같은 이름 본선 구간을 계획 JSON 에도 반영한다.
    # 지도 타일을 새로 그리지 않는 순수 계획 보정이며, 어떤 검사도 완화하지 않는다.
    if getattr(e,'plan_corrections',None):
        known={r[0] for r in ctx.get('catalog',{}).get('road',[]) if r}
        plan,added=rc.apply_plan_corrections(plan,e.plan_corrections,known)
        e.details=dict(getattr(e,'details',{}) or {})
        e.details['plan_corrections']=list(e.plan_corrections)
        e.details['plan_correction_added']=added
        m=e.metrics()
    best=(e.clone(),copy.deepcopy(plan),m,0,None); save(e,plan,m,'REVIEW_PENDING',0)
    last_review=None; reason='maximum AI revisions reached'; stalled=0; previous_state=None
    # Initial review plus at most ten revision transactions. Rejected/no-op edits consume a round.
    for i in range(rounds+1):
        progress(out,code,'ai_review',i,errors=m['errors'])
        try: r=do_review(e,plan,m,i,f'v2_review_{i}',extra='Attempt '+str(i)+' of '+str(rounds))
        except Exception as ex:
            reason='AI review unavailable: '+str(ex); break
        last_review=r; history.append({'round':i,'map':digest(e.grid),'metrics':m,'review':r}); write(folder/'history.json',history)
        # A review that keeps describing the same map and the same errors is not progress.
        state=(digest(e.grid),tuple(sorted(m['errors'])))
        stalled=stalled+1 if state==previous_state else 0
        previous_state=state
        if stalled>=3:
            reason='same map and same errors for 3 reviews; stopped instead of spending more revisions'
            break
        # Best reviewed candidate: hard validation dominates AI quality, then density.
        old=best[4]; rank=lambda mm,rr:(*score(mm)[:2],-(rr or {}).get('quality',-1),score(mm)[2])
        if rank(m,r)<rank(best[2],old): best=(e.clone(),copy.deepcopy(plan),copy.deepcopy(m),i,copy.deepcopy(r))
        (folder/f'draft-{i:02}.png').write_bytes(ai.png(e.grid))
        if r['approved'] and not m['errors']:
            progress(out,code,'final_audit',i)
            try:
                final=ai.call(RULES+'\nIndependent final audit. Verify actual source vs current map and metrics. Return JSON {"approved":true,"quality":0,"issues":[]}. Do not approve geographic errors or any hard errors. '+ai.packed({'context':review_context(ctx),'metrics':review_metrics(m),'plan':plan}),[ai.small_image(raw),ai.png(e.grid)],stage=f'v2_final_{i}',max_tokens=1500)
            except Exception as ex: reason='final audit unavailable: '+str(ex); break
            history[-1]['final_audit']=final; write(folder/'history.json',history)
            if audit_valid(final) and final['approved'] and not m['errors']:
                save(e,plan,m,'AI_APPROVED',i,final); progress(out,code,'approved',i); return True
            history[-1]['final_rejected']=True
            if i<rounds:
                try: r=do_review(e,plan,m,i,f'v2_after_final_{i}',extra='Final audit rejected: '+ai.packed(final))
                except Exception as ex: reason='AI revision unavailable: '+str(ex); break
        if i==rounds: break
        progress(out,code,'revision',i+1)
        actions=r['actions'][:12]; event={'actions':actions,'accepted':False}
        try:
            p2,rebuild=command_plan(plan,actions,ctx)
            if rebuild: candidate,p2=build_editor(p2)
            else: candidate=e.clone()
            if rebuild:
                # Replay prior local changes if still legal on the newly selected corridors.
                for old_action in accepted_actions:
                    try: candidate.local(old_action)
                    except ValueError: pass
            local=[]
            for action in actions:
                if action.get('op') not in ('select','drop','width'):
                    candidate.local(action); local.append(action)
            # 4차: 계획 명령도 로컬 명령도 실제로 아무것도 바꾸지 않았으면(auto() 는 멱등이 아니므로
            # 다시 돌리면 지도가 수천 타일 바뀐다) 재실행하지 않고 '변화 없음'으로 거부한다.
            # build_editor() 는 밀도 lock 경로에서 이미 auto() 된 편집기를 돌려준다.
            if rebuild or local: candidate.auto()
            m2=candidate.metrics(); h=digest(candidate.grid)
            event.update({'candidate_metrics':m2,'changed_tiles':int((candidate.grid!=e.grid).sum()),'map':h})
            if h==digest(e.grid) or h in seen: raise ValueError('unchanged or repeated tile state')
            seen.add(h)
            before_cont=m.get('road_continuity',{}); after_cont=m2.get('road_continuity',{})
            if after_cont.get('unsupported_short_links',0)>before_cont.get('unsupported_short_links',0): raise ValueError('route-first: new lateral shortcut; rolled back')
            if score(m2)[:2]>score(m)[:2]: raise ValueError('hard validation worsened; rolled back')
            # Compare candidate quality before accepting; rollback if visibly worse at same hard score.
            cmp=ai.call('Compare current map (image 1) and candidate (image 2) using reference image 3. '+RULES+' Return JSON {"prefer_candidate":true,"reason":"..."}. Prefer meaningful improvement; if hard metrics improve, do not reject solely for a small aesthetic change. '+ai.packed({'before':m,'after':m2,'actions':actions}),[ai.png(e.grid),ai.png(candidate.grid),ai.small_image(raw)],stage=f'v2_compare_{i}',max_tokens=1800)
            event['comparison']=cmp
            if cmp.get('prefer_candidate') is not True and score(m2)[:2]>=score(m)[:2]: raise ValueError('AI comparison rejected; rolled back')
            e,plan,m=candidate,p2,m2; accepted_actions.extend(local); event['accepted']=True
            # Checkpoint current candidate separately; best is retained until independently reviewed.
            write(folder/'candidate.json',report(e,plan,m,'REVIEW_PENDING',i+1)); (folder/'candidate.png').write_bytes(ai.png(e.grid))
        except Exception as ex: event['reason']=str(ex)
        history[-1]['transaction']=event; write(folder/'history.json',history)
        be,bp,bm,bi,br=best; save(be,bp,bm,'REVIEW_PENDING',bi,br)
    be,bp,bm,bi,br=best; save(be,bp,bm,'REVIEW_REQUIRED',bi,br,reason); progress(out,code,'review_required',bi,reason=reason,errors=bm['errors']); return False

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--codes',nargs='*',default=[]); p.add_argument('--limit',type=int,default=1); p.add_argument('--rounds',type=int,default=10); p.add_argument('--km',type=float,default=25); p.add_argument('--cities',type=Path,default=b.ROOT/'ctlist.html'); p.add_argument('--out',type=Path,default=b.ROOT/'generated_maps')
    p.add_argument('--no-ai-cache',dest='no_ai_cache',action='store_true',help='fresh AI cache: do not answer from cached Gemini responses (workflow use_cache=false)')
    return p

def main():
    parser_=parser(); a=parser_.parse_args(); cache_mode(a.no_ai_cache)
    a.out.mkdir(parents=True,exist_ok=True)
    if not 1<=a.limit<=100 or not 0<=a.rounds<=10 or a.km!=25: parser_.error('limit 1–100, rounds 0–10, km fixed 25')
    if not os.getenv('GEMINI_API_KEY'): progress(a.out,None,'error',reason='GEMINI_API_KEY missing'); return 1
    try:
        cities=b.load_cities(a.cities); lookup={str(c['code']):c for c in cities}; codes=list(dict.fromkeys(a.codes or lookup)); chosen=[lookup[c] for c in codes[:a.limit]]
    except Exception as ex: progress(a.out,None,'error',reason=str(ex)); return 1
    for city in chosen:
        code=str(city['code'])
        if not re.fullmatch(r'[A-Za-z0-9_-]+',code): progress(a.out,None,'error',reason='invalid city code'); return 1
        try:
            if not run_city(city,a.out,a.rounds): return 2
        except Exception as ex:
            msg=str(ex).replace(os.getenv('GEMINI_API_KEY',''),'[redacted]'); quota=isinstance(ex,ai.GeminiQuotaError)
            write(a.out/(code+'.error.json'),{'city':city,'version':VERSION,'error':msg,'stage':getattr(ex,'stage','local_processing'),'api_quota':quota}); progress(a.out,code,'api_quota' if quota else 'error',reason=msg); traceback.print_exc(); return 1
    progress(a.out,None,'completed',completed=[c['code'] for c in chosen]); return 0
if __name__=='__main__': sys.exit(main())
