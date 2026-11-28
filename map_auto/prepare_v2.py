"""Reuse existing search and catalog pipeline; fixed 25 km scale."""
from ai_agent import *

def prepare_city(city,km,out):
    code=str(city['code']); folder=out/(code+'-ai'); folder.mkdir(parents=True,exist_ok=True)
    MODEL_TRACE.clear()
    research=research_city(city,folder)
    lat,lon=(float(city['map_lat']),float(city['map_lon'])) if 'map_lat' in city and 'map_lon' in city else b.geocode(city)
    original=b.Frame(lat,lon,25.0)
    anchors,arows=airport_catalog(original,code)
    frame,center_report=cp.decide(city,original,anchors,arows,research,folder,call,catalog,packed,locked=('map_lat' in city and 'map_lon' in city))
    anchors={k:reproject_anchor(original,frame,v) for k,v in anchors.items()}
    for row in arows:
        p=anchors[row['id']][0]; row['actual_tile']=[round(p.x,1),round(p.y,1)]; row['inside']=frame.domain.covers(p)
    # Select actual airports; only evidence-authorized peripheral airports can move.
    options=[]
    for row in arows:
        ident=row['id']; p,r,h,name=anchors[ident]
        w,t=(40,16) if h else (16,40)
        fits=b.box(w/2+5,t/2+5,500-w/2-5,500-t/2-5).covers(p)
        if fits or (ident in frame.relocatable_facilities and p.distance(b.box(w/2+5,t/2+5,500-w/2-5,500-t/2-5))*frame.m<=7000):
            options.append({**row,'relocation_allowed':not fits})
    selected=None
    if options:
        decision=call(RULES+'\nSelect the civil passenger airport genuinely belonging to this city. No center shift. Prefer real location; only listed relocation_allowed airports can move within 7 km. Return {"selected":"A1" or null,"reason":"..."}. '+packed({'city':city,'options':options,'sources':research['sources']}),stage='airport_selection_v2',max_tokens=1500)
        ident=decision.get('selected')
        if ident is not None:
            if ident not in {r['id'] for r in options}: raise GeminiError('airport_selection_v2','invalid airport ID')
            selected=anchors[ident]
        (folder/'airport-frame.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2))
    lat,lon=frame.lat,frame.lon
    elements=b.osm(frame,f'{code}-{lat:.5f}-{lon:.5f}-{frame.km}'); elev=b.dem(frame)
    if not elements: raise RuntimeError('Empty OSM data')
    surface_report=surface_evidence(elements,frame,research,folder)
    frame.network_source_elements=elements
    groups,rows,rest=catalog(elements,frame)
    required=next((ident for ident,anchor in anchors.items() if anchor is selected),None)
    if selected is not None:
        anchor=selected
        p,r,h,name=anchor
        anchors={required:anchor}
        alon,alat=frame.back.transform((p.x-250)*frame.m,(250-p.y)*frame.m)
        arows=[{'id':required,'name':name,'actual_tile':[round(p.x,1),round(p.y,1)],'lat_lon':[alat,alon],'inside':frame.domain.covers(p),'horizontal':h}]
    else:
        anchors={}; arows=[]
    raw=reference_image(groups,rest,frame); (folder/'reference.png').write_bytes(raw)
    ctx=compact_context(city,frame,rows,arows,research)
    ctx['surface_evidence']=surface_report
    ctx['center_policy']={k:center_report[k] for k in ('original_center','final_center','shift_km','omitted','main_river_guards')}
    evidence=packed(ctx); (folder/'catalog.json').write_text(evidence,encoding='utf-8')
    reduced=small_image(raw)
    plan=plan_city(ctx,reduced,folder,fixed_airports=[{'id':required}] if required else [])
    # Validate the first AI plan before calling rasterization. Retry malformed IDs once.
    for field,kind in [('roads','road'),('rivers','river')]:
        clean=checked_subset(plan.get(field),ctx['catalog'][kind],field)
        if clean is None:
            fixed=call(RULES+'\nReturn only a corrected JSON object with '+field+' list. Use existing IDs and integer widths. '+packed({'catalog':ctx['catalog'][kind],'invalid':plan.get(field),'field':field}),stage='v2_initial_schema_'+field,max_tokens=4096)
            clean=checked_subset(fixed.get(field),ctx['catalog'][kind],field)
        if clean is None: raise ValueError('Invalid initial feature IDs: '+field)
        plan[field]=clean
    frame.v2=True
    return frame,center_report,anchors,groups,rest,elev,raw,ctx,plan,required,folder
