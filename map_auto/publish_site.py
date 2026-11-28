"""Publish only explicit safe result files; preserve previous cities and approved versions."""
import argparse,json,os,re,shutil,time
from pathlib import Path

def load(p,default):
    try: return json.loads(p.read_text(encoding='utf-8'))
    except (OSError,ValueError): return default

def write(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def publish(source,target,templates,run_url='',result=''):
    target.mkdir(parents=True,exist_ok=True)
    for name in ('index.html','app.js','style.css'): shutil.copy2(templates/name,target/name)
    (target/'.nojekyll').touch()
    entries=load(target/'manifest.json',{'cities':{}}).get('cities',{})
    for p in sorted(source.glob('*.json')):
        if p.name in ('run-status.json',) or p.name.endswith('.error.json'): continue
        code=p.stem
        if not re.fullmatch(r'[A-Za-z0-9_-]+',code): continue
        data=load(p,{})
        if data.get('status') not in ('AI_APPROVED','REVIEW_REQUIRED','REVIEW_PENDING') or not all((source/(code+ext)).is_file() for ext in ('.html','.png')): continue
        city=data.get('city',{}); m=data.get('metrics',{}); review=data.get('review') or {}
        info={'code':code,'name':str(city.get('name',code)),'status':data['status'],'round':data.get('round',0),'road_components':m.get('road_components'),'river_components':m.get('river_components'),'road_fraction':m.get('road_fraction'),'errors':m.get('errors',[]),'issues':review.get('issues',[]),'center':data.get('center'),'map_sha256':data.get('map_sha256'),'run_url':run_url,'updated':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        previous=entries.get(code,{}); info['approved_available']=data['status']=='AI_APPROVED' or previous.get('approved_available',False)
        dest=target/'maps'/code; dest.mkdir(parents=True,exist_ok=True)
        for ext in ('.html','.png'): shutil.copy2(source/(code+ext),dest/('map'+ext))
        write(dest/'summary.json',info)
        ref=source/(code+'-ai')/'reference.png'
        if ref.is_file(): shutil.copy2(ref,dest/'reference.png'); info['reference']=True
        if data['status']=='AI_APPROVED':
            approved=target/'approved'/code; approved.mkdir(parents=True,exist_ok=True)
            for ext in ('.html','.png'): shutil.copy2(source/(code+ext),approved/('map'+ext))
        entries[code]=info
    for p in source.glob('*.error.json'):
        code=p.name[:-11]
        if not re.fullmatch(r'[A-Za-z0-9_-]+',code): continue
        data=load(p,{})
        # Do not publish exception text, API responses, raw research, secrets, or logs.
        prev=entries.get(code,{}); entries[code]={**prev,'code':code,'name':str(data.get('city',{}).get('name',prev.get('name',code))),'status':'ERROR','errors':['실행 로그 또는 Actions artifact 확인'], 'run_url':run_url,'updated':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    state=load(source/'run-status.json',{})
    state={k:v for k,v in state.items() if k in ('version','city','stage','round','max_rounds','updated','completed')}
    old=load(target/'manifest.json',{})
    write(target/'manifest.json',{'version':'2.0','cities':entries,'last_run':{**state,'url':run_url,'workflow_result':result} if run_url else old.get('last_run',{})})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,default=Path('generated_maps')); p.add_argument('--target',type=Path,required=True); p.add_argument('--templates',type=Path,default=Path('site')); p.add_argument('--run-url',default=''); p.add_argument('--result',default=''); a=p.parse_args(); publish(a.source,a.target,a.templates,a.run_url,a.result)
