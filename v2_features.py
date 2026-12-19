"""V2 routes: bounded batch review/export, prediction consistency, resilient AI report."""
import base64, csv, io, json, os, re, secrets, threading, time, tempfile, shutil, zipfile
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from fastapi import UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from PIL import Image
import numpy as np
import cv2

class ReportRequest(BaseModel):
    findings:list[dict]=Field(max_length=2)
    use_llm:bool=False
    image_data:str|None=Field(default=None,max_length=2_000_000)
    consent:bool=False
class ExportRequest(BaseModel):
    approved:list[str]=Field(max_length=60)
    draft:bool=False

# Ephemeral private batches. Limit resource use; old batches expire on next request.
BATCHES={}; BATCH_LOCK=threading.RLock(); BATCH_TTL=1800
BATCH_WORK=threading.Lock()
def purge():
    for k,b in list(BATCHES.items()):
        if time.monotonic()-b['time']>BATCH_TTL:
            shutil.rmtree(b['dir'],ignore_errors=True); del BATCHES[k]

def summarize(findings, models):
    summaries=[]
    for f in findings:
        if f.get('model') not in models: raise HTTPException(400,'Invalid model.')
        det=f.get('detections',[])
        if not isinstance(det,list) or len(det)>100: raise HTTPException(400,'Invalid findings.')
        counts={'damaged':0,'no damaged':0}; scores=[]
        for d in det:
            try:
                label=d['label']; score=float(d['confidence'])
                if label not in counts or not 0<=score<=1: raise ValueError()
            except (TypeError,KeyError,ValueError): raise HTTPException(400,'Invalid detection.')
            counts[label]+=1; scores.append(score)
        verdict='damage' if counts['damaged'] else 'undamaged' if counts['no damaged'] else 'uncertain'
        summaries.append({'model':f['model'],'counts':counts,'highest_confidence':round(max(scores),4) if scores else None,'verdict':verdict})
    if not summaries: raise HTTPException(400,'Run live detection first.')
    return summaries

def local_report(summaries):
    disagreement=len(summaries)==2 and summaries[0]['verdict']!=summaries[1]['verdict']
    lines=['PACKAGE INSPECTION — detector-based summary']
    for s in summaries:
        confidence=f"{s['highest_confidence']:.1%}" if s['highest_confidence'] is not None else 'not available'
        lines.append(f"{s['model'].title()}: {s['counts']['damaged']} damaged, {s['counts']['no damaged']} undamaged detections. Highest confidence: {confidence}.")
    if disagreement: lines.append('Model disagreement: send for manual inspection; do not automatically clear the package.')
    elif any(s['verdict']=='damage' for s in summaries): lines.append('Suspected damage: segregate for manual inspection and document condition before dispatch.')
    elif any(s['verdict']=='uncertain' for s in summaries): lines.append('No confident package detection: retake a clear photo and inspect manually.')
    else: lines.append('Only undamaged packages predicted. Confirm physical condition before dispatch.')
    lines.append('Confidence is not accuracy. Predictions do not establish exact severity, internal damage or safe contents.')
    return '\n\n'.join(lines)

def vision_bytes(req):
    if not req.consent or not req.image_data: return None
    try:
        b=base64.b64decode(req.image_data.split(',',1)[-1],validate=True)
        if len(b)>1_500_000: raise ValueError()
        with Image.open(io.BytesIO(b)) as im:
            if im.width*im.height>24_000_000: raise ValueError()
            im=im.convert('RGB'); im.thumbnail((768,768)); out=io.BytesIO(); im.save(out,'JPEG',quality=82)
        return base64.b64encode(out.getvalue()).decode()
    except Exception: raise HTTPException(400,'Invalid consented report image.')

def ai_report(req,summaries):
    fallback=local_report(summaries)
    if not req.use_llm: return {'source':'Local rule-based summary','text':fallback,'image_sent':False}
    if os.getenv('ENABLE_LLM','true').lower()!='true': return {'source':'Local fallback — cloud disabled','text':fallback,'image_sent':False}
    gemini=os.getenv('GEMINI_API_KEY','').strip(); openai=os.getenv('OPENAI_API_KEY','').strip()
    if not (gemini or openai): return {'source':'Local fallback — no API key configured','text':fallback,'image_sent':False}
    img=vision_bytes(req)
    prompt=('Write a concise warehouse inspection report from these detector outputs. Explain disagreement, uncertainty and manual verification. Confidence is not accuracy. Do not invent severity, physical integrity or damage types. '+ ('A user-consented image is attached; distinguish visible observations from model predictions. ' if img else 'No image is attached; do not claim to have seen it. ') +json.dumps(summaries))
    attempts=[]; attempted_image=False; deadline=time.monotonic()+45
    configs=[]
    if gemini:
        primary=os.getenv('GEMINI_MODEL','gemini-3.1-flash-lite').strip()
        backup=os.getenv('GEMINI_FALLBACK_MODEL','gemini-2.5-flash-lite').strip()
        for model in dict.fromkeys([primary,backup]):
            if re.fullmatch(r'[A-Za-z0-9._-]+',model): configs.append(('Gemini',model,gemini))
    if openai: configs.append(('OpenAI',os.getenv('OPENAI_MODEL','gpt-4o-mini'),openai))
    for provider,model,key in configs:
        for attempt in range(2):
            remaining=deadline-time.monotonic()
            if remaining<1: break
            if provider=='Gemini':
                url=f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'; headers={'x-goog-api-key':key,'Content-Type':'application/json'}
                parts=[{'text':prompt}]
                if img: parts.append({'inline_data':{'mime_type':'image/jpeg','data':img}})
                payload={'contents':[{'parts':parts}],'generationConfig':{'maxOutputTokens':2048}}
            else:
                url='https://api.openai.com/v1/chat/completions'; headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
                parts=[{'type':'text','text':prompt}]
                if img: parts.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+img}})
                payload={'model':model,'messages':[{'role':'user','content':parts}],'max_tokens':600}
            try:
                attempted_image=attempted_image or bool(img)
                with urlopen(Request(url,data=json.dumps(payload).encode(),headers=headers,method='POST'),timeout=min(12,remaining)) as r: data=json.load(r)
                text='\n'.join(p.get('text','') for p in data['candidates'][0]['content']['parts'] if not p.get('thought')) if provider=='Gemini' else data['choices'][0]['message']['content']
                if not text or not text.strip(): raise ValueError('Empty response')
                return {'source':f'{provider} API · {model}','text':text,'image_sent':bool(img),'attempts':attempts}
            except HTTPError as e:
                attempts.append(f'{provider} {model}: HTTP {e.code}'); e.close()
                if e.code not in (429,500,502,503,504): break
            except (URLError,TimeoutError,KeyError,ValueError,IndexError,TypeError,OSError): attempts.append(f'{provider} {model}: unavailable or unusable response')
            if attempt==0 and time.monotonic()+1.5<deadline: time.sleep(1.5)
    return {'source':'Local fallback — cloud report unavailable','text':fallback,'attempts':attempts,'image_sent':attempted_image}

def box_area(b):
    x1,y1,x2,y2=b['box']; return (x2-x1)*(y2-y1)

def parse_labels(raw,w,h):
    rows=[]
    try:
        for line in raw.decode('utf-8-sig').splitlines():
            if not line.strip(): continue
            c,x,y,bw,bh=map(float,line.split()); assert c in (0,1) and 0<bw<=1 and 0<bh<=1 and 0<=x-bw/2<=x+bw/2<=1.000001 and 0<=y-bh/2<=y+bh/2<=1.000001
            rows.append({'class_id':int(c),'box':[max(0,(x-bw/2)*w),max(0,(y-bh/2)*h),min(w,(x+bw/2)*w),min(h,(y+bh/2)*h)],'label':'damaged' if c==0 else 'no damaged','confidence':None})
        assert len(rows)<=100
    except Exception: raise HTTPException(400,'Invalid YOLO label: expected class 0/1 and normalized xywh.')
    return rows

def yolo_text(boxes,w,h):
    lines=[]
    for b in boxes:
        x1,y1,x2,y2=b['box']; x1,x2=np.clip([x1,x2],0,w); y1,y2=np.clip([y1,y2],0,h)
        if x2>x1 and y2>y1: lines.append(f"{b['class_id']} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    return '\n'.join(lines)+('\n' if lines else '')

def install_routes(app,g):
    MODELS=g['MODELS']; read_image=g['read_image']; predictions=g['predictions']; lighting=g['lighting']; image_url=g['image_url']; augment=g['augment_pixels']
    @app.post('/api/report')
    def report(req:ReportRequest): return ai_report(req,summarize(req.findings,MODELS))

    @app.post('/api/robustness')
    async def robustness(file:UploadFile=File(...),confidence:float=Form(.40)):
        if not .05<=confidence<=.95: raise HTTPException(400,'Invalid threshold.')
        rgb=await read_image(file)
        def work():
            rows=[]
            for condition in g['LIGHTS']:
                variant=lighting(rgb,condition); det=[predictions(variant,m,confidence) for m in MODELS]
                sums=summarize(det,MODELS)
                rows.append({'condition':'clean' if condition=='none' else condition,'image':image_url(variant),'models':sums,'predictions':det})
            clean={m['model']:m for m in rows[0]['models']}; consistency={m:0 for m in MODELS}
            for row in rows:
                for m in row['models']:
                    c=clean[m['model']]; m['same_as_clean']=m['verdict']==c['verdict']; m['confidence_delta']=None if m['highest_confidence'] is None or c['highest_confidence'] is None else round(m['highest_confidence']-c['highest_confidence'],4)
                    if row['condition']!='clean' and m['same_as_clean']: consistency[m['model']]+=1
            return {'rows':rows,'consistency':consistency,'denominator':6,'confidence_threshold':confidence,'note':'Prediction-status consistency, not accuracy; confidence changes may compare different detections.'}
        return await run_in_threadpool(work)

    @app.post('/api/batch')
    async def batch(files:list[UploadFile]=File(...), labels:list[UploadFile]=File(default=[]), count:int=Form(4), use_lighting:bool=Form(True), use_damage:bool=Form(True), use_appearance:bool=Form(True), seed:int=Form(42), confidence:float=Form(.40)):
        if not 1<=len(files)<=12 or not 1<=count<=10 or len(files)*count>60 or not (use_lighting or use_damage or use_appearance) or not 0<=seed<=2**32-1 or not .05<=confidence<=.95: raise HTTPException(400,'Use 1–12 images, 1–10 variants each, maximum 60 total, and at least one transformation.')
        if len(labels)>12: raise HTTPException(400,'Maximum 12 source label files.')
        if not BATCH_WORK.acquire(blocking=False): raise HTTPException(429,'Another batch is processing. Try again shortly.')
        try:
            label_map={}
            for f in labels:
                raw=await f.read(100_001)
                if len(raw)>100_000 or not str(f.filename).lower().endswith('.txt'): raise HTTPException(400,'Use small YOLO .txt labels.')
                stem=Path(f.filename).stem
                if stem in label_map: raise HTTPException(400,'Duplicate label filename stem.')
                label_map[stem]=raw
            sources=[]
            for f in files:
                rgb=await read_image(f); h,w=rgb.shape[:2]
                if max(h,w)>960: rgb=cv2.resize(rgb,(max(1,round(w*960/max(h,w))),max(1,round(h*960/max(h,w)))),interpolation=cv2.INTER_AREA)
                sources.append((Path(f.filename or 'image').name,rgb))
            if len({Path(n).stem for n,_ in sources})!=len(sources): raise HTTPException(400,'Source filenames must have unique stems.')
            if set(label_map)-{Path(n).stem for n,_ in sources}: raise HTTPException(400,'Each label filename must match an uploaded image stem.')
            def work():
                rng=np.random.default_rng(seed); directory=Path(tempfile.mkdtemp(prefix='packaugment-')); items=[]; warnings=[]
                try:
                    for source_i,(name,rgb) in enumerate(sources):
                        h,w=rgb.shape[:2]; stem=Path(name).stem
                        if stem in label_map: boxes=parse_labels(label_map[stem],w,h); origin='uploaded YOLO annotation'
                        else: boxes=predictions(rgb,'baseline',confidence)['detections']; origin='baseline pseudo-label'
                        # Never invent a bounding box or fabricate a damaged target.
                        undamaged=[i for i,b in enumerate(boxes) if b['class_id']==1]; target=max(undamaged,key=lambda i:box_area(boxes[i])) if undamaged else None
                        appearance_target=max(range(len(boxes)),key=lambda i:box_area(boxes[i])) if boxes else None
                        modes=(['lighting'] if use_lighting else [])+(['damage'] if use_damage and target is not None else [])+(['appearance'] if use_appearance and appearance_target is not None else [])
                        if use_damage and target is None: warnings.append(f'{name}: damage generation skipped (no undamaged target).')
                        if not modes: warnings.append(f'{name}: no eligible transformation.'); continue
                        for j in range(count):
                            mode=modes[j%len(modes)]; light=damage=appearance='none'; sev='medium'; idx=None; variant_seed=int(rng.integers(0,2**32-1))
                            if mode=='lighting': light=str(rng.choice(g['LIGHTS'][1:]))
                            elif mode=='damage': damage=str(rng.choice(g['DAMAGE'][1:])); sev=str(rng.choice(['low','medium','high'])); idx=target
                            else: appearance=str(rng.choice(g['PACKAGING'][1:])); idx=appearance_target
                            proposed=[dict(b) for b in boxes]
                            output,method=augment(rgb,light,damage,sev,appearance,boxes[idx]['box'] if idx is not None else None,variant_seed)
                            if mode=='damage': proposed[idx].update(class_id=0,label='damaged',confidence=None)
                            id=f's{source_i+1:02d}_v{j+1:02d}'; img=Image.fromarray(output); img.save(directory/f'{id}.jpg',quality=92)
                            (directory/f'{id}.txt').write_text(yolo_text(proposed,w,h))
                            preview=output.copy()
                            for b in proposed:
                                x1,y1,x2,y2=map(int,b['box']); color=(255,85,100) if b['class_id']==0 else (45,230,170); cv2.rectangle(preview,(x1,y1),(x2,y2),color,2); cv2.putText(preview,b['label'],(x1,max(15,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
                            items.append({'id':id,'source':name,'mode':mode,'light':light,'damage':damage,'severity':sev if mode=='damage' else 'not_applicable','appearance':appearance,'seed':variant_seed,'mask_method':method,'label_origin':origin,'label_count':len(proposed),'labels':yolo_text(proposed,w,h),'preview':image_url(preview)})
                    if not items: raise HTTPException(422,'No variants generated. Enable lighting or supply images with detected packages.')
                    token=secrets.token_urlsafe(24)
                    with BATCH_LOCK:
                        purge()
                        while len(BATCHES)>=4:
                            oldest=min(BATCHES,key=lambda k:BATCHES[k]['time']); shutil.rmtree(BATCHES.pop(oldest)['dir'],ignore_errors=True)
                        BATCHES[token]={'dir':directory,'time':time.monotonic(),'items':[{k:v for k,v in i.items() if k!='preview'} for i in items]}
                    return {'batch_id':token,'items':items,'warnings':warnings,'expires_minutes':30}
                except Exception:
                    shutil.rmtree(directory,ignore_errors=True); raise
            return await run_in_threadpool(work)
        finally: BATCH_WORK.release()

    @app.post('/api/batch/{token}/export')
    def export(token:str,req:ExportRequest):
        with BATCH_LOCK:
            purge(); batch=BATCHES.get(token)
            if not batch: raise HTTPException(404,'Batch expired. Generate again.')
            items=batch['items']; ids={i['id'] for i in items}
            if set(req.approved)-ids: raise HTTPException(400,'Unknown variant.')
            chosen=items if req.draft else [i for i in items if i['id'] in req.approved and i['label_count']>0]
            if not chosen: raise HTTPException(400,'Review and approve at least one variant with labels, or export drafts.')
            out=io.BytesIO(); prefix='draft' if req.draft else 'reviewed'
            with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
                rows=[]
                for i in chosen:
                    id=i['id']; z.write(batch['dir']/f'{id}.jpg',f'{prefix}/images/{id}.jpg'); z.write(batch['dir']/f'{id}.txt',f'{prefix}/labels/{id}.txt')
                    rows.append({k:v for k,v in i.items() if k!='labels'}|{'review_status':'draft_unverified' if req.draft else 'user_reviewed'})
                c=io.StringIO(); writer=csv.DictWriter(c,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows); z.writestr('manifest.csv',c.getvalue())
                z.writestr('data.yaml',f"# Augmentation-only training fragment. Merge with original TRAIN only; supply separate validation/test paths.\ntrain: {prefix}/images\nnames: ['damaged', 'no damaged']\nnc: 2\n")
                z.writestr('README.txt','Synthetic variants; not independent real data. Draft labels may be pseudo-labels or modified source labels. User-reviewed means explicitly approved by the operator, not independently verified ground truth. Reject inaccurate boxes or class labels before training. Empty labels are not auto-approved. Do not add test or validation images to training. This ZIP is a training fragment, not a complete dataset.\n')
            out.seek(0); return StreamingResponse(out,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="packaugment_{prefix}.zip"'})
