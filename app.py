"""PackAugment AI: local CPU inference, augmentation and research dashboard."""
from pathlib import Path
import base64, csv, io, json, os, threading, time
from functools import lru_cache
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import numpy as np
import cv2
from PIL import Image, ImageOps, UnidentifiedImageError
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from v2_damage import damage_pixels

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
MODELS = {'baseline': 'baseline_best.pt', 'augmented': 'augmented_best.pt'}
MODEL_LOCK = threading.RLock()
MAX_UPLOAD = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 24_000_000
app = FastAPI(title='PackAugment AI', docs_url='/docs')
for folder in ('static','results','samples'):
    app.mount('/'+folder, StaticFiles(directory=ROOT/folder), name=folder)

@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')

def model_status():
    return {k:(ROOT/'models'/v).is_file() for k,v in MODELS.items()}

@app.get('/api/status')
def status():
    return {'models':model_status(), 'assistant':bool(os.getenv('GEMINI_API_KEY') or os.getenv('OPENAI_API_KEY')), 'device':os.getenv('YOLO_DEVICE','cpu'), 'sample_count':len(list((ROOT/'samples').glob('*.jpg')))}

@lru_cache(maxsize=2)
def load_model(name):
    path = ROOT/'models'/MODELS[name]
    if not path.exists(): raise HTTPException(503, 'Model weights missing. Run import_assets.py with your original Kaggle results ZIP.')
    try:
        from ultralytics import YOLO
        model = YOLO(str(path))
        names = model.names
        if [str(names[i]).strip().lower().replace('_',' ').replace('-',' ') for i in range(2)] != ['damaged','no damaged'] or len(names)!=2:
            raise ValueError('Checkpoint classes must be 0: damaged, 1: no damaged.')
        return model
    except Exception as e:
        raise HTTPException(503, f'Cannot load {name} checkpoint: {type(e).__name__}: {str(e)[:250]}') from e

async def read_image(file):
    raw = await file.read(MAX_UPLOAD+1)
    if len(raw)>MAX_UPLOAD: raise HTTPException(413,'Image must be 12 MB or smaller.')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width*im.height>24_000_000: raise ValueError('Image exceeds 24 megapixels.')
            im=ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((1600,1600)); return np.asarray(im).copy()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        raise HTTPException(400,'Upload a valid JPG, PNG or WebP image (maximum 24 megapixels).') from e

def image_url(rgb):
    out=io.BytesIO(); Image.fromarray(rgb.astype(np.uint8)).save(out,format='JPEG',quality=92)
    return 'data:image/jpeg;base64,'+base64.b64encode(out.getvalue()).decode()

def predictions(rgb, name, confidence):
    with MODEL_LOCK:
        model=load_model(name)
        start=time.perf_counter()
        try:
            result=model.predict(source=Image.fromarray(rgb), imgsz=640, conf=confidence, iou=0.5, device=os.getenv('YOLO_DEVICE','cpu'), verbose=False, max_det=100)[0]
            boxes=[]
            if result.boxes is not None:
                for xy,cls,score in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist()):
                    boxes.append({'box':[round(float(x),1) for x in xy], 'class_id':int(cls), 'label':'damaged' if int(cls)==0 else 'no damaged', 'confidence':round(float(score),5)})
            elapsed_ms=round((time.perf_counter()-start)*1000)
        except Exception as e: raise HTTPException(500, f'Inference failed: {type(e).__name__}: {str(e)[:200]}') from e
    # Render our own overlays with the actual detector coordinates.
    canvas=rgb.copy(); h,w=canvas.shape[:2]; thickness=max(2,round(min(h,w)/320)); scale=max(.48,min(h,w)/1050)
    for b in boxes:
        x1,y1,x2,y2=map(int,b['box']); color=(255,99,106) if b['class_id']==0 else (35,215,163)
        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,thickness)
        label=f"{b['label']} {b['confidence']:.0%}"; (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,thickness)
        y=max(th+8,y1); cv2.rectangle(canvas,(x1,y-th-8),(min(w,x1+tw+8),y),color,-1)
        cv2.putText(canvas,label,(x1+4,y-4),cv2.FONT_HERSHEY_SIMPLEX,scale,(8,20,25),thickness,cv2.LINE_AA)
    verdict='Damage detected' if any(b['class_id']==0 for b in boxes) else ('Only undamaged packages predicted' if boxes else 'No package detected / uncertain')
    return {'model':name,'detections':boxes,'verdict':verdict,'image':image_url(canvas),'elapsed_ms':elapsed_ms, 'timing_note':'Prediction wall time; excludes checkpoint loading and overlay rendering','width':w,'height':h}

@app.post('/api/inspect')
async def inspect(file:UploadFile=File(...), model:str=Form('both'), confidence:float=Form(.40)):
    if model not in ('both',*MODELS) or not .05<=confidence<=.95: raise HTTPException(400,'Invalid detector or confidence threshold.')
    rgb=await read_image(file)
    from starlette.concurrency import run_in_threadpool
    selected=list(MODELS) if model=='both' else [model]
    results=await run_in_threadpool(lambda:[predictions(rgb,m,confidence) for m in selected])
    return {'results':results,'confidence_threshold':confidence,'input':image_url(rgb)}

LIGHTS=('none','dim','bright','warm','cool','shadow','glare')
DAMAGE=('none','dent','tear','crush','water')
PACKAGING=('none','white_box','blue_mailer_appearance','kraft_tape_appearance')

def lighting(rgb, kind):
    x=rgb.astype(np.float32)/255; h,w=x.shape[:2]
    if kind=='dim': x=(x*.48)**.92
    elif kind=='bright': x=x*1.22+.05
    elif kind=='warm': x[...,0]*=1.12; x[...,2]*=.86
    elif kind=='cool': x[...,0]*=.88; x[...,2]*=1.12
    elif kind=='shadow':
        mask=np.zeros((h,w),np.float32); cv2.fillPoly(mask,[np.array([[0,0],[int(w*.7),0],[w,int(h*.75)],[int(w*.25),h]],np.int32)],1); mask=cv2.GaussianBlur(mask,(0,0),max(h,w)*.04); x*=1-.42*mask[...,None]
    elif kind=='glare':
        yy,xx=np.ogrid[:h,:w]; d=((xx-w*.65)**2+(yy-h*.3)**2)/(.36*max(w,h))**2; x+=np.exp(-d)[...,None]*.48
    return np.clip(x*255,0,255).astype(np.uint8)

def target_mask(rgb, box):
    h,w=rgb.shape[:2]; x1,y1,x2,y2=box
    x1,y1=max(0,int(x1)),max(0,int(y1)); x2,y2=min(w,int(x2)),min(h,int(y2))
    if x2-x1<8 or y2-y1<8: raise ValueError('Selected package region is too small.')
    mask=np.zeros((h,w),np.uint8); mask[y1:y2,x1:x2]=1
    # GrabCut is a lightweight local alternative to the original Kaggle SAM model.
    try:
        if x1>0 and y1>0 and x2<w and y2<h:
            gc=np.zeros((h,w),np.uint8); bg=np.zeros((1,65),np.float64); fg=bg.copy()
            cv2.grabCut(rgb,gc,(x1,y1,x2-x1,y2-y1),bg,fg,2,cv2.GC_INIT_WITH_RECT)
            seg=((gc==1)|(gc==3)).astype(np.uint8)*mask
            if seg.sum()>=mask.sum()*.15: return seg,'GrabCut'
    except cv2.error: pass
    return mask,'detected-box fallback'

def augment_pixels(rgb, light='none', damage='none', severity='medium', appearance='none', box=None, seed=42):
    out=rgb.astype(np.float32); h,w=rgb.shape[:2]; method='global lighting'; rng=np.random.default_rng(seed)
    if damage!='none' or appearance!='none':
        if box is None: raise ValueError('Select a package region or run detection first.')
        mask,method=target_mask(rgb,box); ys,xs=np.where(mask); x1,x2=xs.min(),xs.max()+1; y1,y2=ys.min(),ys.max()+1
        bw,bh=x2-x1,y2-y1; alpha=cv2.GaussianBlur(mask.astype(np.float32),(0,0),1.5)*mask
        if appearance!='none':
            lum=out.mean(2); ratio=lum/(lum[mask>0].mean()+1e-6)
            if appearance=='white_box': recolor=ratio[...,None]*np.array([225,225,218]); a=alpha*.8
            elif appearance=='blue_mailer_appearance': recolor=ratio[...,None]*np.array([48,100,175]); a=alpha*.8
            else:
                recolor=np.zeros_like(out)+[190,150,95]; tape=np.zeros_like(alpha); cy=(y1+y2)//2; half=max(3,bh//20); tape[max(0,cy-half):cy+half,x1:x2]=1; a=alpha*tape*.55
            out=out*(1-a[...,None])+np.clip(recolor,0,255)*a[...,None]
        if damage!='none':
            out=damage_pixels(np.clip(out,0,255).astype(np.uint8),mask,damage,severity,rng)
    return lighting(np.clip(out,0,255).astype(np.uint8),light),method

@app.post('/api/augment')
async def augment(file:UploadFile=File(...), light:str=Form('none'), damage:str=Form('none'), severity:str=Form('medium'), appearance:str=Form('none'), seed:int=Form(42), compare:bool=Form(False), confidence:float=Form(.40)):
    if light not in LIGHTS or damage not in DAMAGE or appearance not in PACKAGING or severity not in ('low','medium','high') or not 0<=seed<=2**32-1 or not .05<=confidence<=.95: raise HTTPException(400,'Invalid augmentation settings.')
    rgb=await read_image(file)
    from starlette.concurrency import run_in_threadpool
    def work():
        box=None
        if damage!='none' or appearance!='none':
            det=predictions(rgb,'baseline',confidence)['detections']; candidates=[b for b in det if b['class_id']==1] or det
            if not candidates: raise HTTPException(422,'No package region detected. Try a clearer image or a lower confidence threshold.')
            box=max(candidates,key=lambda b:(b['box'][2]-b['box'][0])*(b['box'][3]-b['box'][1]))['box']
        try: output,method=augment_pixels(rgb,light,damage,severity,appearance,box,seed)
        except ValueError as e: raise HTTPException(422,str(e)) from e
        return {'image':image_url(output),'mask_method':method,'settings':{'light':light,'damage':damage,'severity':severity,'appearance':appearance,'seed':seed},'results':[predictions(output,m,confidence) for m in MODELS] if compare else []}
    return await run_in_threadpool(work)

RESULT_FILES={'comparison':'test_comparison.csv','ablation':'ablation_comparison.csv','lighting':'lighting_stress_test_results.csv','low_data':'low_data_comparison.csv','manifest':'augmentation_manifest.csv','multi_seed':'multi_seed_results.csv','external':'external_dataset_results.csv','tagged':'tagged_test_group_metrics.csv'}
@app.get('/api/results')
def results():
    data={}
    for k,filename in RESULT_FILES.items():
        path=ROOT/'results'/filename
        if path.is_file():
            with path.open(encoding='utf-8-sig',newline='') as f: data[k]=list(csv.DictReader(f))
        else: data[k]=[]
    data['plots']=[p.name for p in sorted((ROOT/'results').glob('*.png'))]
    data['gallery']=[p.name for p in sorted(list((ROOT/'results').glob('gallery_*.jpg'))+list((ROOT/'results').glob('notebook_*.jpg')))]
    data['samples']=[p.name for p in sorted((ROOT/'samples').glob('*.jpg'))]
    return data


from v2_features import install_routes
install_routes(app, globals())
