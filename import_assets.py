"""Import trusted original Kaggle output, optionally dataset and notebook; no training."""
import argparse, base64, json, shutil, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('results_zip', nargs='?', help='Original PackAugment_AI_results_v4 ZIP')
p.add_argument('--dataset', help='Optional original Nani dataset ZIP (sample images only)')
p.add_argument('--notebook', help='Optional original .ipynb (saved output gallery)')
a=p.parse_args()
for d in ('models','results','samples'): (ROOT/d).mkdir(exist_ok=True)
if not a.results_zip:
    matches=[x for d in (Path.home()/'Downloads',ROOT.parent,ROOT) for x in d.glob('PackAugment_AI_results*.zip')]
    if matches: a.results_zip=str(max(matches,key=lambda x:x.stat().st_mtime))
if not a.results_zip: p.error('Supply your original Kaggle results ZIP, e.g. bash setup.sh "$HOME/Downloads/PackAugment_AI_results_v4 (1)(1).zip"')
with zipfile.ZipFile(Path(a.results_zip).expanduser()) as z:
    entries={Path(n).name:n for n in z.namelist() if not n.endswith('/')}
    required=['baseline_best.pt','augmented_best.pt','test_comparison.csv','ablation_comparison.csv','lighting_stress_test_results.csv','low_data_comparison.csv','augmentation_manifest.csv']
    missing=[n for n in required if n not in entries]
    if missing: p.error('Missing required original files: '+', '.join(missing))
    for n in required[:2]:
        with z.open(entries[n]) as src, (ROOT/'models'/n).open('wb') as dest: shutil.copyfileobj(src,dest)
    for n,member in entries.items():
        if n.endswith(('.csv','.png','.txt','.yaml')) or ('mask_debug/' in member and n.lower().endswith('.jpg')):
            dest=ROOT/'results'/('gallery_'+n if 'mask_debug/' in member else n)
            with z.open(member) as src,dest.open('wb') as out: shutil.copyfileobj(src,out)
print('Imported original baseline and augmented checkpoints, CSVs and visualizations.')
if a.dataset:
    with zipfile.ZipFile(Path(a.dataset).expanduser()) as z:
        imgs=sorted(n for n in z.namelist() if '/test/images/' in '/'+n and n.lower().endswith(('.jpg','.jpeg')))
        # Select examples from actual annotation classes, not file names.
        members=set(z.namelist()); counts={0:0,1:0}
        for n in imgs:
            label=n.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
            if label not in members: continue
            cls={line.split()[0] for line in z.read(label).decode().splitlines() if line.strip()}
            c=0 if '0' in cls else 1 if '1' in cls else None
            if c is None or counts[c]>=4: continue
            counts[c]+=1; dest=ROOT/'samples'/f'{"damaged" if c==0 else "undamaged"}_{counts[c]}.jpg'; dest.write_bytes(z.read(n))
        print('Imported sample images:', counts)
if a.notebook:
    nb=json.loads(Path(a.notebook).expanduser().read_text()); count=0
    for i,c in enumerate(nb.get('cells',[])):
        if i not in (14,30,36): continue
        for j,o in enumerate(c.get('outputs',[])):
            data=o.get('data',{}); raw=data.get('image/png') or data.get('image/jpeg')
            if raw:
                ext='png' if data.get('image/png') else 'jpg'; name=f'notebook_cell_{i}_output_{j}.{ext}'
                (ROOT/'results'/name).write_bytes(base64.b64decode(''.join(raw) if isinstance(raw,list) else raw)); count+=1
    print('Imported saved notebook preview panels:',count)
