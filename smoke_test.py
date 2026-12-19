from pathlib import Path
import numpy as np
from app import augment_pixels, lighting, model_status, load_model, predictions
root=Path(__file__).parent
im=np.full((160,160,3),145,dtype=np.uint8)
for kind in ('none','dim','bright','warm','cool','shadow','glare'):
    assert lighting(im,kind).shape==im.shape
for kind in ('dent','tear','crush','water'):
    out,_=augment_pixels(im,'none',kind,'high','none',[15,15,145,145]); assert out.shape==im.shape and np.any(out!=im)
assert all(model_status().values()),'Missing model weights: run import_assets.py'
for model in model_status():
    load_model(model)
    result=predictions(im,model,.25); assert isinstance(result['detections'],list)
print('PASS: augmentation and both actual checkpoint inference smoke tests.')
