"""Lightweight tests; run with python -m unittest discover -s tests after installing httpx."""
import io, unittest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from app import app, augment_pixels
class Tests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app); b=io.BytesIO(); Image.new('RGB',(120,120),(170,140,90)).save(b,'PNG'); self.raw=b.getvalue()
    def test_routes(self):
        for u in ('/','/api/status','/api/results','/static/app.js'): self.assertEqual(self.client.get(u).status_code,200)
    def test_lighting(self):
        r=self.client.post('/api/augment',files={'file':('sample.png',self.raw,'image/png')},data={'light':'dim','compare':'false'}); self.assertEqual(r.status_code,200); self.assertTrue(r.json()['image'].startswith('data:image/jpeg'))
    def test_invalid_image(self):
        self.assertEqual(self.client.post('/api/augment',files={'file':('bad.png',b'bad','image/png')}).status_code,400)
    def test_report(self):
        r=self.client.post('/api/report',json={'findings':[{'model':'baseline','detections':[{'label':'damaged','confidence':.8}]}]}); self.assertEqual(r.status_code,200); self.assertIn('1 damaged',r.json()['text'])
    def test_damage(self):
        im=np.full((160,160,3),145,np.uint8)
        for k in ('dent','tear','crush','water'):
            out,_=augment_pixels(im,'none',k,'high','none',[15,15,145,145]); self.assertEqual(out.shape,im.shape); self.assertTrue(np.any(out!=im))
if __name__=='__main__': unittest.main()
