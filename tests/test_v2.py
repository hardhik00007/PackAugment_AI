import io, json, os, unittest, zipfile
from unittest.mock import patch
from urllib.error import HTTPError
import numpy as np
from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient
import app as original
from v2_features import install_routes
from v2_damage import damage_pixels

class V2(unittest.TestCase):
    def setUp(self):
        b=io.BytesIO(); im=np.full((160,160,3),220,np.uint8); im[20:140,20:140]=[170,125,85]; im[65:70,30:130]=[45,40,25]; Image.fromarray(im).save(b,'PNG'); self.raw=b.getvalue()
        def fake(rgb, name, confidence):
            h,w=rgb.shape[:2]; c=0 if name=='augmented' else 1
            return {'model':name,'detections':[{'class_id':c,'label':'damaged' if c==0 else 'no damaged','confidence':.8,'box':[w*.15,h*.15,w*.85,h*.85]}],'image':original.image_url(rgb),'elapsed_ms':3,'verdict':'damage' if c==0 else 'undamaged'}
        self.fake=fake; a=FastAPI(); install_routes(a,{**vars(original),'predictions':fake}); self.client=TestClient(a)
        self.findings=[{'model':'baseline','detections':[{'label':'no damaged','confidence':.9}]},{'model':'augmented','detections':[{'label':'damaged','confidence':.77}]}]
    def test_robustness(self):
        r=self.client.post('/api/robustness',files={'file':('photo.png',self.raw,'image/png')}); self.assertEqual(r.status_code,200,r.text[:500]); d=r.json(); self.assertEqual(len(d['rows']),7); self.assertEqual(d['consistency'],{'baseline':6,'augmented':6})
    def test_batch_and_review_export(self):
        r=self.client.post('/api/batch',files=[('files',('photo.png',self.raw,'image/png')),('labels',('photo.txt',b'1 .5 .5 .7 .7\n','text/plain'))],data={'count':3}); self.assertEqual(r.status_code,200,r.text[:500]); d=r.json(); self.assertEqual(len(d['items']),3); self.assertEqual(d['items'][1]['mode'],'damage'); self.assertTrue(d['items'][1]['labels'].startswith('0 ')); self.assertTrue(d['items'][0]['labels'].startswith('1 '))
        url='/api/batch/'+d['batch_id']+'/export'; self.assertEqual(self.client.post(url,json={'approved':[]}).status_code,400)
        r=self.client.post(url,json={'approved':[d['items'][1]['id']]}); self.assertEqual(r.status_code,200); z=zipfile.ZipFile(io.BytesIO(r.content)); self.assertEqual(len([n for n in z.namelist() if n.endswith('.jpg')]),1); self.assertIn('user_reviewed',z.read('manifest.csv').decode()); self.assertIn('0 ',z.read('reviewed/labels/s01_v02.txt').decode())
        r=self.client.post(url,json={'approved':[],'draft':True}); z=zipfile.ZipFile(io.BytesIO(r.content)); self.assertEqual(len([n for n in z.namelist() if n.endswith('.jpg')]),3); self.assertIn('draft_unverified',z.read('manifest.csv').decode())
    def test_batch_pseudo_and_invalid_label(self):
        r=self.client.post('/api/batch',files={'files':('photo.png',self.raw,'image/png')},data={'count':1}); self.assertEqual(r.status_code,200); self.assertEqual(r.json()['items'][0]['label_origin'],'baseline pseudo-label')
        r=self.client.post('/api/batch',files=[('files',('photo.png',self.raw,'image/png')),('labels',('photo.txt',b'5 .5 .5 .7 .7','text/plain'))]); self.assertEqual(r.status_code,400)
    def test_report_offline(self):
        with patch.dict(os.environ,{'ENABLE_LLM':'false'}):
            r=self.client.post('/api/report',json={'findings':self.findings,'use_llm':True}); self.assertEqual(r.status_code,200); self.assertIn('Local fallback',r.json()['source']); self.assertIn('disagreement',r.json()['text'])
    def test_report_retry_fallback(self):
        err=lambda *a,**kw: (_ for _ in ()).throw(HTTPError('https://example.invalid',503,'Unavailable',{},io.BytesIO(b'')))
        with patch.dict(os.environ,{'ENABLE_LLM':'true','GEMINI_API_KEY':'test-key','OPENAI_API_KEY':'','GEMINI_MODEL':'test-model','GEMINI_FALLBACK_MODEL':'test-backup'}),patch('v2_features.urlopen',side_effect=err) as mock,patch('v2_features.time.sleep'):
            r=self.client.post('/api/report',json={'findings':self.findings,'use_llm':True}); self.assertEqual(r.status_code,200); self.assertEqual(mock.call_count,4); self.assertIn('Local fallback',r.json()['source']); self.assertEqual(len(r.json()['attempts']),4)
    def test_report_vision_consent(self):
        import base64
        response=json.dumps({'candidates':[{'content':{'parts':[{'text':'Test report'}]}}]}).encode()
        class Fake:
            def __enter__(self): return io.BytesIO(response)
            def __exit__(self,*args): pass
        with patch.dict(os.environ,{'ENABLE_LLM':'true','GEMINI_API_KEY':'test-key','OPENAI_API_KEY':''}),patch('v2_features.urlopen',side_effect=lambda *a,**kw:Fake()) as mock:
            body={'findings':self.findings,'use_llm':True,'image_data':base64.b64encode(self.raw).decode()}
            r=self.client.post('/api/report',json=body); self.assertFalse(r.json()['image_sent']); self.assertNotIn('inline_data',mock.call_args.args[0].data.decode())
            r=self.client.post('/api/report',json={**body,'consent':True}); self.assertTrue(r.json()['image_sent']); self.assertIn('inline_data',mock.call_args.args[0].data.decode())
    def test_damage_mask_and_determinism(self):
        rgb=np.asarray(Image.open(io.BytesIO(self.raw))).copy(); mask=np.zeros(rgb.shape[:2],np.uint8); mask[20:140,20:140]=1
        for k in ('dent','tear','crush','water'):
            x=damage_pixels(rgb,mask,k,'high',np.random.default_rng(42)); y=damage_pixels(rgb,mask,k,'high',np.random.default_rng(42)); self.assertTrue(np.array_equal(x,y)); self.assertTrue(np.any(x!=rgb)); self.assertTrue(np.array_equal(x[mask==0],rgb[mask==0]))
if __name__=='__main__':unittest.main()
