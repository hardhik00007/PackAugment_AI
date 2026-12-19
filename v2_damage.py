"""Deterministic package-local procedural effects; not photorealistic material simulation."""
import cv2
import numpy as np

def damage_pixels(rgb, mask, kind, severity, rng):
    h,w=mask.shape; ys,xs=np.where(mask>0)
    if len(xs)<64: raise ValueError('Package region too small')
    x1,x2,y1,y2=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    bw,bh=x2-x1,y2-y1; scale=min(bw,bh)
    level={'low':.45,'medium':.75,'high':1.0}[severity]
    rad={'low':.12,'medium':.21,'high':.30}[severity]
    # Pick an actual foreground pixel well inside the mask.
    dist=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    eligible=np.argwhere(dist>=max(2,min(scale*.10,dist.max()*.65)))
    cy,cx=eligible[int(rng.integers(len(eligible)))] if len(eligible) else (ys[len(ys)//2],xs[len(xs)//2])
    rx=max(4,bw*rad); ry=max(4,bh*rad*.76)
    if kind=='crush':
        # Favor an upper corner / shoulder of the detected package.
        q=np.argwhere((dist>=max(2,dist.max()*.15)) & (np.indices(mask.shape)[0]<y1+bh*.40))
        if len(q): cy,cx=q[int(rng.integers(len(q)))]
        rx*=1.23; ry*=.85
    yy,xx=np.mgrid[:h,:w].astype(np.float32); u=(xx-cx)/rx; v=(yy-cy)/ry
    theta=float(rng.uniform(-.65,.65)); a=u*np.cos(theta)+v*np.sin(theta); b=-u*np.sin(theta)+v*np.cos(theta)
    radial=a*a+b*b; envelope=np.exp(-radial*2.1).astype(np.float32)*mask
    # Keep changes within the foreground and fade near the silhouette.
    edge=np.clip(dist/max(2,scale*.025),0,1); alpha=(mask*edge).astype(np.float32)
    src=rgb.astype(np.float32); out=src.copy()
    if kind in ('dent','crush'):
        # Local displacement warps existing printed texture; directional crease shading models a fold.
        amp=(.20 if kind=='dent' else .40)*level
        fold=np.tanh(b*5)*np.exp(-a*a*2.2-b*b*2.7)
        dx=(amp*rx*(u*envelope+.28*fold)*alpha).astype(np.float32)
        dy=(amp*ry*(v*envelope+(.6 if kind=='crush' else .25)*fold)*alpha).astype(np.float32)
        mx=np.clip(xx+dx,0,w-1); my=np.clip(yy+dy,0,h-1)
        sampled=cv2.remap(mask.astype(np.float32),mx,my,cv2.INTER_NEAREST)
        warp=cv2.remap(src,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        blend=np.clip(envelope*2,0,1)*alpha*sampled
        out=src*(1-blend[...,None])+warp*blend[...,None]
        # Thin dark crease and highlight on opposite sides, plus subsidiary wrinkles.
        ridge=np.exp(-(b+.055*np.sin(a*7))**2*90-a*a*3)
        lip=np.exp(-(b-.13+.055*np.sin(a*7))**2*65-a*a*3)
        wrinkle=np.exp(-(b-.40-.22*a)**2*100-a*a*5)
        shade=(-78*ridge+44*lip-22*wrinkle-18*envelope)*level*alpha
        if kind=='crush':
            shade+=(-58*np.exp(-(a+.38*b+.24)**2*95-b*b*3)+30*np.exp(-(a+.38*b+.12)**2*85-b*b*3))*level*alpha
        out+=shade[...,None]
    elif kind=='tear':
        # Jagged opening with separate shadow, exposed paper edge and fibre details.
        pts=[]
        for t in np.linspace(-1,1,9):
            half=(.10+.24*(1-abs(t)))*level
            pts.append((int(cx+t*rx),int(cy+(half+rng.uniform(-.10,.10))*ry)))
        for t in np.linspace(1,-1,9):
            half=(.10+.20*(1-abs(t)))*level
            pts.append((int(cx+t*rx),int(cy+(-half+rng.uniform(-.09,.09))*ry)))
        hole=np.zeros((h,w),np.uint8); cv2.fillPoly(hole,[np.array(pts,np.int32)],255); hole=(hole>0).astype(np.uint8)*mask
        k=max(3,int(scale*.018)//2*2+1); ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        rim=(cv2.dilate(hole,ker)-hole).astype(np.float32)*alpha
        dark=cv2.GaussianBlur(hole.astype(np.float32),(0,0),max(1,scale*.007))*alpha
        out*=1-(.36*dark[...,None]*level)
        grain=rng.normal(0,6,(h,w)).astype(np.float32); interior=np.clip(np.array([42,29,19],np.float32)+grain[...,None],0,255)
        out=out*(1-hole[...,None]*.92)+interior*hole[...,None]*.92
        fiber=np.clip(np.array([206,165,112])+grain[...,None]*2,0,255)
        out=out*(1-rim[...,None]*.85)+fiber*rim[...,None]*.85
    else:
        noise=cv2.resize(rng.random((14,14)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
        boundary=radial/(.65+.55*noise); stain=np.clip((1.35-boundary)*1.5,0,1)*alpha*level
        mottled=stain*(.50+.28*noise); tide=np.exp(-(boundary-1.10)**2*55)*alpha*level
        color=np.array([91,63,37],np.float32); out=out*(1-mottled[...,None])+color*mottled[...,None]; out-=tide[...,None]*27
    return np.clip(out,0,255).astype(np.uint8)
