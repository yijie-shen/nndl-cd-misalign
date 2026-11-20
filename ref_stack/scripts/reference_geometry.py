"""Pure NumPy construction of reference-conditioned change-detection samples.

Source/reference images are sampled from ORIGINAL frames. Translation is applied
in original coordinates, before any core/halo extraction. Inference methods never
read labels; labels are returned separately for supervised loss / scoring.
"""
import numpy as np

def pull(image, y, x, height, width, dx=0, dy=0, fill=0):
    """At output (q_y,q_x), fetch original (q_y-dy,q_x-dx)."""
    result=np.full((height,width)+image.shape[2:],fill,dtype=image.dtype)
    sy=y-dy;sx=x-dx
    y0=max(0,sy);y1=min(image.shape[0],sy+height)
    x0=max(0,sx);x1=min(image.shape[1],sx+width)
    if y0<y1 and x0<x1:
        result[y0-sy:y1-sy,x0-sx:x1-sx]=image[y0:y1,x0:x1]
    return result

def sample(a,b,label,core_y,core_x,reference='B',u=(0,0),v=(0,0),
           correction=(0,0),halo=32,margin=32,core=256):
    assert a.shape==b.shape and a.shape[:2]==label.shape
    assert reference in ('A','B')
    ref,source=(a,b) if reference=='A' else (b,a)
    ux,uy=u;vx,vy=v;cx,cy=correction
    size=core+2*halo;y=core_y-halo;x=core_x-halo
    source_patch=pull(source,y,x,size,size,ux+vx-cx,uy+vy-cy,128)
    # A corrected image can only use pixels present in the observed source frame.
    # Even the oracle cannot recover pixels that fell outside that frame.
    yy=np.arange(y,y+size)[:,None]+cy
    xx=np.arange(x,x+size)[None,:]+cx
    observed=(yy>=0)&(yy<a.shape[0])&(xx>=0)&(xx<a.shape[1])
    source_patch[~observed]=128
    ref_patch=pull(ref,y,x,size,size,ux,uy,128)
    ref_visible=(np.arange(y,y+size)[:,None]>=0)&(np.arange(y,y+size)[:,None]<a.shape[0])&\
                (np.arange(x,x+size)[None,:]>=0)&(np.arange(x,x+size)[None,:]<a.shape[1])
    ref_patch[~ref_visible]=128
    target=pull(label,core_y,core_x,core,core,ux,uy,0)
    yy=np.arange(core_y,core_y+core)[:,None]
    xx=np.arange(core_x,core_x+core)[None,:]
    mask=(yy>=margin)&(yy<a.shape[0]-margin)&(xx>=margin)&(xx<a.shape[1]-margin)
    return source_patch,ref_patch,target,mask

def phase_estimate(a,b,reference,u,v,max_shift=32):
    """Image-only estimate of added source displacement; return rounded dx/dy."""
    import cv2
    cv2.setNumThreads(1)
    ref,source=(a,b) if reference=='A' else (b,a)
    ux,uy=u;vx,vy=v;h,w=a.shape[:2]
    r=pull(ref,0,0,h,w,ux,uy,128)
    s=pull(source,0,0,h,w,ux+vx,uy+vy,128)
    def gradient(x):
        gray=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3))
    window=cv2.createHanningWindow((w,h),cv2.CV_32F)
    shift,response=cv2.phaseCorrelate(gradient(r),gradient(s),window)
    accepted=bool(np.isfinite(shift).all() and np.isfinite(response) and response>=.05 and max(abs(shift[0]),abs(shift[1]))<=max_shift)
    dx,dy=(int(round(shift[0])),int(round(shift[1]))) if accepted else (0,0)
    return {'correction':[dx,dy],'estimate_float':[float(shift[0]),float(shift[1])],
            'response':float(response),'accepted':accepted}

def self_check():
    h=w=1024
    a=np.zeros((h,w,3),np.uint8);b=np.zeros_like(a);label=np.zeros((h,w),np.uint8)
    # This marked pixel lies in the previous tile; moving it right should bring it
    # into the next tile. Translating an already-cropped tile would lose it.
    a[100,255]=[11,77,199];b[100,255]=[23,88,210];label[100,255]=1
    source,ref,y,valid=sample(a,b,label,0,256,'B',(0,0),(8,0))
    assert source[100+32,7+32].tolist()==[11,77,199],'Neighbor-tile content was lost'
    source,ref,y,valid=sample(a,b,label,0,256,'B',(8,0),(0,0))
    assert ref[132,39].tolist()==[23,88,210] and y[100,7]==1,'Target does not follow reference'
    source,ref,y,valid=sample(a,b,label,0,256,'A',(8,0),(0,0))
    assert ref[132,39].tolist()==[11,77,199] and source[132,39].tolist()==[23,88,210]
    # Common support has exactly 960*960 pixels, independent of reference/shift.
    total=sum(sample(a,b,label,row*256,col*256,'A',(8,-8),(-24,0))[3].sum()
              for row in range(4) for col in range(4))
    assert total==960*960,total
    for v in [(8,0),(-8,0),(0,24),(6,-6)]:
        oracle=sample(a,b,label,0,256,'B',(0,0),v,correction=v)
        clean=sample(a,b,label,0,256,'B',(0,0),(0,0))
        # Compare the guaranteed-observed CORE, not privileged context outside frame.
        assert np.array_equal(oracle[0][32:288,32:288][valid],clean[0][32:288,32:288][valid])
    # Direction and correlation-sign check on an image with exact synthetic geometry.
    rng=np.random.default_rng(123);noise=rng.integers(0,256,(1024,1024,3),dtype=np.uint8)
    estimate=phase_estimate(noise,noise,'B',(0,0),(8,-4))
    assert estimate['correction']==[8,-4],estimate
    return {'neighbor_tile_borrowing':'PASS','reference_switch':'PASS','target_translation':'PASS',
            'fixed_support_pixels':int(total),'oracle_observability':'PASS','phase_sign':'PASS'}

if __name__=='__main__':
    import json
    print(json.dumps(self_check(),indent=2))
