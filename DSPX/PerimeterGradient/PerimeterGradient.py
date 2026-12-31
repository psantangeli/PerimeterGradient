# /// script
# requires-python = ">=3.9"
# [tool.dspx]
# name = "Perimeter Gradient"
# description = "Estimate additive sky gradients from four edge bands on a cropped linear integration."
# author = "Peter Santangeli"
# category = "Background"
# version = "0.10.1"
# api = ">=0.1"
# runs-on = "image"
# ///
"""Perimeter Gradient for DSPX. NumPy engine, optional Tk desktop interface.
The target is read only. Run with --both, --gradient or --corrected for no GUI.
"""
# SPDX-License-Identifier: MIT
# MIT License
#
# Copyright (c) 2026 Peter Santangeli
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import sys
import math
import argparse
from dataclasses import dataclass
import numpy as np
import dspx

@dataclass(frozen=True)
class Settings:
    margin: int = 1
    inside: int = 10
    horizontal: int = 17
    vertical: int = 17
    tile: int = 64
    grow: int = 3
    shared: bool = False
    clip: bool = False

def noop(*args):
    pass

def rnd(v):
    return int(math.floor(v+.5))

def bands(w,h,s):
    if not (0 <= s.margin < s.inside <= 45 and 0 <= s.horizontal <= 45 and
            0 <= s.vertical <= 45 and 16 <= s.tile <= 128 and 0 <= s.grow <= 10):
        raise ValueError("Check ranges. Inner boundary must exceed outer margin.")
    x,y = math.ceil(w*s.margin/100), math.ceil(h*s.margin/100)
    X,Y = rnd(w*s.inside/100),rnd(h*s.inside/100)
    l,t = max(x,rnd(w*s.horizontal/100)),max(y,rnd(h*s.vertical/100))
    boxes=[(l,y,w-l,Y),(l,h-Y,w-l,h-y),(x,t,X,h-t),(w-X,t,w-x,h-t)]
    a,b=max(Y,t),min(l,X)
    strips=boxes[:2]+[(x,a,X,h-a),(w-X,a,w-x,h-a)]
    if Y>t and b>x:
        strips += [(x,t,b,Y),(w-b,t,w-x,Y),(x,h-Y,b,h-t),(w-b,h-Y,w-x,h-t)]
    return boxes,strips

def grid(w,h,s):
    boxes,strips=bands(w,h,s)
    groups={}
    rects=[]
    for l,t,r,b in strips:
        start=len(rects)
        nx,ny=max(1,rnd((r-l)/s.tile)),max(1,rnd((b-t)/s.tile))
        xs=[l+rnd(i*(r-l)/nx) for i in range(nx+1)]
        ys=[t+rnd(i*(b-t)/ny) for i in range(ny+1)]
        rects.extend((u,v,z,q) for v,q in zip(ys,ys[1:]) for u,z in zip(xs,xs[1:]))
        groups[l,t,r,b]=list(range(start,len(rects)))
    pairs=[]
    for (l,t,r,b),ids in groups.items():
        opp=groups[w-r,h-b,w-l,h-t]
        if ids[0]<opp[0]:
            pairs.extend(zip(ids,reversed(opp)))
    return rects,np.array(pairs,dtype=int)

# Compact-source detector. Use ring quantiles at the original pixel scale.
RADII=np.array([3,5,8,12,17,23,31,41,54,70,90])
ANG=np.arange(32)*np.pi/16
OFF=np.rint(RADII[:,None,None]*np.array([np.sin(ANG),np.cos(ANG)])).astype(int)
def stellar_mask(data):
    lum=data.mean(axis=0)
    h,w=lum.shape
    stride=max(1,int(math.sqrt(h*w/20000)))
    sigma=max(1e-9,float(np.median(np.abs(lum[::stride,1::stride]-lum[::stride,:-1:stride])))/.954)
    pad=np.pad(lum,1,mode='edge')
    peak=lum>4*sigma
    for dy in range(3):
        for dx in range(3):
            if dy!=1 or dx!=1:
                peak &= lum>=pad[dy:dy+h,dx:dx+w]
    # Suppress duplicate plateau pixels and cheaply reject noise maxima.
    peak[:,1:] &= lum[:,1:]>lum[:,:-1]
    peak[1:] &= lum[1:]>lum[:-1]
    y,x=np.nonzero(peak)
    p=lum[y,x]
    def sample(y,x,off):
        dy,dx=off
        yy=y[:,None]+dy
        xx=x[:,None]+dx
        yy=np.where((yy<0)|(yy>=h),y[:,None]-dy,yy)
        xx=np.where((xx<0)|(xx>=w),x[:,None]-dx,xx)
        return lum[yy,xx]
    keep=np.zeros(len(x),bool)
    for j in (2,5,8):
        keep |= (sample(y,x,OFF[j,:,::4])<p[:,None]-4*sigma).sum(1)>=6
    y,x,p=y[keep],x[keep],p[keep]
    for i in np.flatnonzero(p>=.99999):
        u,v=int(x[i]),int(y[i])
        for _ in range(2):
            lo=max(0,u-54)
            run=np.flatnonzero(lum[v,lo:u+55]>=.99999)+lo
            if len(run): u=rnd(np.median(run))
            lo=max(0,v-54)
            run=np.flatnonzero(lum[lo:v+55,u]>=.99999)+lo
            if len(run): v=rnd(np.median(run))
        x[i],y[i],p[i]=u,v,lum[v,u]
    mask=np.zeros((h,w),bool)
    disks={}
    order=np.argsort(-p)
    for start in range(0,len(order),2048):
        ii=order[start:start+2048]
        u,v,z=x[ii],y[ii],p[ii]
        prof=[]
        first=np.full(len(ii),-1)
        for j,off in enumerate(OFF):
            ring=sample(v,u,off)
            ridge=np.minimum(ring[:,:16],ring[:,16:]).max(axis=1)
            ring.sort(axis=1)
            mid=.5*(ring[:,15]+ring[:,16])
            prof.append(mid)
            d=z-mid
            ok=(d>np.maximum(5*sigma,1.9*(ring[:,23]-ring[:,8]))) & (z-ring[:,27]>.38*d)
            if j>1:
                ok &= (np.minimum.reduce([u,v,w-1-u,h-1-v])>=RADII[j]) | (z-prof[1]>=3*sigma)
            fresh=(first==-1)&ok
            first[fresh]=j
            first[fresh & (ridge>z-.2*d)]=-2
        for k in np.flatnonzero((first>=0)&(first<=8)):
            a,b=int(u[k]),int(v[k])
            if mask[b,a]: continue
            j=first[k]
            threshold=max(.75*sigma,1e-5*(z[k]-prof[j][k]))
            while j+1<len(prof) and prof[j][k]-prof[j+1][k]>=threshold:
                j+=1
            r=int(RADII[j])+2
            if r not in disks:
                yy,xx=np.ogrid[-r:r+1,-r:r+1]
                disks[r]=xx*xx+yy*yy<=r*r
            l,t=max(0,a-r),max(0,b-r)
            R,B=min(w,a+r+1),min(h,b+r+1)
            mask[t:B,l:R] |= disks[r][t-b+r:B-b+r,l-a+r:R-a+r]
    return mask,sigma

def fill(data,mask,sigma):
    # Opposite clean endpoints on each axis. Interpolate in linear light.
    n,h,w=data.shape
    y,x=np.nonzero(mask)
    if not len(x): return
    total=np.zeros(len(x),np.float64)
    sums=np.zeros((n,len(x)),np.float64)
    for m,z,u,v in ((mask,data,x,y),(mask.T,data.transpose(0,2,1),y,x)):
        axis=np.arange(m.shape[1],dtype=np.int32)
        a=np.maximum.accumulate(np.where(m,-1,axis),axis=1)[v,u]
        b=np.minimum.accumulate(np.where(m,len(axis),axis)[:,::-1],axis=1)[v,len(axis)-1-u]
        ok=(a>=0)&(b<len(axis))
        a,b,j=a[ok],b[ok],v[ok]
        left,right=z[:,j,a],z[:,j,b]
        f=(u[ok]-a)/(b-a)
        wt=1/((b-a).astype(float)**2*(1+(np.abs(left-right).mean(0)/max(.0001,8*sigma))**2))
        total[ok]+=wt
        sums[:,ok]+=(left+(right-left)*f)*wt
    # Both diagonal directions, grouped by diagonal number. Recover run
    # endpoints from the sorted list of masked locations without a square pad.
    for sign in (1,-1):
        line=x-sign*y
        order=np.argsort(line,kind='stable')
        v=y[order]
        same=(np.diff(line[order])==0)&(np.diff(v)==1)
        starts=np.flatnonzero(np.r_[True,~same])
        stops=np.r_[starts[1:],len(order)]
        a=np.repeat(v[starts]-1,stops-starts)
        b=np.repeat(v[stops-1]+1,stops-starts)
        ax=x[order]+sign*(a-v)
        bx=x[order]+sign*(b-v)
        ok=(a>=0)&(b<h)&(ax>=0)&(ax<w)&(bx>=0)&(bx<w)
        idx=order[ok]
        left,right=data[:,a[ok],ax[ok]],data[:,b[ok],bx[ok]]
        length=b[ok]-a[ok]
        f=(y[idx]-a[ok])/length
        wt=1/(length.astype(float)**2*(1+(np.abs(left-right).mean(0)/max(.0001,8*sigma))**2))
        total[idx]+=wt
        sums[:,idx]+=(left+(right-left)*f)*wt
    valid=total>0
    data[:,y[valid],x[valid]]=sums[:,valid]/total[valid]
    if not valid.all():
        missing=np.zeros_like(mask)
        missing[y[~valid],x[~valid]]=True
        for m,z in ((missing,data),(missing.T,data.transpose(0,2,1))):
            for row in np.flatnonzero(m.any(1)):
                a=np.flatnonzero(m[row]); b=np.flatnonzero(~m[row])
                if len(b):
                    for c in range(n): z[c,row,a]=np.interp(a,b,z[c,row,b])
                    m[row,a]=False

def reference(src,progress=noop):
    _,h,w=src.shape
    out=np.empty_like(src)
    step,pad=1024,184
    count=math.ceil(h/step)*math.ceil(w/step)
    i=0
    for y in range(0,h,step):
        for x in range(0,w,step):
            i+=1
            progress((i-1)/count,f"Removing stars  {i} / {count}")
            l,t=max(0,x-pad),max(0,y-pad)
            r,b=min(w,x+step),min(h,y+step)
            block=src[:,t:b+pad,l:r+pad].copy()
            mask,sigma=stellar_mask(block)
            fill(block,mask,sigma)
            out[:,y:b,x:r]=block[:,y-t:b-t,x-l:r-l]
    return out

def sample(a,grow):
    h,w=a.shape
    bad=(a<=0)|(a>=1)|~np.isfinite(a)
    previous=np.zeros_like(bad)
    for _ in range(3):
        vals=a[~bad]
        if vals.size*3<a.size: return None
        m=float(np.median(vals))
        s=max(1e-12,1.4826*float(np.median(abs(vals-m))))
        core=(a>=1)|(a>m+3*s)
        y,x=np.nonzero(core&~previous)
        previous=core
        if not len(x): break
        before=bad.sum()
        for dy in range(-grow,grow+1):
            dx=math.isqrt(grow*grow-dy*dy)
            for j in range(-dx,dx+1):
                bad[(y+dy).clip(0,h-1),(x+j).clip(0,w-1)]=True
        if bad.sum()==before: break
    y,x=np.nonzero(~bad & (abs(a-m)<=3*s))
    if len(y)*3<a.size: return None
    return x.mean(),y.mean(),a[y,x].mean(dtype=float)

def regression(points,paired=False):
    X=points[:,:2] if paired else np.column_stack((points[:,:2],np.ones(len(points))))
    z=points[:,2]
    def solve(weights):
        M=X.T@(weights[:,None]*X)
        if weights.sum()<(6 if paired else 8) or np.linalg.cond(M)>1e4:
            raise ValueError("Too few usable sky samples. Widen the bands or reduce tile size.")
        return np.linalg.solve(M,X.T@(weights*z)),M
    weights=np.ones(len(z))
    coef,M=solve(weights)
    for _ in range(20):
        err=z-X@coef
        if not paired: err-=np.median(err)
        scatter=max(1e-12,1.4826*np.median(abs(err)))
        weights=np.maximum(0,1-(err/(4.685*scatter))**2)**2
        old=coef
        coef,M=solve(weights)
        if abs(coef-old).sum()<1e-11: break
    return coef,weights,M

def common(fits,wh):
    stats=[]
    for f in fits:
        p,w=f['data'],f['weights']
        center=np.average(p,axis=0,weights=w)
        d=p-center
        stats.append((center,d.T@(w[:,None]*d)))
    def score(theta,commit=False):
        v=np.array([math.cos(theta),math.sin(theta)])*wh
        val=0.
        for f,(center,S) in zip(fits,stats):
            dot=max(0.,v@S[:2,2])
            slope=dot/(v@S[:2,:2]@v)
            val+=dot*slope
            if commit: f['coef']=np.r_[slope*v,center[2]-center[:2]@(slope*v)]
        return val
    step=math.pi/180
    best=max(np.arange(360)*step,key=score)
    lo,hi=best-step,best+step
    for _ in range(45):
        l,r=(2*lo+hi)/3,(lo+2*hi)/3
        if score(l)<score(r): lo=l
        else: hi=r
    score((lo+hi)/2,True)

def check(f,pairs,wh):
    raw=f['raw']
    p=raw[pairs[:,0]]-raw[pairs[:,1]]
    p=p[np.isfinite(p).all(axis=1)]
    d=dict(state="Sparse",used=len(p),total=len(pairs),angle=None,change=None)
    if len(p)<8: return d
    try: ab,weights,M=regression(p,True)
    except ValueError: return d
    d['used']=int((weights>0).sum())
    if d['used']<8: return d
    scatter=max(1e-12,1.4826*np.median(abs(p[:,2]-p[:,:2]@ab)))
    floor=3*scatter*np.sqrt((np.diag(np.linalg.inv(M))/wh**2).sum())
    u,v=f['coef'][:2]/wh,ab/wh
    a,b=np.linalg.norm(u),np.linalg.norm(v)
    sparse=d['used']<.6*len(pairs)
    if min(a,b)<=floor:
        if not sparse: d['state']='Review' if max(a,b)>2*floor else 'Weak'
    else:
        angle=math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]),u@v))
        change=100*abs(a-b)/a
        d.update(angle=angle,change=change,state='Sparse' if sparse else 'Review' if angle>10 or change>20 else 'Agree')
    return d

def fit(ref,s,progress=noop):
    n,h,w=ref.shape
    rects,pairs=grid(w,h,s)
    wh=np.array([w-1.,h-1.])
    fits=[]
    for c in range(n):
        raw=np.full((len(rects),3),np.nan)
        for i,(l,t,r,b) in enumerate(rects):
            if i%100==0: progress((c+i/len(rects))/n,f"Fitting channel {c+1} / {n}")
            p=sample(ref[c,t:b,l:r],s.grow)
            if p is not None: raw[i]=((l+p[0])/(w-1)-.5,(t+p[1])/(h-1)-.5,p[2])
        good=np.isfinite(raw).all(axis=1)
        coef,weights,_=regression(raw[good])
        allw=np.zeros(len(raw));allw[good]=weights
        fits.append(dict(coef=coef,raw=raw,data=raw[good],weights=weights,allw=allw))
    if s.shared and n==3: common(fits,wh)
    for label,f in zip('L' if n==1 else 'RGB',fits):
        a,b,c=f['coef']
        d=f['check']=check(f,pairs,wh)
        mag=f"{100*(abs(a)+abs(b))/c:.2f}%" if c>1e-12 else "n/a"
        delta='n/a' if d['angle'] is None else f"{d['angle']:.1f}°   {d['change']:.1f}%"
        f['text']=f"{label}    {mag}     {d['state']}    {delta}    {d['used']}/{d['total']}"
    return rects,fits

def output_rows(src,fits,sky,y0,y1,clip=False):
    n,h,w=src.shape
    result=np.empty((n,y1-y0,w),np.float32)
    x=np.arange(w,dtype=float)/(w-1)-.5
    y=np.arange(y0,y1,dtype=float)[:,None]/(h-1)-.5
    for k,f in enumerate(fits):
        a,b,c=f['coef']
        slope=x*a+y*b
        result[k]=slope+c if sky else src[k,y0:y1]-slope
    if clip: np.clip(result,0,1,out=result)
    return result

def publish(img,src,fits,s,what,progress=noop):
    n,h,w=src.shape
    for sky in ([True,False] if what=='both' else [what=='gradient']):
        name='PGE_sky' if sky else 'PGE_corrected'
        out=dspx.new(w,h,n,sample_type='float32')
        out.copy_metadata(img)
        if dspx.has("copy-solution") and img.solved:
            try: out.copy_solution(img)
            except dspx.NoSolutionError: dspx.log("No readable astrometric solution.","warning")
        low=high=0
        for y in range(0,h,256):
            progress(y/h,"Preparing "+name)
            part=output_rows(src,fits,sky,y,min(h,y+256))
            low+=int((part<0).sum());high+=int((part>1).sum())
            if s.clip: np.clip(part,0,1,out=part)
            out.write(part,region=(0,y,w,part.shape[1]))
        dspx.add_image(out,name)
        dspx.log(f"{name}  below zero {low}, above one {high}  "+("clipped" if s.clip else "preserved"))
        del out
    dspx.progress(1.,"Output ready")

def report(fits):
    dspx.log("Channel / sky change / opposing check / angle / strength difference / pairs")
    for f in fits:
        a,b,c=f['coef']
        dspx.log(f"{f['text']}    dx {a:.7g}  dy {b:.7g}  centre {c:.7g}",
                 "warning" if f["check"]["state"] in ("Sparse","Review") else "info")

class Session:
    def __init__(self,img):
        self.img=img
        self.src=img.pixels()
        self.n,self.h,self.w=self.src.shape
        if self.n not in (1,3) or min(self.h,self.w)<256:
            raise ValueError("Select a cropped linear mono or RGB integration at least 256 pixels per side.")
        for plane in self.src:
            if not np.isfinite(plane).all(): raise ValueError("Replace NaN and infinity in the source first.")
        if np.median(self.src[:,::16,::16])>.15:
            dspx.log("High median. Confirm that the integration is linear.","warning")
        self.ref=self.key=self.fits=None
    def reference(self,progress):
        if self.ref is None: self.ref=reference(self.src,progress)
        return self.ref
    def calculate(self,s,progress):
        if s!=self.key:
            bands(self.w,self.h,s)
            rects,fits=fit(self.reference(progress),s,progress)
            self.rects,self.fits,self.key=rects,fits,s
            report(fits)

# A fixed display transform derived once from the original linear master.
# Both sides of the comparison use exactly the same per-channel parameters.
def display_params(src):
    a=src[:,::max(1,src.shape[1]//500),::max(1,src.shape[2]//800)]
    med=np.median(a,axis=(1,2))
    mad=np.median(np.abs(a-med[:,None,None]),axis=(1,2))
    black=np.maximum(0,med-np.maximum(4.2*mad,.00001))
    span=np.maximum(1e-6,med-black)
    return black[:,None,None],span[:,None,None]

def thumbnail(data,w,h):
    # Average nonoverlapping bins. Limit temporary buffers to one channel.
    W,H=data.shape[2],data.shape[1]
    x=np.linspace(0,W,w+1,dtype=int);y=np.linspace(0,H,h+1,dtype=int)
    norm=np.diff(y)[:,None]*np.diff(x)
    out=np.empty((len(data),h,w),np.float32)
    for c,a in enumerate(data):
        out[c]=np.add.reduceat(np.add.reduceat(a,y[:-1],axis=0,dtype=np.float64),x[:-1],axis=1)/norm
    return out,(x[1:]+x[:-1]-1)/(2*(W-1))-.5,(y[1:]+y[:-1]-1)/(2*(H-1))-.5

def preview_ppm(small,params,correct=None,clip=False):
    a,x,y=small
    if correct is not None:
        a=a.copy()
        for c,f in enumerate(correct):
            u,v,_=f['coef']
            a[c]-=u*x+v*y[:,None]
        if clip: np.clip(a,0,1,out=a)
    black,span=params
    t=np.maximum(0,a-black)
    rgb=(255*t/(t+3*span)).astype('uint8')
    if len(rgb)==1: rgb=np.repeat(rgb,3,axis=0)
    return f"P6\n{len(x)} {len(y)}\n255\n".encode()+rgb.transpose(1,2,0).tobytes()

class Cancelled(Exception):
    pass

def window(session):
    import tkinter as tk
    from tkinter import ttk,messagebox
    try:
        root=tk.Tk()
    except tk.TclError as exc:
        raise ValueError("Tk could not open a display. Run with --both for default outputs or --diagnose to check the fit. "+str(exc)) from exc
    root.title("Perimeter Gradient    /    "+str(session.img.name))
    root.resizable(False,False)
    W,H=session.w,session.h
    sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
    scale=min(1,.54*sw/W,max(230,sh-265)/H)
    w,h=max(1,rnd(scale*W)),max(1,rnd(scale*H))
    params=display_params(session.src)
    small=thumbnail(session.src,w,h)
    photos={}
    left=ttk.Frame(root,padding=12)
    left.grid(row=0,column=0)
    panel=ttk.Frame(root,padding=(2,12,14,12))
    panel.grid(row=0,column=1,sticky="ns")
    canvas=tk.Canvas(left,width=w,height=h,highlightthickness=0,bg="#071018")
    canvas.pack()
    bar=ttk.Frame(left)
    bar.pack(fill="x",pady=6)
    mode=tk.StringVar(value="Original")
    overlay=tk.StringVar(value="Tiles off")
    show=tk.BooleanVar(value=True)
    shared=tk.BooleanVar(value=False)
    clip=tk.BooleanVar(value=False)
    output=tk.StringVar(value="Both images")
    status=tk.StringVar(value="Ready")
    area=tk.StringVar()
    details=tk.StringVar()
    fields={}
    commits=[]
    controls=[]
    busy=closing=False
    result=None
    names="RGB" if session.n==3 else "L"

    def settings():
        return Settings(**{k:v.get() for k,v in fields.items()},shared=shared.get(),clip=clip.get())

    def paint(*_):
        if busy or closing: return
        s=settings()
        valid=(s.margin<s.inside)
        current=(session.key==s)
        run.configure(state='normal' if valid else 'disabled')
        save.configure(state='normal' if current else 'disabled')
        tiles.configure(state='readonly' if current else 'disabled')
        if not current and mode.get()=="Corrected": mode.set("Original")
        corrected.configure(state='normal' if current else 'disabled')
        which=mode.get()
        if which not in photos:
            if which=="Reference":
                if session.ref is None: return
                data=thumbnail(session.ref,w,h)
            else: data=small
            ppm=preview_ppm(data,params,session.fits if which=="Corrected" else None,s.clip)
            photos[which]=tk.PhotoImage(master=root,data=ppm,format="PPM")
        canvas.delete("all")
        canvas.create_image(0,0,anchor="nw",image=photos[which])
        details.set("Fit to check the gradient against opposite edges." if not current else
                    "\n".join(f["text"] for f in session.fits))
        if not valid:
            area.set("Inner boundary must exceed margin.")
            return
        boxes,strips=bands(W,H,s)
        frac=sum((r-l)*(b-t) for l,t,r,b in strips)/(W*H)
        area.set(f"{frac:.1%} of frame    •    {W} × {H}")
        if not show.get(): return
        def rect(box):
            l,t,r,b=box
            return rnd(l*w/W),rnd(t*h/H),min(w-1,rnd(r*w/W)),min(h-1,rnd(b*h/H))
        if current and overlay.get()!="Tiles off":
            f=session.fits[names.index(overlay.get()[0])]
            colors=("#2dd6a4","#ffc14c","#ff4d72")
            counts=[0,0,0]
            for box,weight in zip(session.rects,f["allw"]):
                i=0 if weight>=.5 else 1 if weight>0 else 2
                counts[i]+=1
                canvas.create_rectangle(*rect(box),outline=colors[i],width=1 if i==0 else 2)
            area.set(f"Green {counts[0]}   Amber {counts[1]}   Red {counts[2]}")
        for box in boxes:
            for color,pen in [('#04171b',3),('#44ffdc',1)]:
                canvas.create_rectangle(*rect(box),outline=color,width=pen)
        if current:
            radius=min(w*.083,h*.105)
            for i,(name,f) in enumerate(zip(names,session.fits)):
                a,b,_=f['coef']
                if max(abs(a),abs(b))<1e-12: continue
                theta=math.atan2(b/(H-1),a/(W-1))
                dx,dy=radius*math.cos(theta),radius*math.sin(theta)
                x=w/2+(i-(session.n-1)/2)*2.55*radius
                y=h/2
                color=("#ff615a","#54ff8b","#48b3ff")[i] if session.n==3 else "white"
                for col,pen in (("#061426",5),(color,2)):
                    canvas.create_line(x-dx,y-dy,x+dx,y+dy,arrow="last",arrowshape=(13,16,6),fill=col,width=pen)
                canvas.create_text(x,y+radius+13,text=name,fill=color,font=("Helvetica",12,"bold"))

    def tick(fraction,msg):
        status.set(msg)
        dspx.progress(float(fraction),msg)
        root.update()
        if closing: raise Cancelled()

    def close():
        nonlocal closing
        closing=True
        if not busy: root.quit()

    def action(kind):
        nonlocal busy,result,closing
        if busy: return
        if kind in ("fit","save"):
            for commit in commits: commit()
        if kind=="view" and (mode.get()!="Reference" or session.ref is not None):
            paint()
            return
        busy=True
        for widget in controls: widget.state(["disabled"])
        try:
            s=settings()
            if kind=="view":
                session.reference(tick)
            elif kind=="fit":
                session.calculate(s,tick)
                photos.pop("Corrected",None)
            else:
                if s!=session.key: raise ValueError("Fit the current settings first.")
                result={"Both images":"both","Gradient only":"gradient","Corrected only":"corrected"}[output.get()]
                root.quit()
            status.set("Fit ready" if s==session.key else "Ready")
        except Cancelled:
            root.quit()
        except Exception as exc:
            status.set("Check settings")
            if kind=="view": mode.set("Original")
            messagebox.showerror("Perimeter Gradient",str(exc),parent=root)
        finally:
            busy=False
            if closing: root.quit()
            else:
                for widget in controls: widget.state(["!disabled"])
                paint()

    for name in ("Original","Reference","Corrected"):
        button=ttk.Radiobutton(bar,text=name,variable=mode,value=name,command=lambda:action("view"))
        button.pack(side="left",padx=2)
        controls.append(button)
    corrected=button
    tiles=ttk.Combobox(bar,values=["Tiles off"]+[c+" tiles" for c in names],textvariable=overlay,state="readonly",width=9)
    tiles.pack(side="right")
    tiles.bind("<<ComboboxSelected>>",paint)
    controls.append(tiles)
    outlines=ttk.Checkbutton(bar,text="Guides",variable=show,command=paint)
    outlines.pack(side="right",padx=5)
    controls.append(outlines)
    ttk.Label(left,text="SKY CHANGE     /     OPPOSING PAIRS     /     ANGLE     /     STRENGTH     /     USED").pack(anchor="w")
    ttk.Label(left,textvariable=details,justify="left",font=("Menlo",11),width=55).pack(anchor="w")
    def title(label):
        ttk.Label(panel,text=label,font=("Helvetica",12,"bold")).pack(anchor="w",pady=(8,3))
    def field(key,label,lo,hi):
        v=fields[key]=tk.IntVar(value=getattr(Settings(),key))
        row=ttk.Frame(panel)
        row.pack(fill="x",pady=2)
        ttk.Label(row,text=label,width=19).grid(row=0,column=0,sticky="w")
        text=tk.StringVar(value=str(v.get()))
        edit=ttk.Spinbox(row,from_=lo,to=hi,textvariable=text,width=4)
        edit.grid(row=0,column=1,sticky="e")
        slider=ttk.Scale(row,from_=lo,to=hi,length=235)
        slider.set(v.get())
        slider.grid(row=1,column=0,columnspan=2,sticky="ew")
        def slide(value):
            value=rnd(float(value))
            if value!=v.get():
                v.set(value);text.set(str(value));paint()
        def commit(*args):
            try: value=max(lo,min(hi,int(text.get())))
            except ValueError: value=v.get()
            text.set(str(value))
            if v.get()!=value:
                v.set(value);slider.set(value);paint()
        commits.append(commit)
        edit.configure(command=commit)
        edit.bind("<Return>",commit);edit.bind("<FocusOut>",commit)
        slider.configure(command=slide)
        controls.extend([edit,slider])
    title("SAMPLING REGIONS")
    field("margin","Outer margin (%)",0,30)
    field("inside","Inner boundary (%)",1,45)
    field("horizontal","Horizontal clip (%)",0,45)
    field("vertical","Vertical clip (%)",0,45)
    ttk.Label(panel,textvariable=area).pack(anchor="w")
    title("BACKGROUND FIT")
    field("tile","Tile size (px)",16,128)
    field("grow","Mask growth (px)",0,10)
    for label,var in [("Shared RGB direction",shared),("Clip outputs to [0,1]",clip)]:
        if var is shared and session.n==1: continue
        opt=ttk.Checkbutton(panel,text=label,variable=var,command=paint)
        opt.pack(anchor="w")
        controls.append(opt)
    ttk.Label(panel,textvariable=status,wraplength=230).pack(anchor="w",pady=6)
    run=ttk.Button(panel,text="Fit & Preview",command=lambda:action("fit"))
    run.pack(fill="x")
    choose=ttk.Combobox(panel,textvariable=output,state="readonly",values=["Both images","Gradient only","Corrected only"])
    choose.pack(fill="x",pady=5)
    save=ttk.Button(panel,text="Create & Close",command=lambda:action("save"))
    save.pack(fill="x")
    controls.extend([run,choose,save])
    ttk.Button(panel,text="Cancel",command=close).pack(fill="x")
    root.protocol("WM_DELETE_WINDOW",close)
    root.bind("<Escape>",lambda event:close())
    paint()
    root.lift()
    try: root.mainloop()
    finally: root.destroy()
    return result

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    for mode in ('both','gradient','corrected','diagnose'):
        modes.add_argument('--'+mode,action='store_const',const=mode,dest='mode')
    for key in ('margin','inside','horizontal','vertical','tile','grow'):
        parser.add_argument('--'+key,type=int,default=getattr(Settings(),key))
    parser.add_argument('--shared',action='store_true')
    parser.add_argument('--clip',action='store_true')
    args=vars(parser.parse_args(argv))
    what=args.pop('mode')
    if not dspx.has_image(): raise ValueError("Open a linear master in DSPX first.")
    sess=Session(dspx.image())
    if what is None and argv is None and len(sys.argv)>1:
        parser.error("Use --both, --gradient, --corrected or --diagnose with arguments.")
    if what:
        sess.calculate(Settings(**args),dspx.progress)
    else:
        what=window(sess)
    if what and what!='diagnose':
        sess.ref=None
        publish(sess.img,sess.src,sess.fits,sess.key,what,dspx.progress)

if __name__=='__main__':
    try: main()
    except dspx.LicenseError as exc:
        dspx.message("DSPX requires an active license or trial to create documents. "+str(exc),kind="warning")
    except (ValueError,dspx.ProcessError,ImportError) as exc:
        dspx.message(str(exc),kind="error")
        raise
