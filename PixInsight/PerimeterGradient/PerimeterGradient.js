#engine v8
#feature-id PerimeterGradient : BackgroundModelization > PerimeterGradient
#feature-info Fit and subtract a linear sky gradient from a star-removed perimeter reference.
// Perimeter Gradient v0.10 | PixInsight 1.9.4 PJSR
// Script > Execute Script File. Select a cropped, linear mono or RGB master.
// Model = fitted sky including pedestal. Correction subtracts only the slope.
// Output images are new floating point windows. Copy FITS keywords only.
// Review the fit on diffuse fields. Real sky structure can mimic a gradient.

/* SPDX-License-Identifier: MIT
MIT License

Copyright (c) 2026 Peter Santangeli

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

var cancelled=false,stopRequested=new Error("Cancelled");
function checkpoint() {
   CoreApplication.processEvents();
   if(cancelled) throw stopRequested;
}

function median(a) {
   a.sort(function(x,y){return x-y;});
   var k = a.length >> 1;
   return (a[k]+a[a.length-1-k])/2;
}

// Reject bright cores and grow their footprints. Centroids follow surviving pixels.
function sampleTile(a,w,h,grow) {
   var n=w*h, mask=new Uint8Array(n), i,j,x,y,values=[],m,s;
   for(i=0;i<n;i++)
      if(isFinite(a[i]) && a[i]>0 && a[i]<1) values.push(a[i]);
      else mask[i]=1;
   if(values.length<n/3) return null;
   for(var pass=0;pass<3;pass++) {
      m=median(values);
      s=Math.max(1e-12,1.4826*median(values.map(function(v){return Math.abs(v-m);})));
      var changed=false;
      for(i=0;i<n;i++) {
         if(mask[i]===2 || !isFinite(a[i]) || a[i]<=0) continue;
         if(a[i]>=1 || a[i]>m+3*s) {
            mask[i]=2;
            x=i%w; y=Math.floor(i/w);
            for(var dy=-grow;dy<=grow;dy++) {
               if(y+dy<0 || y+dy>=h) continue;
               var dx=Math.floor(Math.sqrt(grow*grow-dy*dy));
               for(j=Math.max(0,x-dx);j<=Math.min(w-1,x+dx);j++) {
                  var k=(y+dy)*w+j;
                  if(!mask[k]) {mask[k]=1;changed=true;}
               }
            }
         }
      }
      if(!changed) break;
      values=[];
      for(i=0;i<n;i++) if(!mask[i]) values.push(a[i]);
      if(values.length<n/3) return null;
   }
   var sx=0,sy=0,sz=0,count=0;
   for(i=0;i<n;i++) if(!mask[i] && Math.abs(a[i]-m)<=3*s) {
      sx+=i%w; sy+=Math.floor(i/w); sz+=a[i]; count++;
   }
   return count<n/3 ? null : {x:sx/count,y:sy/count,z:sz/count,weight:1};
}

// Weighted normal equations after removing the weighted centroid.
// Coordinates span -0.5 to +0.5. Slopes are full-frame intensity differences.
function plane(points) {
   var X=0,Y=0,Z=0,W=0,xx=0,xy=0,yy=0,xz=0,yz=0;
   points.forEach(function(p){
      W+=p.weight; X+=p.weight*p.x; Y+=p.weight*p.y; Z+=p.weight*p.z;
   });
   if(W<8) throw Error("Insufficient clean sky. Try a wider border or smaller tiles.");
   X/=W; Y/=W; Z/=W;
   points.forEach(function(p){
      var x=p.x-X,y=p.y-Y,z=p.z-Z,w=p.weight;
      xx+=w*x*x; xy+=w*x*y; yy+=w*y*y; xz+=w*x*z; yz+=w*y*z;
   });
   var det=xx*yy-xy*xy;
   if(det<0.0001*W*W) throw Error("Sky samples lack spatial coverage.");
   var a=(xz*yy-yz*xy)/det,b=(yz*xx-xz*xy)/det;
   return {a:a,b:b,c:Z-a*X-b*Y};
}

function robustFit(points) {
   var f=plane(points);
   for(var it=0;it<20;it++) {
      var r=points.map(function(p){return p.z-f.c-f.a*p.x-f.b*p.y;});
      var mid=median(r.slice());
      var scale=Math.max(1e-12,1.4826*median(r.map(function(v){return Math.abs(v-mid);})));
      points.forEach(function(p,i){
         var t=(r[i]-mid)/(4.685*scale);
         p.weight=Math.abs(t)>=1 ? 0 : (1-t*t)*(1-t*t);
      });
      var next=plane(points);
      var change=Math.abs(f.a-next.a)+Math.abs(f.b-next.b)+Math.abs(f.c-next.c);
      f=next;
      if(change<1e-11) break;
   }
   return f;
}

// Coordinates are half open, in source pixels. The preview and estimator
// share these rectangles. Side strips yield intersections to top/bottom.
function layoutBands(W,H,margin,inside,trimX,trimY) {
   if(margin>=inside) throw Error("Inner boundary must exceed margin.");
   var x=Math.ceil(W*margin/100),y=Math.ceil(H*margin/100);
   var X=Math.round(W*inside/100),Y=Math.round(H*inside/100);
   var l=Math.max(x,Math.round(W*trimX/100)),t=Math.max(y,Math.round(H*trimY/100));
   var boxes=[[l,y,W-l,Y],[l,H-Y,W-l,H-y],[x,t,X,H-t],[W-X,t,W-x,H-t]];
   var strips=boxes.slice(0,2);
   function add(a,b,c,d){if(a<c && b<d) strips.push([a,b,c,d]);}
   var top=Math.max(Y,t), end=Math.min(l,X);
   add(x,top,X,H-top); add(W-X,top,W-x,H-top);
   if(Y>t) {
      add(x,t,end,Y); add(W-end,t,W-x,Y);
      add(x,H-Y,end,H-t); add(W-end,H-Y,W-x,H-t);
   }
   var pixels=0;
   strips.forEach(function(r){pixels+=(r[2]-r[0])*(r[3]-r[1]);});
   return {boxes:boxes,strips:strips,percent:100*pixels/(W*H)};
}

function measure(im,c,layout,size,grow) {
   var W=im.width,H=im.height,points=[],tiles=[],groups=[],total=0;
   function strip(l,t,r,b) {
      var nx=Math.max(1,Math.round((r-l)/size)),ny=Math.max(1,Math.round((b-t)/size));
      groups.push({l:l,t:t,r:r,b:b,start:tiles.length,n:nx*ny});
      for(var j=0;j<ny;j++) {
         var y=t+Math.round(j*(b-t)/ny),y1=t+Math.round((j+1)*(b-t)/ny);
         for(var i=0;i<nx;i++) {
            var x=l+Math.round(i*(r-l)/nx),x1=l+Math.round((i+1)*(r-l)/nx);
            var data=[];
            im.getSamples(data,new Rect(x,y,x1,y1),c);
            var p=sampleTile(data,x1-x,y1-y,grow);
            tiles.push({x:x,y:y,r:x1,b:y1,p:p});
            total++;
            if(p) {
               p.x=(x+p.x)/(W-1)-0.5; p.y=(y+p.y)/(H-1)-0.5;
               points.push(p);
            }
         }
         checkpoint();
      }
   }
   layout.strips.forEach(function(r){strip(r[0],r[1],r[2],r[3]);});
   var f=robustFit(points);
   f.tiles=tiles;f.groups=groups;
   var used=points.filter(function(p){return p.weight>0;}).length;
   console.writeln("Channel "+c+"   usable tiles "+used+"/"+total);
   if(used<total*0.65) console.warningln("Low coverage. Inspect the model carefully.");
   return f;
}

// Pair diametrically opposite grid cells once. Match the grid indices in
// reverse order, so rounding a boundary on odd dimensions cannot lose pairs.
// Differences use the actual surviving pixel centroids. No fit weights or
// channel constraints from the primary model enter this second regression.
function opposingCheck(f,W,H) {
   var pairs=[],total=0;
   f.groups.forEach(function(g,i){
      var j=f.groups.findIndex(function(h){
         return h.l===W-g.r && h.t===H-g.b && h.r===W-g.l && h.b===H-g.t;
      });
      if(j<=i) return;
      var h=f.groups[j];
      for(var k=0;k<g.n;k++){
         total++;
         var p=f.tiles[g.start+k].p,q=f.tiles[h.start+h.n-1-k].p;
         if(p && q) pairs.push({x:p.x-q.x,y:p.y-q.y,z:p.z-q.z,w:1});
      }
   });
   var result={total:total,used:pairs.length,state:"Sparse",angle:null,change:null};
   if(pairs.length<8) return result;
   function solve() {
      var xx=0,xy=0,yy=0,xz=0,yz=0,n=0;
      pairs.forEach(function(p){
         var w=p.w;
         xx+=w*p.x*p.x;xy+=w*p.x*p.y;yy+=w*p.y*p.y;
         xz+=w*p.x*p.z;yz+=w*p.y*p.z;n+=w;
      });
      var det=xx*yy-xy*xy;
      if(n<6 || det<0.001*n*n) return null;
      return {a:(yy*xz-xy*yz)/det,b:(xx*yz-xy*xz)/det,xx:xx,yy:yy,det:det};
   }
   function scatter(m){
      return Math.max(1e-12,1.4826*median(pairs.map(function(p){
         return Math.abs(p.z-m.a*p.x-m.b*p.y);
      })));
   }
   var m=solve();
   for(var it=0;m && it<20;it++){
      var scale=scatter(m);
      pairs.forEach(function(p){
         var t=(p.z-m.a*p.x-m.b*p.y)/(4.685*scale);
         p.w=Math.abs(t)<1?(1-t*t)*(1-t*t):0;
      });
      var prev=m;m=solve();
      if(m && Math.abs(m.a-prev.a)+Math.abs(m.b-prev.b)<1e-12) break;
   }
   result.used=pairs.filter(function(p){return p.w>0;}).length;
   if(!m || result.used<8) return result;
   result.a=m.a;result.b=m.b;result.scatter=scatter(m);
   var X=W-1,Y=H-1;
   var u=f.a/X,v=f.b/Y,x=m.a/X,y=m.b/Y;
   var amp=Math.sqrt(u*u+v*v),other=Math.sqrt(x*x+y*y);
   // Approximate noise floor only. Spatial correlation can inflate uncertainty.
   var floor=3*result.scatter*Math.sqrt((m.yy/(X*X)+m.xx/(Y*Y))/m.det);
   result.floor=floor;
   var sparse=result.used<0.6*total;
   if(Math.min(amp,other)<=floor){
      result.state=sparse?"Sparse":Math.max(amp,other)>2*floor?"Review":"Weak";
      return result;
   }
   result.angle=Math.atan2(Math.abs(u*y-v*x),u*x+v*y)*180/Math.PI;
   result.change=100*Math.abs(other-amp)/amp;
   result.state=sparse?"Sparse":result.angle>10 || result.change>20?"Review":"Agree";
   return result;
}

function pairLine(d,label) {
   var angle=d.angle===null?"n/a":d.angle.toFixed(1)+"°";
   var delta=d.change===null?"n/a":d.change.toFixed(1)+"%";
   return label+"    "+d.state+"    |    "+angle+"    |    "+delta+"    |    "+d.used+"/"+d.total+" pairs";
}

function diagnostics(fits,W,H) {
   return fits.map(function(f,c){
      var d=opposingCheck(f,W,H),label=fits.length===1?"L":"RGB".charAt(c);
      var line=pairLine(d,label);
      var detail=d.a===undefined?"":("   pair slopes "+d.a.toExponential(4)+", "+d.b.toExponential(4)+
         "   robust pair residual "+d.scatter.toExponential(4)+"   slope noise floor "+d.floor.toExponential(4)+"/px");
      if(d.state==="Review" || d.state==="Sparse") console.warningln("Opposing check "+line+detail);
      else console.writeln("Opposing check "+line+detail);
      return line;
   });
}

// Retain the robust weights from each independent fit. For a trial common
// direction, solve three weighted one-dimensional regressions analytically.
// Nonnegative slopes prevent a channel from pointing the opposite way.
function shareDirection(fits,W,H) {
   var stats=fits.map(function(f){
      var x=0,y=0,z=0,w=0,xx=0,xy=0,yy=0,xz=0,yz=0;
      f.tiles.forEach(function(t){
         var p=t.p;if(!p || !p.weight) return;
         x+=p.x*p.weight;y+=p.y*p.weight;z+=p.z*p.weight;w+=p.weight;
      });
      x/=w;y/=w;z/=w;
      f.tiles.forEach(function(t){
         var p=t.p;if(!p || !p.weight) return;
         var u=p.x-x,v=p.y-y,d=p.z-z;
         xx+=p.weight*u*u;xy+=p.weight*u*v;yy+=p.weight*v*v;
         xz+=p.weight*u*d;yz+=p.weight*v*d;
      });
      return {x:x,y:y,z:z,xx:xx,xy:xy,yy:yy,xz:xz,yz:yz};
   });
   function score(theta,commit){
      var u=Math.cos(theta)*(W-1),v=Math.sin(theta)*(H-1),gain=0;
      stats.forEach(function(s,c){
         var dot=Math.max(0,u*s.xz+v*s.yz);
         var slope=dot/(u*u*s.xx+2*u*v*s.xy+v*v*s.yy);
         gain+=slope*dot;
         if(commit){
            var f=fits[c];f.a=u*slope;f.b=v*slope;f.c=s.z-f.a*s.x-f.b*s.y;
         }
      });
      return gain;
   }
   var step=Math.PI/180,best=-1,angle=0;
   for(var i=0;i<360;i++){
      var val=score(i*step,false);
      if(val>best){best=val;angle=i*step;}
   }
   var lo=angle-step,hi=angle+step;
   for(var i=0;i<45;i++){
      var left=(2*lo+hi)/3,right=(lo+2*hi)/3;
      if(score(left,false)<score(right,false)) lo=left;else hi=right;
   }
   score((lo+hi)/2,true);
}

function magnitude(f) {
   if(!(f.c>1e-12)) return "n/a";
   var percent=100*(Math.abs(f.a)+Math.abs(f.b))/f.c;
   return percent>999?"999%+":percent.toFixed(2)+"%";
}

// Classes correspond to the actual final Tukey weights, including missing tiles.
function tileClass(t) {return !t.p || !(t.p.weight>0)?2:t.p.weight<0.5?1:0;}
function paintTiles(g,f,W,H,w,h) {
   var brushes=[new Brush(0x601fd59a),new Brush(0xafffb42e),new Brush(0xbfff405a)];
   f.tiles.forEach(function(t){
      var x=Math.round(t.x*w/W),y=Math.round(t.y*h/H);
      g.fillRect(x,y,Math.max(x+1,Math.round(t.r*w/W)-1),
         Math.max(y+1,Math.round(t.b*h/H)-1),brushes[tileClass(t)]);
   });
}

// Evaluate the plane in full source coordinates, including every unsampled
// margin and corner. Never clamp x or y to the sampling rectangles.
function writePlane(im,target,fits,model,clip) {
   var W=im.width,H=im.height,N=fits.length,low=Infinity,high=-Infinity,below=0,above=0;
         for(var c=0;c<N;c++) {
            var f=fits[c];
            for(var y=0;y<H;y+=64) {
               var stop=Math.min(y+64,H),rect=new Rect(0,y,W,stop),data=[];
               if(!model) im.getSamples(data,rect,c);
               for(var row=y,k=0;row<stop;row++) {
                  var dy=f.b*(row/(H-1)-0.5);
                  for(var x=0;x<W;x++,k++) {
                     var tilt=dy+f.a*(x/(W-1)-0.5);
                     data[k]=model?f.c+tilt:data[k]-tilt;
                     var value=data[k];
                     if(!isFinite(value)) throw Error("Non-finite image sample.");
                     if(value<low) low=value;
                     if(value>high) high=value;
                     if(value<0){below++;if(clip)data[k]=0;}
                     else if(value>1){above++;if(clip)data[k]=1;}
                  }
               }
               target.setSamples(data,rect,c);
               checkpoint();
            }
         }
   return {low:low,high:high,below:below,above:above};
}

function correctedGuide(im,fits,stf,w,h,clip) {
   var copy=new Image(im);
   try {
      writePlane(im,copy,fits,false,clip);
      copy.applyDisplayFunction(stf);
      return copy.render().scaledTo(w,h);
   } finally {copy.free();}
}

function render(source,fits,model,clip) {
   var im=source.mainView.image,W=im.width,H=im.height,N=fits.length;
   var base=model?"PGE_sky":"PGE_corrected",id=base;
   for(var j=2;!ImageWindow.windowById(id).isNull;j++) id=base+"_"+j;
   var out=new ImageWindow(W,H,N,im.bitsPerSample===64?64:32,true,N===3,id);
   var v=out.mainView;
   try {
      v.beginProcess();
      try {
         var range=writePlane(im,v.image,fits,model,clip);
      } finally {v.endProcess();}
      out.keywords=source.keywords;
      try {v.stf=source.mainView.stf;} catch(e) {console.warningln("Could not copy STF.");}
      out.show();
      out.zoomToFit();
      console.writeln(id+"   "+(clip?"before clipping":"floating point")+" range ["+
         range.low.toPrecision(7)+", "+range.high.toPrecision(7)+"]   below 0: "+range.below+
         "   above 1: "+range.above+((range.below+range.above)?(clip?" (clipped)":" (preserved)"):""));
      return out;
   } catch(e) {out.forceClose();throw e;}
}

// Scale thresholds from the linear image noise, never from display values.
function noiseLevel(ch,W,H) {
   var diff=[],step=Math.max(1,Math.floor(W*H/4096));
   for(var i=0;i<W*H-1;i+=step) {
      if(i%W===W-1) continue;
      var d=0;
      for(var c=0;c<ch.length;c++) d+=ch[c][i+1]-ch[c][i];
      if(isFinite(d)) diff.push(Math.abs(d/ch.length));
   }
   return Math.max(1e-9,diff.length?median(diff)/0.954:0);
}

// Detect compact sources at multiple radii in linear intensity. Test the
// exterior of a peak even when the first rings lie on a saturated plateau.
function stellarMask(ch,W,H,sigma) {
   var n=W*H,L=new Float32Array(n),mask=new Uint8Array(n);
   for(var i=0;i<n;i++) L[i]=ch.length===1?ch[0][i]:(ch[0][i]+ch[1][i]+ch[2][i])/3;
   var radii=[3,5,8,12,17,23,31,41,54,70,90], rings=[];
   for(var r of radii) {
      var offsets=[];
      for(var k=0;k<32;k++){
         var a=Math.PI*k/16;
         offsets.push([Math.round(r*Math.cos(a)),Math.round(r*Math.sin(a))]);
      }
      rings.push(offsets);
   }
   var buf=new Float64Array(32),profile=new Float64Array(radii.length);
   function sample(x,y,j) {
      var offsets=rings[j];
      for(var k=0;k<32;k++) {
         var u=x+offsets[k][0],v=y+offsets[k][1];
         if(u<0 || u>=W) u=x-offsets[k][0];
         if(v<0 || v>=H) v=y-offsets[k][1];
         buf[k]=L[v*W+u];
      }
      buf.sort();
      return (buf[15]+buf[16])/2;
   }
   var peaks=[];
   for(var y=0;y<H;y++){
      if(y%64===0) checkpoint();
      for(var x=0;x<W;x++){
         var i=y*W+x,p=L[i];
         if(p<4*sigma || (x && p<=L[i-1]) || (x+1<W && p<L[i+1]) ||
            (y && p<=L[i-W]) || (y+1<H && p<L[i+W])) continue;
         if(x && y && p<L[i-W-1] || y && x+1<W && p<L[i-W+1] ||
            x && y+1<H && p<L[i+W-1] || x+1<W && y+1<H && p<L[i+W+1]) continue;
         // Quickly reject noise peaks. Keep flat-topped and very broad stars.
         var score=0;
         for(var j of [2,5,8]) {
            var low=0;
            for(var k=0;k<32;k+=4) {
               var u=x+rings[j][k][0],v=y+rings[j][k][1];
               if(u<0 || u>=W || v<0 || v>=H || L[v*W+u]<p-4*sigma) low++;
            }
            if(low>=6){score=1;break;}
         }
         if(score) peaks.push(i);
      }
   }
   peaks.sort(function(a,b){return L[b]-L[a];});
   for(var q=0;q<peaks.length;q++) {
      if(q%256===0) checkpoint();
      var i=peaks[q],x=i%W,y=Math.floor(i/W),p=L[i];
      if(mask[i]) continue;
      // Recenter a saturated plateau before estimating its radius.
      if(p>=0.99999) {
         for(var iter=0;iter<2;iter++) {
            var left=x,right=x,up=y,down=y;
            while(left>0 && x-left<54 && L[y*W+left-1]>=0.99999) left--;
            while(right<W-1 && right-x<54 && L[y*W+right+1]>=0.99999) right++;
            x=Math.round((left+right)/2);
            while(up>0 && y-up<54 && L[(up-1)*W+x]>=0.99999) up--;
            while(down<H-1 && down-y<54 && L[(down+1)*W+x]>=0.99999) down++;
            y=Math.round((up+down)/2);
         }
         i=y*W+x;p=L[i];
      }
      var found=-1;
      for(var j=0;j<=8;j++) {
         if(j>1 && Math.min(x,y,W-1-x,H-1-y)<radii[j] && p-profile[1]<3*sigma) break;
         var m=profile[j]=sample(x,y,j),delta=p-m;
         if(delta>Math.max(5*sigma,1.9*(buf[23]-buf[8])) &&
            p-buf[27]>0.38*delta) {found=j;break;}
      }
      if(found<0) continue;
      // A ridge stays bright on both sides along its long axis.
      var ridge=false;
      for(var k=0;k<16;k++) {
         var dx=rings[found][k][0],dy=rings[found][k][1];
         var ax=x+dx,ay=y+dy,bx=x-dx,by=y-dy;
         if(ax<0||ax>=W)ax=bx;
         if(bx<0||bx>=W)bx=ax;
         if(ay<0||ay>=H)ay=by;
         if(by<0||by>=H)by=ay;
         if(Math.min(L[ay*W+ax],L[by*W+bx])>p-0.2*(p-profile[found])) {ridge=true;break;}
      }
      if(ridge) continue;
      // Follow the radial profile until it levels out. A rising profile
      // usually means a neighbour or extended structure, not more star.
      var end=found,limit=p-profile[found];
      for(var j=found+1;j<radii.length;j++) {
         profile[j]=sample(x,y,j);
         var fall=profile[j-1]-profile[j];
         if(fall<Math.max(0.75*sigma,1e-5*limit)) break;
         end=j;
      }
      var R=Math.min(92,radii[end]+2);
      for(var dy=-Math.min(y,R);dy<=Math.min(H-1-y,R);dy++){
         var dx=Math.floor(Math.sqrt(R*R-dy*dy)),row=(y+dy)*W;
         mask.fill(1,row+Math.max(0,x-dx),row+Math.min(W,x+dx+1));
      }
   }
   return mask;
}

// Interpolate across the union of all footprints. Endpoints must be outside
// every star. Shorter spans carry more weight. A plane interpolates exactly.
function fillSky(ch,W,H,mask,sigma) {
   var n=W*H,weights=new Float64Array(n),sums=ch.map(function(){return new Float64Array(n);});
   function scan(x,y,dx,dy) {
      var step=dx+W*dy,run=0;
      while(x>=0 && x<W && y<H) {
         var i=x+y*W;
         if(mask[i]) run++;
         else if(run) {
            var len=run+1,a=i-len*step;
            if(x-len*dx>=0 && x-len*dx<W && y-len*dy>=0) {
               var contrast=0;
               for(var c=0;c<ch.length;c++) contrast+=Math.abs(ch[c][a]-ch[c][i]);
               var wt=1/(len*len*(1+Math.pow(contrast/(ch.length*Math.max(0.0001,sigma*8)),2)));
               for(var j=1;j<len;j++){
                  var idx=a+j*step,f=j/len;
                  weights[idx]+=wt;
                  for(var c=0;c<ch.length;c++)
                     sums[c][idx]+=wt*((1-f)*ch[c][a]+f*ch[c][i]);
               }
            }
            run=0;
         }
         x+=dx;y+=dy;
      }
   }
   for(var y=0;y<H;y++){
      if(y%128===0) checkpoint();
      scan(0,y,1,0);
      if(y){scan(0,y,1,1);scan(W-1,y,-1,1);}
   }
   for(var x=0;x<W;x++){scan(x,0,0,1);scan(x,0,1,1);scan(x,0,-1,1);}
   for(var i=0;i<n;i++) if(weights[i])
      for(var c=0;c<ch.length;c++) ch[c][i]=sums[c][i]/weights[i];
   // At a corner, no line may have sky at both ends. Only there use the
   // nearest anchored neighbours to propagate a fill into the corner.
   for(var pass=0;pass<2;pass++) for(var j=0;j<n;j++) {
      var i=pass?j:n-1-j;
      if(!mask[i] || weights[i]) continue;
      var u=i%W,v=Math.floor(i/W),k=-1;
      if(u+1<W && (!mask[i+1]||weights[i+1])) k=i+1;
      else if(v+1<H && (!mask[i+W]||weights[i+W])) k=i+W;
      else if(u && (!mask[i-1]||weights[i-1])) k=i-1;
      else if(v && (!mask[i-W]||weights[i-W])) k=i-W;
      if(k>=0) {
         weights[i]=1;
         for(var c=0;c<ch.length;c++) ch[c][i]=ch[c][k];
      }
   }
}

function removeLinearStars(ch,W,H) {
   var sigma=noiseLevel(ch,W,H);
   var mask=stellarMask(ch,W,H,sigma);
   fillSky(ch,W,H,mask,sigma);
}

// Use one linear reference for both measurement and display. Process padded
// blocks to bound JS working memory. Write only the central part of each block.
function buildReference(im,progress) {
   var W=im.width,H=im.height,N=im.isColor?3:1,step=1024,pad=168;
   var total=Math.ceil(W/step)*Math.ceil(H/step),done=0;
   var ref=new Image(im);
   try {
      for(var y=0;y<H;y+=step) for(var x=0;x<W;x+=step) {
         progress("Removing stars "+(++done)+" / "+total+"...");
         var x1=Math.min(W,x+step),y1=Math.min(H,y+step);
         var l=Math.max(0,x-pad),t=Math.max(0,y-pad);
         var r=Math.min(W,x1+pad),b=Math.min(H,y1+pad);
         var channels=[],input=new Rect(l,t,r,b),output=new Rect(x,y,x1,y1);
         for(var c=0;c<N;c++) {
            var data=[];
            im.getSamples(data,input,c);
            channels.push(data);
         }
         removeLinearStars(channels,r-l,b-t);
         for(var c=0;c<N;c++) {
            var part=new Array((x1-x)*(y1-y)),k=0,data=channels[c];
            for(var row=y;row<y1;row++) {
               var start=(row-t)*(r-l)+x-l;
               for(var col=0;col<x1-x;col++) part[k++]=data[start+col];
            }
            ref.setSamples(part,output,c);
         }
      }
      return ref;
   } catch(e) {ref.free();throw e;}
}

function guide(im,stf,w,h) {
   var copy=new Image(im);
   try {
      copy.applyDisplayFunction(stf);
      return copy.render().scaledTo(w,h);
   } finally {copy.free();}
}

// Plane slopes represent full-axis changes. Convert to per-pixel rates
// before taking the direction, even on non-square sensors.
function direction(f,W,H) {
   var x=f.a/(W-1),y=f.b/(H-1),n=Math.sqrt(x*x+y*y);
   return Math.max(Math.abs(f.a),Math.abs(f.b))<1e-12?null:[x/n,y/n];
}

function arrows(g,fits,W,H,w,h,unit) {
   var radius=Math.min(h*0.105,w*0.083),colors=[0xffff5757,0xff59ff81,0xff55acff];
   function line(x,y,u,v) {
      g.drawLine(Math.round(x),Math.round(y),Math.round(u),Math.round(v));
   }
   fits.forEach(function(f,c){
      var dir=direction(f,W,H);
      if(!dir) return;
      var color=fits.length===1?0xffffffff:colors[c];
      var cx=w/2+(c-(fits.length-1)/2)*radius*2.55,cy=h/2;
      var dx=dir[0],dy=dir[1],x=cx+radius*dx,y=cy+radius*dy;
      var head=radius*0.38;
      function stroke(ink,thick) {
         g.pen=new Pen(ink,thick);
         line(cx-radius*dx,cy-radius*dy,x,y);
         line(x,y,x-head*dx+head*0.55*dy,y-head*dy-head*0.55*dx);
         line(x,y,x-head*dx-head*0.55*dy,y-head*dy+head*0.55*dx);
      }
      stroke(0xd0000000,5*unit);stroke(color,2*unit);
      var label=fits.length===1?"L":"RGB".charAt(c);
      var lx=Math.round(cx-4*unit),ly=Math.round(cy+radius+16*unit);
      g.pen=new Pen(0xff000000);g.drawText(lx+unit,ly+unit,label);
      g.pen=new Pen(color);g.drawText(lx,ly,label);
   });
}

function main() {
   var win=ImageWindow.activeWindow;
   if(win.isNull) throw Error("Open a linear integration first.");
   var view=win.mainView,im=view.image,N=im.isColor?3:1,W=im.width,H=im.height;
   if(Math.min(W,H)<256) throw Error("Use an image at least 256 pixels on each side.");
   var d=new Dialog,screen=d.availableScreenRect;
   d.windowTitle="Perimeter Gradient 0.10    |    "+view.id+"    "+W+" x "+H;
   var scale=Math.min(screen.width*0.51/W,Math.min(screen.height*(H>W?0.52:0.72),Math.max(200,screen.height-d.logicalPixelsToPhysical(225)))/H);
   var w=Math.max(1,Math.round(W*scale)),h=Math.max(1,Math.round(H*scale));
   var stf=view.stf,original=guide(im,stf,w,h),canvas=new Control(d),panel=new VerticalSizer;
   canvas.setFixedWidth(w); canvas.setFixedHeight(h);
   d.sizer=new HorizontalSizer; d.sizer.margin=12; d.sizer.spacing=16;
   var stack=new VerticalSizer;
   stack.spacing=5;stack.addStretch();stack.add(canvas);
   d.sizer.add(stack);d.sizer.add(panel);panel.spacing=5;
   var controls=[],layout=null,cache=null,busy=false,ready=false;
   function textLine(str) {
      var l=new Label(d);l.text=str;panel.add(l);return l;
   }
   function field(title,min,max,value,slider) {
      var row=new HorizontalSizer,l=new Label(d),spin=new SpinBox(d);
      l.text=title;row.add(l);row.addStretch();
      spin.minValue=min;spin.maxValue=max;spin.value=value;
      row.add(spin);panel.add(row);controls.push(spin);
      var bar=null;
      if(slider) {
         bar=new Slider(d,false);bar.setRange(min,max);bar.value=value;
         bar.setScaledMinWidth(230);panel.add(bar);controls.push(bar);
         bar.onValueUpdated=function(v){if(spin.value!==v) spin.value=v; refresh();};
      }
      spin.onValueUpdated=function(v){if(bar && bar.value!==v) bar.value=v; refresh();};
      return spin;
   }
   textLine("SAMPLING REGIONS");
   var margin=field("Outer margin (%)",0,30,1,true);
   margin.toolTip="The fit excludes this margin. The gradient extends to every edge.";
   var inside=field("Inner boundary (%)",1,45,10,true);
   var trimX=field("Horizontal clip (%)",0,45,17,true);
   trimX.toolTip="Trim this percentage of the image width from each end of the top and bottom strips.";
   var trimY=field("Vertical clip (%)",0,45,17,true);
   trimY.toolTip="Trim this percentage of the image height from each end of the left and right strips.";
   var info=textLine("H 66%    V 66%    /    23.8% of frame");
   panel.addSpacing(6);
   textLine("BACKGROUND FIT");
   var tile=field("Tile size (px)",16,128,64,false);
   var grow=field("Star mask growth (px)",0,10,3,false);
   var share=new CheckBox(d);share.text="Shared RGB direction";share.checked=false;
   share.toolTip="Fit one direction with a separate nonnegative slope per channel.";
   if(N===3) {panel.add(share);controls.push(share);}
   share.onCheck=function(){refresh();};
   var clip=new CheckBox(d);clip.text="Clip outputs to [0,1]";clip.checked=false;
   clip.toolTip="Optional for integer export. Discards negative samples and highlights above 1.";
   panel.add(clip);controls.push(clip);clip.onCheck=function(){refresh();};
   panel.addStretch();
   var reference=null,starless=null;
   function linearReference() {
      if(!reference) reference=buildReference(im,message);
      return reference;
   }
   var mag=textLine("R 000.00%   G 000.00%   B 000.00%");
   mag.toolTip="Brightest minus darkest fitted sky across the full frame, divided by centre sky.";
   var status=textLine("Fit uses the star-removed image.");
   var toolsRow=new HorizontalSizer;toolsRow.spacing=6;
   var hideStars=new CheckBox(d),after=new CheckBox(d),tiles=new ComboBox(d);
   hideStars.text="Star-removed";after.text="Corrected";
   hideStars.toolTip="Show the linear reference used for the fit, with the source STF.";
   after.toolTip="Compare corrected and original pixels with the same STF. No new window is created.";
   tiles.addItem("Tiles off");
   for(var c=0;c<N;c++) tiles.addItem((N===1?"L":"RGB".charAt(c))+" tiles");
   tiles.currentItem=0;
   tiles.toolTip="Green: weight at least 0.5. Amber: lower positive weight. Red: excluded.";
   toolsRow.add(hideStars);toolsRow.add(after);toolsRow.addStretch();toolsRow.add(tiles);
   controls.push(hideStars,after,tiles);
   var legend=new Label(d);
   stack.add(toolsRow);stack.add(legend);
   var header=new Label(d),rows=[];
   header.text="OPPOSING PAIRS     |     Direction difference     |     Strength difference     |     Used";
   header.toolTip="Compared with the final fit. Review above 10 degrees or 20% slope difference. Sparse means fewer than 8 pairs, poor geometry or under 60% retained. Weak means unreliable direction.";
   stack.add(header);
   for(var i=0;i<N;i++){
      var row=new Label(d);
      row.text="R    Review    |    180.0°    |    1000.0%    |    100000/100000 pairs";
      row.toolTip=header.toolTip;rows.push(row);stack.add(row);
   }
   stack.addStretch();
   function updateLegend() {
      if(!current() || tiles.currentItem<=0){
         legend.text=current()?"Sky change (%) relative to centre. Arrows point toward brighter sky.":"Original and corrected views use the same screen stretch.";
         return;
      }
      var count=[0,0,0];
      cache.fits[tiles.currentItem-1].tiles.forEach(function(t){count[tileClass(t)]++;});
      legend.text="Green "+count[0]+" used     Amber "+count[1]+" low weight     Red "+count[2]+" rejected";
   }
   tiles.onItemSelected=function(){updateLegend();canvas.update();};
   function preview(corrected,checked) {
      if(busy) return;
      if(!checked){canvas.update();return;}
      if(corrected && !current()){after.checked=false;return;}
      if(corrected) hideStars.checked=false;else after.checked=false;
      busy=true;create.enabled=apply.enabled=false;
      controls.forEach(function(c){c.enabled=false;});
      try {
         if(corrected && !cache.preview) {
            message("Preparing corrected preview...");
            if(cache.output && !cache.output.isNull) cache.preview=guide(cache.output.mainView.image,stf,w,h);
            else cache.preview=correctedGuide(im,cache.fits,stf,w,h,clip.checked);
         } else if(!corrected && !starless) {
            message("Preparing reference...");
            starless=guide(linearReference(),stf,w,h);
         }
      } catch(e) {
         after.checked=hideStars.checked=false;
         if(e!==stopRequested){console.show();console.warningln("Preview failed. "+String(e));}
      } finally {
         busy=false;controls.forEach(function(c){c.enabled=true;});if(cancelled) d.cancel();else refresh();
      }
   }
   hideStars.onCheck=function(v){preview(false,v);};
   after.onCheck=function(v){preview(true,v);};
   var create=new PushButton(d),apply=new PushButton(d);
   create.text="Create Gradient";apply.text="Apply Gradient";
   panel.add(create);panel.add(apply);
   var cancel=new PushButton(d);cancel.text="Cancel";panel.add(cancel);
   cancel.onClick=function(){
      cancelled=true;
      if(!busy) d.cancel();
      else {cancel.enabled=false;status.text="Cancelling...";}
   };
   function key(){return [margin.value,inside.value,trimX.value,trimY.value,tile.value,grow.value,share.checked,clip.checked].join("/");}
   function current(){return cache && cache.key===key() && !cache.sky.isNull;}
   function refresh() {
      if(!ready || busy) return;
      var valid=margin.value<inside.value,match=valid && current();
      layout=valid?layoutBands(W,H,margin.value,inside.value,trimX.value,trimY.value):null;
      info.text=valid?("H "+(100-2*Math.max(trimX.value,margin.value))+"%    V "+
         (100-2*Math.max(trimY.value,margin.value))+"%    /    "+
         layout.percent.toFixed(1)+"% of frame"):"Increase the inner boundary.";
      var applied=match && cache.output && !cache.output.isNull;
      after.enabled=tiles.enabled=!!match;
      if(!match) after.checked=false;
      mag.text=match?cache.fits.map(function(f,c){return (N===1?"L":"RGB".charAt(c))+" "+magnitude(f);}).join("   "):"Sky change relative to centre";
      rows.forEach(function(row,i){
         row.text=match?cache.checks[i]:(i===0?"Run a fit to compare opposite edges.":" ");
      });
      updateLegend();
      status.text=match?"Arrows point toward brighter sky.":"Fit uses the star-removed image.";
      cancel.text=applied?"Close":"Cancel";
      create.enabled=valid && !match;apply.enabled=valid && !applied;canvas.update();
   }
   canvas.onPaint=function(){
      var g=new Graphics(this);
      try {
         g.drawBitmap(0,0,after.checked && current() && cache.preview?cache.preview:(hideStars.checked && starless?starless:original));
         if(!layout) return;
         if(current() && tiles.currentItem>0) paintTiles(g,cache.fits[tiles.currentItem-1],W,H,w,h);
         var width=Math.max(1,this.logicalPixelsToPhysical(1));
         g.brush=new Brush(0x00000000);
         function outline(color,penWidth) {
            g.pen=new Pen(color,penWidth);
            layout.boxes.forEach(function(r){
               var a=Math.round(w*r[0]/W),b=Math.round(h*r[1]/H);
               g.drawRect(a,b,Math.max(a+1,Math.round(w*r[2]/W)-1),
                              Math.max(b+1,Math.round(h*r[3]/H)-1));
            });
         }
         outline(0xc0000000,width*3);outline(0xff43ffdb,width);
         if(current()) arrows(g,cache.fits,W,H,w,h,width);
      } finally {g.end();}
   };
   function message(msg){status.text=msg;checkpoint();}
   function run(correct) {
      if(busy || !layout) return;
      busy=true;create.enabled=apply.enabled=false;
      controls.forEach(function(c){c.enabled=false;});
      var failure=null;
      try {
         if(!current()) {
            var fits=[],ref=linearReference();
            for(var c=0;c<N;c++) {
               message("Fitting channel "+(c+1)+" of "+N+"...");
               fits.push(measure(ref,c,layout,tile.value,grow.value));
            }
            if(N===3 && share.checked) shareDirection(fits,W,H);
            fits.forEach(function(f,c){
               console.writeln((N===1?"L":"RGB".charAt(c))+"   left to right "+f.a.toExponential(5)+
                  "   top to bottom "+f.b.toExponential(5)+"   centre "+f.c.toExponential(5)+"   change "+magnitude(f));
            });
            message("Checking opposing pairs...");
            var checks=diagnostics(fits,W,H);
            message("Creating gradient...");
            cache={key:key(),fits:fits,checks:checks,sky:render(win,fits,true,clip.checked)};
         }
         if(correct) {
            message("Applying to original...");
            cache.output=render(win,cache.fits,false,clip.checked);
         }
      } catch(e) {if(e!==stopRequested) failure=String(e);}
      finally {
         busy=false;controls.forEach(function(c){c.enabled=true;});if(cancelled) d.cancel();else refresh();
         if(failure) {
            console.show();console.warningln(failure);
            status.text="Fit failed. See process console.";
         }
      }
   }
   create.onClick=function(){run(false);};
   apply.onClick=function(){run(true);};
   legend.text="Sky change (%) relative to centre. Arrows point toward brighter sky.";
   d.adjustToContents();d.setFixedSize();ready=true;refresh();
   try {d.execute();} finally {if(reference) reference.free();}
}
main();
