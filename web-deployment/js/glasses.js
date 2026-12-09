// All geometry uses the same undistorted 640x480 canvas as the preview.
const colors=['#202a35','#00bce8','#f04b86','#e7b439','#56ce79','#9b74f5'];
/** Tests whether a landmark has finite canvas coordinates. */
const finite=p=>p&&Number.isFinite(p.x)&&Number.isFinite(p.y);
/** Returns the center of two landmarks. */
const mid=(a,b)=>({x:(a.x+b.x)/2,y:(a.y+b.y)/2});
/** Clamps a dimension to a safe interval. */
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
/** Derives eye centers, roll and independently fitted lenses and temple arms. */
export function glassesPose(points){
 if(!points||![33,133,362,263].every(i=>finite(points[i])))return null;
 let a={center:mid(points[33],points[133]),width:Math.hypot(points[33].x-points[133].x,points[33].y-points[133].y)},b={center:mid(points[362],points[263]),width:Math.hypot(points[362].x-points[263].x,points[362].y-points[263].y)};
 if(a.center.x>b.center.x)[a,b]=[b,a];
 const d=Math.hypot(b.center.x-a.center.x,b.center.y-a.center.y);if(d<10||d>460||a.width<2||b.width<2)return null;
 const x=(a.center.x+b.center.x)/2,y=(a.center.y+b.center.y)/2,angle=Math.atan2(b.center.y-a.center.y,b.center.x-a.center.x);
 const project=q=>(q.x-x)*Math.cos(angle)+(q.y-y)*Math.sin(angle);
 const face=[234,454].every(i=>finite(points[i]))?[project(points[234]),project(points[454])].sort((a,b)=>a-b):null;
 const leftExtent=face?clamp(-face[0],d*.92,d*1.55):d*1.14;
 const rightExtent=face?clamp(face[1],d*.92,d*1.55):d*1.14;
 // Keep each lens centered on its eye, even if perspective makes one eye narrower.
 // The cheek landmarks influence frame width, while a bounded lens width preserves the bridge.
 const fit=(eye,extent)=>clamp(eye.width*1.30+(extent-d*.9)*.32,d*.55,d*.91);
 const leftW=fit(a,leftExtent),rightW=fit(b,rightExtent);
 const leftH=clamp(leftW*.70,d*.38,d*.65),rightH=clamp(rightW*.70,d*.38,d*.65);
 const leftEnd=Math.max(leftExtent,d/2+leftW/2+d*.035),rightEnd=Math.max(rightExtent,d/2+rightW/2+d*.035);
 return {x,y,angle,d,width:leftEnd+rightEnd,leftW,rightW,leftH,rightH,leftEnd,rightEnd};
}
/** Draws a slightly tapered optical frame with transparent lens fill. */
export function drawAdaptiveGlasses(ctx,p,color){
 const {d,leftW,rightW,leftH,rightH,leftEnd,rightEnd}=p;
 const stroke=Math.max(1.6,d*.038);ctx.lineWidth=stroke;ctx.strokeStyle=color;ctx.lineCap='round';ctx.lineJoin='round';
 for(const [cx,w,h] of [[-d/2,leftW,leftH],[d/2,rightW,rightH]]){
  const l=cx-w/2,r=cx+w/2,t=-h/2,b=h/2;
  ctx.beginPath();ctx.moveTo(l+w*.12,t);ctx.bezierCurveTo(l+w*.31,t-h*.025,r-w*.30,t-h*.025,r-w*.12,t);ctx.quadraticCurveTo(r,t,r,t+h*.22);ctx.bezierCurveTo(r-w*.025,b-h*.14,r-w*.16,b,cx,b);ctx.bezierCurveTo(l+w*.16,b,l+w*.025,b-h*.14,l,t+h*.22);ctx.quadraticCurveTo(l,t,l+w*.12,t);ctx.closePath();ctx.fillStyle='rgba(146,195,220,.055)';ctx.fill();ctx.stroke();
 }
 const innerL=-d/2+leftW/2,innerR=d/2-rightW/2,by=-Math.min(leftH,rightH)*.12;
 ctx.beginPath();ctx.moveTo(innerL,by);ctx.quadraticCurveTo((innerL+innerR)/2,by-d*.13,innerR,by);ctx.stroke();
 for(const [sign,w,h,end] of [[-1,leftW,leftH,leftEnd],[1,rightW,rightH,rightEnd]]){
  const outer=sign*(d/2+w/2);ctx.beginPath();ctx.moveTo(outer,-h*.22);ctx.lineTo(sign*end,-h*.28);ctx.stroke();
 }
}
/** Locates transparent padding and the two enclosed lens openings, if available. */
export function spriteAnchors(data,w,h){
 let x0=w,y0=h,x1=-1,y1=-1;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(data[(y*w+x)*4+3]>32){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}
 if(x1<x0||y1<y0)return null;
 const cw=x1-x0+1,ch=y1-y0+1,visited=new Uint8Array(w*h),q=new Int32Array(w*h),holes=[];
 for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
  const i=y*w+x;if(visited[i]||data[i*4+3]>48)continue;
  let head=0,tail=0,sx=0,sy=0,border=false;visited[i]=1;q[tail++]=i;
  while(head<tail){const k=q[head++],a=k%w,b=Math.floor(k/w);sx+=a;sy+=b;if(a===x0||a===x1||b===y0||b===y1)border=true;
   for(const [u,v] of [[a-1,b],[a+1,b],[a,b-1],[a,b+1]]){if(u<x0||u>x1||v<y0||v>y1)continue;const j=v*w+u;if(!visited[j]&&data[j*4+3]<=48){visited[j]=1;q[tail++]=j;}}
  }
  if(!border&&tail>cw*ch*.025)holes.push({x:sx/tail-x0,y:sy/tail-y0,n:tail});
 }
 const mid=cw/2;const left=holes.filter(p=>p.x<mid).sort((a,b)=>b.n-a.n)[0],right=holes.filter(p=>p.x>mid).sort((a,b)=>b.n-a.n)[0];
 const valid=left&&right&&right.x-left.x>cw*.28&&right.x-left.x<cw*.75&&Math.abs(left.y-right.y)<ch*.25;
 return {x0,y0,w:cw,h:ch,cx:valid?(left.x+right.x)/2:cw*.5,cy:valid?(left.y+right.y)/2:ch*.62,gap:valid?right.x-left.x:cw*.52};
}
/** Converts sprite lens anchors into an image placement around the detected eyes. */
export function spritePlacement(a,d){const k=d/a.gap;return {x:-a.cx*k,y:-a.cy*k,w:a.w*k,h:a.h*k};}
/** Maintains smoothed glasses geometry and selectable frame color. */
export class GlassesTracker{
 /** Initializes frame color and pose. */
 constructor(){this.color=0;this.style="adaptive";this.reset();this.cachedColor=-1;
 if(typeof Image!=='undefined'&&typeof document!=='undefined'){this.image=new Image();this.image.onload=()=>this.prepareSprite();this.image.src=new URL('../assets/glasses.png',import.meta.url).href;}}
 /** Crops the original PNG once and finds lens anchors before drawing. */
 prepareSprite(){const image=this.image;if(!image?.naturalWidth)return;const k=Math.min(1,512/Math.max(image.naturalWidth,image.naturalHeight));const c=document.createElement('canvas');c.width=Math.max(1,Math.round(image.naturalWidth*k));c.height=Math.max(1,Math.round(image.naturalHeight*k));const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(image,0,0,c.width,c.height);this.anchor=spriteAnchors(ctx.getImageData(0,0,c.width,c.height).data,c.width,c.height);if(!this.anchor)return;this.source=c;this.buffer=document.createElement('canvas');this.buffer.width=this.anchor.w;this.buffer.height=this.anchor.h;this.cachedColor=-1;}
 /** Caches the original sprite and recolors only when a clap/button changes color. */
 paintSprite(){if(!this.anchor||!this.buffer)return false;if(this.cachedColor!==this.color){const a=this.anchor,c=this.buffer.getContext('2d');c.clearRect(0,0,a.w,a.h);c.drawImage(this.source,a.x0,a.y0,a.w,a.h,0,0,a.w,a.h);if(this.color){c.globalCompositeOperation='source-atop';c.globalAlpha=.78;c.fillStyle=colors[this.color];c.fillRect(0,0,a.w,a.h);c.globalAlpha=1;c.globalCompositeOperation='source-over';}this.cachedColor=this.color;}return true;}
 /** Hides the overlay until a new face is detected. */
 reset(){this.pose=null;this.last=-Infinity;this.state='Menunggu wajah…';}
 /** Switches between adaptive vector geometry and the original PNG. */
 toggleStyle(){this.style=this.style==='adaptive'?'original':'adaptive';return this.style;}
 /** Cycles the frame palette. */
 nextColor(){this.color=(this.color+1)%colors.length;}
 /** Updates geometry using a smoothed face pose. */
 update(points,t){const p=glassesPose(points);if(!p){this.reset();return;}if(this.pose&&t-this.last<550){const a=.78,old=this.pose;for(const k of ['x','y','width','d','leftW','rightW','leftH','rightH','leftEnd','rightEnd'])p[k]=old[k]+a*(p[k]-old[k]);p.angle=old.angle+a*Math.atan2(Math.sin(p.angle-old.angle),Math.cos(p.angle-old.angle));}this.pose=p;this.last=t;this.state='Tracking wajah otomatis';}
 /** Renders the adaptive frame or the original sprite, aligned to both eyes. */
 draw(ctx,t){if(!this.pose||t-this.last>550){this.reset();return;}const p=this.pose;ctx.save();ctx.translate(p.x,p.y);ctx.rotate(p.angle);
 if(this.style==='original'&&this.paintSprite()){const a=spritePlacement(this.anchor,p.d);ctx.drawImage(this.buffer,a.x,a.y,a.w,a.h);}else drawAdaptiveGlasses(ctx,p,colors[this.color]);ctx.restore();}

}
export {ClapDetector} from './clap.js';
