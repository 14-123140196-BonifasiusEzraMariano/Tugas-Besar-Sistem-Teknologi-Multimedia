import {FrameWorker} from './worker-client.js';
const LEFT=[33,160,158,133,153,144], RIGHT=[362,385,387,263,373,380];
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
/** Calculates EAR from six eye landmarks in canvas coordinates. */
export function eyeRatio(points,idx){const p=idx.map(i=>points[i]);if(p.some(x=>!x))return NaN;const w=distance(p[0],p[3]);return w>0?(distance(p[1],p[5])+distance(p[2],p[4]))/(2*w):NaN;}
// Shared face detector: one inference supplies both blink and automatic glasses.
/** Tracks blink events and shares detected landmarks with other effects. */
export class BlinkCounter{
 /** Initializes the shared face worker and EAR state. */
 constructor(){this.threshold=.22;this.error='';this.counting=true;this.onFace=()=>{};this.worker=new FrameWorker(new URL('./blink-worker.js',import.meta.url),m=>{this.points=m.points?.map(p=>({x:p.x*640,y:p.y*480}))||null;this.lastResult=performance.now();if(this.counting)this.observe(this.points?(eyeRatio(this.points,LEFT)+eyeRatio(this.points,RIGHT))/2:NaN,m.t);this.onFace(this.points,m.t,m.scores);},e=>{this.error=e;this.points=null;this.lastResult=-Infinity;this.observe(NaN,0);this.onFace(null,0,null);});this.reset();}
 /** Reports face worker readiness. */
 get model(){return this.worker.ready;}
 /** Clears the blink state and invalidates old frames. */
 reset(){this.worker.reset();this.count=0;this.closedAt=null;this.frames=0;this.ear=NaN;this.lastTime=-Infinity;this.lastResult=-Infinity;this.points=null;}
 /** Loads the face detector asynchronously. */
 load(){this.error='';return this.worker.load();}
 /** Submits a fresh image if the worker is idle. */
 update(image,t){if(!this.model||this.worker.pending||t-this.lastTime<60)return;this.lastTime=t;this.worker.frame(image,t);}
 /** Counts a blink when EAR returns above the hysteresis threshold. */
 observe(ear,t){this.ear=ear;if(!Number.isFinite(ear)){this.closedAt=null;this.frames=0;return;}if(ear<this.threshold){if(this.closedAt===null)this.closedAt=t;this.frames++;}else if(ear>this.threshold+.015&&this.closedAt!==null){const elapsed=t-this.closedAt;if(this.frames>=1&&elapsed>=65&&elapsed<=900)this.count++;this.closedAt=null;this.frames=0;}}
 /** Draws the eye landmark markers when enabled. */
 draw(ctx,show,t){if(!show||!this.points||t-this.lastResult>550)return;ctx.fillStyle='#7ce1bb';for(const i of [...LEFT,...RIGHT]){const p=this.points[i];if(!p)continue;ctx.beginPath();ctx.arc(p.x,p.y,2.2,0,Math.PI*2);ctx.fill();}}
}
