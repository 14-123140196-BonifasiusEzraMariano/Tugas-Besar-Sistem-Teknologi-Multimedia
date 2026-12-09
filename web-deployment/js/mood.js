// Expression labels are heuristic facial-motion indicators, not emotion measurements.
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const avg=(s,a,b)=>((s[a]||0)+(s[b]||0))/2;
/** Maps facial blendshape scores to four heuristic expression labels. */
export function classifyMood(scores,base=null){
 const s=scores||{},v=k=>clamp((s[k]||0)-(base?.[k]||0)*.75,0,1);
 const smile=(v('mouthSmileLeft')+v('mouthSmileRight'))/2;
 const frown=(v('mouthFrownLeft')+v('mouthFrownRight'))/2;
 const brow=(v('browDownLeft')+v('browDownRight'))/2;
 const press=(v('mouthPressLeft')+v('mouthPressRight'))/2;
 const upper=v('browInnerUp'), nose=(v('noseSneerLeft')+v('noseSneerRight'))/2;
 const values={happy:smile*1.4,sad:frown*.95+upper*.25,angry:brow*.8+press*.30+nose*.22};
 let label='neutral',best=.24;for(const [k,v] of Object.entries(values)){if(v>best){label=k;best=v;}}return {label,values};
}
/** Smooths facial expression scores and draws an emoticon. */
export class MoodTracker{
 /** Loads local emoticon images and initializes expression state. */
 constructor(){this.mode=0;this.assets={};for(const s of ['happy','sad','angry','neutral']){const i=new Image();i.src=new URL(`../assets/${s}.png`,import.meta.url).href;this.assets[s]=i;}this.reset();}
 /** Clears the optional baseline and previous scores. */
 reset(){this.base=null;this.current=null;this.label='—';this.last=-Infinity;this.smooth=null;this.candidate=null;this.frames=0;}
 /** Accepts new landmarks and blendshapes and debounces label changes. */
 accept(points,scores,t){if(!points||!scores||!Object.keys(scores).length){this.current=null;this.label='—';this.smooth=null;this.candidate=null;this.frames=0;return;}this.current={points,scores};this.last=t;if(!this.smooth)this.smooth={...scores};else for(const k of Object.keys(scores))this.smooth[k]=(this.smooth[k]||0)*.35+scores[k]*.65;const {label}=classifyMood(this.smooth,this.base);if(label===this.candidate)this.frames++;else{this.candidate=label;this.frames=1;}if(this.label==='—'||this.frames>=2)this.label=label;}
 /** Stores the current neutral expression as an optional baseline. */
 calibrate(){if(!this.current)return false;this.base={...this.current.scores};this.smooth={...this.base};this.label='neutral';this.candidate='neutral';this.frames=0;return true;}
 /** Draws the selected expression asset and label on the canvas. */
 draw(ctx,w,h,t){if(!this.current||t-this.last>550||!this.assets[this.label])return;const p=this.current.points;const selected=[10,152,234,454].map(i=>p[i]).filter(Boolean);if(selected.length<4)return;const x=Math.min(...selected.map(q=>q.x)),y=Math.min(...selected.map(q=>q.y)),bw=Math.max(...selected.map(q=>q.x))-x,bh=Math.max(...selected.map(q=>q.y))-y;const size=this.mode===1?Math.min(bw,bh)*.95:Math.max(36,Math.min(86,bw*.47));const xx=this.mode===2?w-size-12:this.mode===1?x+(bw-size)/2:clamp(x+bw+5,0,w-size),yy=this.mode===2?12:this.mode===1?y+(bh-size)/2:clamp(y-size*.25,0,h-size);const img=this.assets[this.label];ctx.save();if(img.complete&&img.naturalWidth)ctx.drawImage(img,xx,yy,size,size);else{ctx.font=`${size*.85}px sans-serif`;ctx.fillText({happy:'🙂',sad:'☹️',angry:'😠',neutral:'😐'}[this.label],xx,yy+size*.85);}const labels={happy:'Happy',sad:'Sad',angry:'Angry',neutral:'Neutral'};ctx.font='bold 12px system-ui';ctx.textAlign='center';ctx.fillStyle='#000b';ctx.fillRect(xx,Math.min(h-18,yy+size+2),size,18);ctx.fillStyle='#fff';ctx.fillText(labels[this.label],xx+size/2,Math.min(h-5,yy+size+15));ctx.restore();}
}
