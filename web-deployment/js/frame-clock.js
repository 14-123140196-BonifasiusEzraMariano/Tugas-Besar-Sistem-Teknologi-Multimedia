/** Maximum requested camera/render/recording rate. Actual rate depends on hardware. */
export const TARGET_FPS=30;
const PERIOD=1000/TARGET_FPS;
/** Drives drawing from new decoded camera frames, with a paced RAF fallback. */
export class FrameClock {
 /** @param {HTMLVideoElement} video live camera element */
 constructor(video){this.video=video;this.active=false;this.handle=null;this.generation=0;this.native=typeof video.requestVideoFrameCallback==='function'&&typeof video.cancelVideoFrameCallback==='function';}
 /** Starts one callback chain and resets the fallback timing. */
 start(draw){this.stop();this.active=true;this.due=null;this.lastKey=null;const generation=this.generation;
  const tick=(t)=>{if(!this.active||generation!==this.generation)return;this.handle=null;this.schedule(tick);
   if(this.video.readyState<2)return;
   if(this.native){draw(t);return;}
   const key=this.video.currentTime;
   if(key===this.lastKey)return;
   if(this.due!==null&&t+0.5<this.due)return;
   const next=this.due===null?t+PERIOD:this.due+PERIOD;
   this.due=next<t-0.5?t+PERIOD:next;this.lastKey=key;draw(t);
  };this.schedule(tick);
 }
 /** Requests exactly one next callback. */
 schedule(tick){this.handle=this.native?this.video.requestVideoFrameCallback(tick):requestAnimationFrame(tick);}
 /** Cancels pending work and rejects stale callbacks from earlier sessions. */
 stop(){this.active=false;this.generation++;if(this.handle!==null){if(this.native)this.video.cancelVideoFrameCallback(this.handle);else cancelAnimationFrame(this.handle);}this.handle=null;}
}
