// A single in-flight frame, no backlog. Worker timeouts never block the UI.
/** Manages one in-flight worker frame and rejects stale results. */
export class FrameWorker {
  /** Stores the worker URL, callbacks and request state. */
  constructor(url, onResult, onError) {
    this.url=url; this.onResult=onResult; this.onError=onError;
    this.worker=null; this.ready=false; this.pending=false; this.generation=0; this.serial=0;
  }
  /** Starts the worker and awaits model readiness. */
  load(){
    if(this.ready)return Promise.resolve();
    if(this.loading)return this.loading;
    const w=new Worker(this.url); this.worker=w;
    this.loading=new Promise((resolve,reject)=>{
      this.rejectLoad=reject;
      this.timer=setTimeout(()=>this.fail('Library belum siap setelah 60 detik. Coba ulangi.'),60000);
      w.onmessage=({data:m})=>{
        if(this.worker!==w)return;
        if(m.type==='ready'){
          clearTimeout(this.timer);this.ready=true;this.loading=null;this.rejectLoad=null;resolve();return;
        }
        if(m.type==='error') {this.fail(m.message);return;}
        if(m.type==='result'){
          if(m.id!==this.serial)return;
          clearTimeout(this.timer);this.pending=false;
          if(m.generation===this.generation)this.onResult(m);
        }
      };
      w.onerror=e=>{e.preventDefault();if(this.worker===w)this.fail(e.message||'Worker gagal.');};
      w.onmessageerror=()=>{if(this.worker===w)this.fail('Data worker tidak dapat dibaca.');};
      w.postMessage({type:'init'});
    });
    return this.loading;
  }
  /** Transfers one frame and sets an inference timeout. */
  frame(image,t,extra={}){
    if(!this.ready||this.pending)return false;
    this.pending=true;const id=++this.serial;
    this.timer=setTimeout(()=>this.fail('Pemrosesan terlalu lama. Ulangi mode.'),12000);
    try {this.worker.postMessage({type:'frame',id,generation:this.generation,image,t,...extra},[image.data.buffer]);}
    catch(e){this.fail(e.message);return false;}
    return true;
  }
  /** Invalidates previous generation results. */
  reset(){this.generation++;} // old replies release busy flag but never affect new state
  /** Closes the worker and reports a loading or inference error. */
  fail(message){const reject=this.rejectLoad;this.dispose();reject?.(new Error(message));this.onError(message);}
  /** Terminates the worker and clears pending state. */
  dispose(){clearTimeout(this.timer);this.worker?.terminate();this.worker=null;this.ready=false;this.pending=false;this.loading=null;this.rejectLoad=null;this.generation++;}
  /** Cancels pending initialization and terminates the worker. */
  close(){const reject=this.rejectLoad;this.dispose();reject?.(new Error('Dibatalkan'));}
}
