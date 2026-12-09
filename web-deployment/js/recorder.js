/** Records the filtered canvas together with a clone of the permitted microphone track. */
export class VideoRecorder {
  /** @param {(state:string)=>void} onState @param {(blob:Blob,ext:string)=>void} onFile */
  constructor(onState,onFile){this.onState=onState;this.onFile=onFile;this.recorder=null;this.timer=null;this.chunks=[];this.tracks=[];}
  /** True while recording or finishing the file. */
  get active(){return !!this.recorder;}
  /** Starts recording only when a live microphone is available. */
  start(canvas,micStream){
    if(this.active)return;
    if(!window.MediaRecorder||!canvas.captureStream)throw Error('Browser tidak mendukung rekaman canvas. Gunakan Chrome/Edge terbaru.');
    const mic=micStream?.getAudioTracks().find(t=>t.readyState==='live'&&t.enabled);
    if(!mic)throw Error('Aktifkan mikrofon terlebih dahulu agar video bersuara.');
    const video=canvas.captureStream(30);const audio=mic.clone();this.tracks=[...video.getVideoTracks(),audio];
    const stream=new MediaStream(this.tracks);
    const mime=['video/webm;codecs=vp8,opus','video/webm','video/mp4'].find(x=>MediaRecorder.isTypeSupported(x));
    try{
      const r=new MediaRecorder(stream,{...(mime?{mimeType:mime}:{}),videoBitsPerSecond:1800000,audioBitsPerSecond:96000});
      this.recorder=r;this.chunks=[];let failed=false;
      r.ondataavailable=e=>{if(e.data.size)this.chunks.push(e.data);};
      r.onerror=e=>{failed=true;this.onState('Rekaman gagal: '+(e.error?.message||'MediaRecorder'));this.stop();};
      r.onstop=()=>{const type=r.mimeType||this.chunks[0]?.type||'video/webm';const blob=new Blob(this.chunks,{type});this.release();if(!failed&&blob.size){this.onFile(blob,type.includes('mp4')?'mp4':'webm');this.onState('Rekaman siap diunduh. Periksa suara dan sinkronisasi.');}else this.onState('Rekaman gagal atau kosong.');};
      audio.onended=()=>this.stop();r.start(1000);this.timer=setTimeout(()=>this.stop(),180000);this.onState('Merekam video + suara (maks. 3 menit)…');
    }catch(e){this.release();throw e;}
  }
  /** Finalizes the file before releasing cloned input tracks. */
  stop(){if(this.recorder?.state!=='inactive')this.recorder?.stop();}
  /** Releases only tracks owned by this recorder, not the live preview. */
  release(){clearTimeout(this.timer);this.tracks.forEach(t=>t.stop());this.tracks=[];this.chunks=[];this.recorder=null;}
}
