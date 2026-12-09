import {ClapCore} from './clap-core.js';
/** Manages microphone permission, the clap detector and silent audio graph. */
export class ClapDetector{
 /** Stores callbacks and initial sensitivity. */
 constructor(onClap,onLevel,onStatus=()=>{}){Object.assign(this,{onClap,onLevel,onStatus,running:false,sensitivity:70,generation:0});}
 /** Updates the live detection sensitivity. */
 setSensitivity(v){this.sensitivity=Number(v);this.node?.port.postMessage({type:'sensitivity',value:this.sensitivity});if(this.core)this.core.sensitivity=this.sensitivity;}
 /** Starts the microphone graph and AudioWorklet with an analyser fallback. */
 async start(){if(this.running)return;const token=++this.generation;const AC=window.AudioContext||window.webkitAudioContext;if(!AC)throw Error('Web Audio tidak tersedia');const ctx=new AC();this.ctx=ctx;let stream;try{await ctx.resume();stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false},video:false});if(token!==this.generation){stream.getTracks().forEach(t=>t.stop());if(ctx.state!=='closed')await ctx.close();return;}this.stream=stream;this.source=ctx.createMediaStreamSource(stream);this.gain=ctx.createGain();this.gain.gain.value=0;this.gain.connect(ctx.destination);
 let worklet=false;try{if(ctx.audioWorklet){await ctx.audioWorklet.addModule(new URL('./clap-worklet.js',import.meta.url));if(token!==this.generation)return;this.node=new AudioWorkletNode(ctx,'winkbeat-clap');this.node.port.onmessage=({data:m})=>{if(token!==this.generation||!this.running)return;if(m.type==='clap')this.onClap();if(m.type==='level')this.onLevel(m.value);};this.source.connect(this.node);this.node.connect(this.gain);this.setSensitivity(this.sensitivity);worklet=true;}}catch(e){console.warn('AudioWorklet fallback',e);}
 if(token!==this.generation)return;this.running=true;
 if(!worklet){this.core=new ClapCore(ctx.sampleRate,this.sensitivity);const an=ctx.createAnalyser();an.fftSize=512;this.source.connect(an);an.connect(this.gain);const b=new Float32Array(512);this.timer=setInterval(()=>{if(!this.running||token!==this.generation)return;an.getFloatTimeDomainData(b);const r=this.core.process(b);this.onLevel(r.level);if(r.clap)this.onClap();},512/ctx.sampleRate*1000);}
 this.onStatus('Mikrofon aktif · tepuk tangan');for(const track of stream.getAudioTracks()){track.onended=()=>{if(token===this.generation)void this.stop().then(()=>this.onStatus('Mikrofon terputus. Aktifkan ulang.'));};}
 }catch(e){if(token===this.generation)await this.stop();else stream?.getTracks().forEach(t=>t.stop());throw e;}}
 /** Stops the microphone and disconnects the audio graph. */
 async stop(){++this.generation;this.running=false;clearInterval(this.timer);this.node?.disconnect();this.source?.disconnect();this.gain?.disconnect();this.node=null;this.source=null;this.gain=null;this.core=null;this.stream?.getTracks().forEach(t=>t.stop());this.stream=null;const ctx=this.ctx;this.ctx=null;if(ctx&&ctx.state!=='closed')await ctx.close();this.onLevel(0);this.onStatus('Mikrofon belum aktif');}
}
