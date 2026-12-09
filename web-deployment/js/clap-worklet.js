import {ClapCore} from './clap-core.js';
class ClapProcessor extends AudioWorkletProcessor{
 /** Initializes audio block accumulation and sensitivity updates. */
 constructor(){super();this.core=new ClapCore(sampleRate);this.buffer=new Float32Array(512);this.offset=0;this.tick=0;this.maxLevel=0;this.port.onmessage=({data})=>{if(data.type==='sensitivity')this.core.sensitivity=data.value;};}
 /** Accumulates samples, emits events and writes silent output. */
 process(inputs,outputs){const channel=inputs[0]?.[0];if(channel){for(const x of channel){this.buffer[this.offset++]=x;if(this.offset===512){this.offset=0;const r=this.core.process(this.buffer);this.maxLevel=Math.max(this.maxLevel,r.level);if(r.clap)this.port.postMessage({type:'clap'});if(++this.tick>=Math.max(1,Math.round(sampleRate/512/20))){this.tick=0;this.port.postMessage({type:'level',value:this.maxLevel});this.maxLevel=0;}}}}// The output remains silent, no microphone feedback.
 for(const output of outputs)for(const c of output)c.fill(0);return true;}
}
registerProcessor('winkbeat-clap',ClapProcessor);
