import {test} from 'node:test';
import assert from 'node:assert/strict';
import {ClapCore} from '../js/clap-core.js';
/** Feeds sample blocks to the detector and returns event count. */
function feed(core,seconds,signal=()=>0){let count=0;const blocks=Math.ceil(seconds*core.rate/512);for(let i=0;i<blocks;i++){const a=Float32Array.from({length:512},(_,j)=>signal((i*512+j)/core.rate));count+=Number(core.process(a).clap);}return count;}
/** Deterministic synthetic noise, not a recorded sound. */
function noise(seed=123){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296*2-1;};}
for(const rate of [44100,48000]){
 test(`short decaying broadband impulse at ${rate} Hz`,()=>{const c=new ClapCore(rate,60),r=noise();feed(c,.5);let n=feed(c,.065,t=>.65*Math.exp(-t/.012)*r());n+=feed(c,.5);assert.equal(n,1);});
 test(`sustained voiced and shouted harmonic signals at ${rate} Hz`,()=>{const c=new ClapCore(rate,100);feed(c,.5);let n=feed(c,.55,t=>.5*(Math.sin(2*Math.PI*230*t)+.35*Math.sin(2*Math.PI*460*t)+.2*Math.sin(2*Math.PI*690*t)));n+=feed(c,.4);assert.equal(n,0);});
 test(`sustained broadband noise at ${rate} Hz`,()=>{const c=new ClapCore(rate,100),r=noise();feed(c,.5);let n=feed(c,.28,()=>.45*r());n+=feed(c,.4);assert.equal(n,0);});
 test(`noisy consonant followed by vowel at ${rate} Hz`,()=>{const c=new ClapCore(rate,100),r=noise();feed(c,.5);let n=feed(c,.35,t=>t<.025?.45*r():.4*Math.sin(2*Math.PI*190*t)+.15*Math.sin(2*Math.PI*570*t));n+=feed(c,.4);assert.equal(n,0);});
}
