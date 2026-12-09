import {test} from 'node:test';
import assert from 'node:assert/strict';
import {spriteAnchors,spritePlacement} from '../js/glasses.js';
test('sprite removes padding and centers both transparent lenses',()=>{const w=100,h=50,data=new Uint8ClampedArray(w*h*4);for(const [x0,x1] of [[10,43],[56,89]])for(let y=15;y<=39;y++)for(let x=x0;x<=x1;x++)if(y===15||y===39||x===x0||x===x1)data[(y*w+x)*4+3]=255;const a=spriteAnchors(data,w,h);assert.deepEqual([a.x0,a.y0,a.w,a.h],[10,15,80,25]);assert.equal(a.gap,46);const p=spritePlacement(a,92);assert.equal(p.w,160);assert.equal(p.y,-24);});
test('opaque lens fallback and empty image',()=>{const data=new Uint8ClampedArray(20*10*4);assert.equal(spriteAnchors(data,20,10),null);for(let i=3;i<data.length;i+=4)data[i]=255;const a=spriteAnchors(data,20,10);assert.equal(a.cy,6.2);assert.ok(Number.isFinite(spritePlacement(a,70).w));});
