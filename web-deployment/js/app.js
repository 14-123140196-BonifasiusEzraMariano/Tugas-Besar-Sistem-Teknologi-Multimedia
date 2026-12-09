import {FrameClock, TARGET_FPS} from './frame-clock.js';
import {VideoRecorder} from './recorder.js';
import {BlinkCounter} from './blink.js';
import {GlassesTracker,ClapDetector} from './glasses.js';
import {MoodTracker} from './mood.js';
/** Looks up an element by ID. */
const $=id=>document.getElementById(id), video=$('video'), view=$('view'),ctx=view.getContext('2d');
const small=document.createElement('canvas');small.width=320;small.height=240;const sc=small.getContext('2d',{willReadFrequently:true});
const blink=new BlinkCounter(),glasses=new GlassesTracker(),mood=new MoodTracker();
let clapCount=0, audioLevel=0, clapFlash=-Infinity, blinkFlash=-Infinity, lastCount=0, pendingLatency=null, latency=null, inferenceFps=0, lastInference=null, renderCount=0, firstRender=null, metrics=[], recordUrl=null;
const recorder=new VideoRecorder(s=>{$('recordStatus').textContent=s;refresh();},(blob,ext)=>{if(recordUrl)URL.revokeObjectURL(recordUrl);recordUrl=URL.createObjectURL(blob);const a=$('downloadRecord');a.href=recordUrl;a.download=`winkbeat-${Date.now()}.${ext}`;a.hidden=false;});
const audio=new ClapDetector(()=>{if(stream&&use('glasses')){glasses.nextColor();clapFlash=performance.now();clapCount++;$('clapCount').textContent=clapCount;$('audioStatus').textContent='Tepukan terdeteksi! Warna berubah.';}},v=>{audioLevel=v;$('audioLevel').value=v;},s=>{$('audioStatus').textContent=s;if(recorder.active&&!audio.running)recorder.stop();refresh();});
const clock=new FrameClock(video);
let mode='all',stream=null,lastFrame=-Infinity,lastTelemetry=-Infinity,fps=0,epoch=0,starting=false,micPending=false;
const titles={all:'WinkBeat · All-in-One',blink:'Blink Count',glasses:'Virtual Glasses',mood:'Expression Emoticon'};
const hints={all:'Kacamata terpasang otomatis saat wajah terdeteksi. Ekspresi aktif otomatis. Aktifkan mikrofon dan izinkan akses untuk tepukan.',blink:'Berkediplah secara alami. Sesuaikan ambang EAR jika diperlukan.',glasses:'Hadap kamera: kacamata mengikuti wajah otomatis. Tepuk tangan atau tekan C untuk ganti warna.',mood:'Ekspresi terdeteksi otomatis; kalibrasi netral bersifat opsional.'};
/** Returns whether the selected mode includes a feature. */
const use=k=>mode==='all'||mode===k;
/** All modes require facial landmarks. */
const needsFace=()=>true;
/** Displays the current device/model status. */
const status=s=>$('status').textContent=s;
blink.onFace=(points,t,scores)=>{if(!stream)return;const now=performance.now();if(lastInference!==null&&now>lastInference){const f=1000/(now-lastInference);inferenceFps=inferenceFps?inferenceFps*.75+f*.25:f;}lastInference=now;if(!points){pendingLatency=null;latency=null;}if(points){pendingLatency=t;if(use('blink')&&blink.count>lastCount)blinkFlash=now;}lastCount=blink.count;if(use('glasses'))glasses.update(points,t);if(use('mood'))mood.accept(points,scores,t);};
/** Updates controls to reflect the current device, mode and recording state. */
function refresh(){
 $('modeTitle').textContent=titles[mode];$('hint').textContent=hints[mode];
 for(const b of document.querySelectorAll('[data-mode]')){b.classList.toggle('active',b.dataset.mode===mode);b.setAttribute('aria-pressed',String(b.dataset.mode===mode));}
 const on=!!stream;$('start').disabled=on||starting;$('stop').disabled=!on&&!starting;$('mic').disabled=!on||micPending||recorder.active;$('record').disabled=!on||!audio.running||recorder.active;$('endRecord').disabled=!recorder.active;$('metricsDownload').disabled=!metrics.length;$('save').disabled=!on;$('resetBlink').disabled=!use('blink');$('threshold').disabled=!use('blink');$('landmarks').disabled=!use('blink');$('resetGlasses').disabled=!use('glasses');$('color').disabled=!use('glasses');$('glassesStyle').disabled=!use('glasses');$('calibrate').disabled=!on||!use('mood');$('overlay').disabled=!use('mood');$('mic').textContent=audio.running?'Matikan mikrofon':'Aktifkan mikrofon';$('placeholder').hidden=on;
}
/** Displays detector readiness or errors. */
function modelStatus(){if(!stream)return;const errors=[blink.error].filter(Boolean);if(errors.length){status(errors.join(' | '));return;}const loading=!blink.model;status(loading?'Kamera aktif · memuat model…':'Kamera aktif');}
/** Starts the single face worker when needed. */
function ensureModels(){
 if(!stream)return;
 if(needsFace()&&!blink.model&&!blink.worker.loading)void blink.load().then(modelStatus).catch(e=>{if(stream&&needsFace()&&e.message!=='Dibatalkan'){blink.error='Face Landmarker: '+e.message;modelStatus();}});
 /** Displays detector readiness or errors. */
 modelStatus();
}
/** Displays measured frame rate, processing latency and feature status. */
function telemetry(){
 $('latency').textContent=latency===null?'—':Math.round(latency)+' ms';$('inferenceFps').textContent=stream&&inferenceFps?inferenceFps.toFixed(1):'—';$('avgFps').textContent=firstRender!==null&&renderCount>1&&lastFrame>firstRender?((renderCount-1)*1000/(lastFrame-firstRender)).toFixed(1):'—';
 $('fps').textContent=stream&&fps?fps.toFixed(1):'—';$('count').textContent=use('blink')?blink.count:'—';$('ear').textContent=use('blink')&&Number.isFinite(blink.ear)&&performance.now()-blink.lastResult<550?blink.ear.toFixed(3):'—';
 $('trackStatus').textContent=!use('glasses')?'Mode tidak aktif':!stream?'Kamera belum aktif':blink.error?'Model gagal · Stop lalu mulai ulang':!blink.model?'Memuat detektor wajah…':glasses.state;
 const visible=!!mood.current&&performance.now()-mood.last<550;$('moodValue').textContent=use('mood')&&visible?mood.label:'—';$('moodStatus').textContent=!use('mood')?'Mode tidak aktif':!stream?'Kamera belum aktif':blink.error?'Model wajah gagal':!blink.model?'Memuat model…':!visible?'Menunggu wajah / blendshape…':(mood.base?'Kalibrasi opsional aktif · ':'Deteksi otomatis · ')+mood.label;
}
/** Center-crops the camera image to 4:3 without stretching the face. */
function drawCameraFrame(){const w=video.videoWidth,h=video.videoHeight;if(!w||!h)return;const sw=Math.min(w,h*4/3),sh=Math.min(h,w*3/4);ctx.drawImage(video,(w-sw)/2,(h-sh)/2,sw,sh,0,0,640,480);}
/** Draws new camera frames and effects; submits at most one frame to the worker. */
function loop(t){
 if(!stream||video.readyState<2)return;
 const delta=t-lastFrame;if(Number.isFinite(delta)&&delta>0)fps=fps?fps*.87+1000/delta*.13:1000/delta;lastFrame=t;if(firstRender===null)firstRender=t;renderCount++;
 drawCameraFrame();
 if(needsFace()&&blink.model&&!blink.worker.pending&&t-blink.lastTime>=60){sc.drawImage(view,0,0,320,240);blink.update(sc.getImageData(0,0,320,240),t);}
 if(use('blink'))blink.draw(ctx,$('landmarks').checked,t);
 if(use('glasses'))glasses.draw(ctx,t);
 if(use('mood'))mood.draw(ctx,640,480,t);
 if(use('blink')&&t-blinkFlash<260){ctx.save();ctx.strokeStyle=`rgba(124,225,187,${Math.max(0,1-(t-blinkFlash)/260)})`;ctx.lineWidth=8;ctx.strokeRect(4,4,632,472);ctx.restore();}
 if(use('glasses')&&audio.running){ctx.save();ctx.fillStyle='#0009';ctx.fillRect(12,440,156,28);ctx.fillStyle='#7ce1bb';ctx.fillRect(20,458,140*Math.min(1,audioLevel),4);ctx.font='12px system-ui';ctx.fillText(t-clapFlash<650?'TEPUKAN!':'Audio live',20,453);ctx.restore();}
 if(pendingLatency!==null){latency=Math.max(0,performance.now()-pendingLatency);pendingLatency=null;}
 ctx.save();ctx.font='bold 15px system-ui';ctx.textAlign='right';ctx.fillStyle='#000b';ctx.fillRect(536,8,96,29);ctx.fillStyle='#fff';ctx.fillText(`${fps.toFixed(1)} FPS`,624,28);ctx.restore();
 if(t-lastTelemetry>=1000){lastTelemetry=t;if(metrics.length<3600)metrics.push([Math.round(t-firstRender),mode,fps.toFixed(2),inferenceFps.toFixed(2),latency===null?'':latency.toFixed(1),blink.count,clapCount]);telemetry();refresh();}
}
/** Requests camera permission and begins the preview. */
async function start(){
 if(stream||starting)return;const token=++epoch;starting=true;refresh();status('Meminta izin kamera…');
 try{if(!navigator.mediaDevices?.getUserMedia)throw Error('Kamera membutuhkan HTTPS atau localhost.');const s=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:480},height:{ideal:360},frameRate:{ideal:TARGET_FPS,max:TARGET_FPS}},audio:false});if(token!==epoch){s.getTracks().forEach(x=>x.stop());return;}stream=s;video.srcObject=s;await video.play();if(token!==epoch)return;
 lastFrame=lastTelemetry=-Infinity;fps=0;clapCount=0;firstRender=null;renderCount=0;metrics=[];latency=null;pendingLatency=null;lastInference=null;inferenceFps=0;lastCount=0;blinkFlash=clapFlash=-Infinity;$('clapCount').textContent='0';blink.reset();glasses.reset();mood.reset();blink.counting=use('blink');clock.start(loop);ensureModels();
 }catch(e){if(token===epoch){await stop(false);status('Kamera gagal: '+e.message);}}finally{if(token===epoch){starting=false;refresh();}}
}
/** Finalizes recording and releases camera, microphone and worker. */
async function stop(report=true){
 recorder.stop();++epoch;starting=false;clock.stop();stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;blink.worker.close();blink.reset();glasses.reset();mood.reset();fps=0;ctx.clearRect(0,0,640,480);if(report)status('Kamera dihentikan');refresh();telemetry();await audio.stop().catch(()=>{});refresh();
}
/** Changes active effects and invalidates old worker results. */
function setMode(m){
 if(m===mode)return;mode=m;blink.reset();blink.counting=use('blink');glasses.reset();mood.reset();lastCount=0;blinkFlash=clapFlash=-Infinity;pendingLatency=null;latency=null;refresh();telemetry();ensureModels();
}
for(const b of document.querySelectorAll('[data-mode]'))b.addEventListener('click',()=>setMode(b.dataset.mode));
$('start').onclick=()=>void start();$('stop').onclick=()=>void stop();
$('mic').onclick=async()=>{const token=epoch;micPending=true;refresh();try{if(audio.running)await audio.stop();else{await audio.start();if(token!==epoch||!stream)await audio.stop();}}catch(e){$('audioStatus').textContent='Mikrofon gagal: '+e.message;status('Mikrofon gagal: '+e.message);}finally{micPending=false;refresh();}};
$('sensitivity').oninput=e=>{audio.setSensitivity(e.target.value);$('sensitivityValue').textContent=e.target.value+'%';};
$('save').onclick=()=>{if(!stream)return;view.toBlob(b=>{if(!b)return;const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=`winkbeat-${Date.now()}.png`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);},'image/png');};
$('threshold').oninput=e=>{blink.threshold=Number(e.target.value);$('thresholdValue').textContent=blink.threshold.toFixed(2);};
$('resetBlink').onclick=()=>{blink.reset();lastCount=0;telemetry();};$('resetGlasses').onclick=()=>{glasses.reset();telemetry();};$('color').onclick=()=>glasses.nextColor();$('glassesStyle').onclick=()=>{$('glassesStyle').textContent='Model: '+(glasses.toggleStyle()==='adaptive'?'adaptif':'PNG asli');};
$('calibrate').onclick=()=>{if(!mood.calibrate())status('Wajah belum terdeteksi untuk kalibrasi opsional.');else status('Kalibrasi netral berhasil.');telemetry();};$('overlay').onclick=()=>{mood.mode=(mood.mode+1)%3;$('overlay').textContent='Overlay: '+['floating','mask','corner'][mood.mode];};
document.addEventListener('keydown',e=>{if(e.repeat||/INPUT|BUTTON|TEXTAREA|SELECT/.test(e.target.tagName))return;const k=e.key.toLowerCase();if(k==='r'){if(use('blink'))$('resetBlink').click();if(use('glasses'))$('resetGlasses').click();}if(k==='c'){if(use('glasses'))$('color').click();else if(use('mood'))$('calibrate').click();}if(k==='e'&&use('mood'))$('overlay').click();if(k==='s'&&stream)$('save').click();});
$('record').onclick=()=>{try{if(recordUrl){URL.revokeObjectURL(recordUrl);recordUrl=null;$('downloadRecord').hidden=true;}recorder.start(view,audio.stream);}catch(e){$('recordStatus').textContent=e.message;refresh();}};
$('endRecord').onclick=()=>recorder.stop();
$('metricsDownload').onclick=()=>{const csv='elapsed_ms,mode,render_fps,inference_fps,frame_to_effect_ms,blink_count,clap_count\n'+metrics.map(r=>r.join(',')).join('\n');const u=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));const a=document.createElement('a');a.href=u;a.download='winkbeat-performance.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
window.addEventListener('pagehide',()=>{clock.stop();recorder.stop();stream?.getTracks().forEach(t=>t.stop());blink.worker.close();void audio.stop();});
/** Updates controls to reflect the current device, mode and recording state. */
refresh();telemetry();
