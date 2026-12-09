// Classic worker: the Tasks Vision WASM loader may use importScripts internally.
let model=null,last=-1;
self.onmessage=async ({data:m})=>{
  try {
    if(m.type==='init'){
      const root='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
      const {FaceLandmarker,FilesetResolver}=await import(root+'/vision_bundle.mjs');
      const files=await FilesetResolver.forVisionTasks(root+'/wasm');
      model=await FaceLandmarker.createFromOptions(files,{canvas:new OffscreenCanvas(320,240),baseOptions:{modelAssetPath:new URL('../assets/face_landmarker.task',self.location.href).href,delegate:'CPU'},runningMode:'VIDEO',numFaces:1,outputFaceBlendshapes:true,minFaceDetectionConfidence:.5,minFacePresenceConfidence:.5,minTrackingConfidence:.5});
      self.postMessage({type:'ready'});return;
    }
    if(m.type==='frame'){
      const t=Math.max(last+1,m.t);last=t;
      const result=model.detectForVideo(m.image,t);const p=result.faceLandmarks?.[0];const scores=Object.fromEntries((result.faceBlendshapes?.[0]?.categories||[]).map(c=>[c.categoryName,c.score]));
      self.postMessage({type:'result',id:m.id,generation:m.generation,t:m.t,points:p?p.map(q=>({x:q.x,y:q.y})):null,scores});
    }
  } catch(e){self.postMessage({type:'error',message:e.message||String(e)});}
};
