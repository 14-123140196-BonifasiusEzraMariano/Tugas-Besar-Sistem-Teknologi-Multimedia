// OpenCV initialization and Lucas–Kanade both stay outside the main thread.
let lib=null,prev=null,points=null,generation=-1;
function clear(){prev?.delete();prev=null;points=null;}
async function init(){
  // Override relative WASM paths if the CDN build uses a separate WASM file.
  self.Module={locateFile:path=>'https://docs.opencv.org/4.10.0/'+path};
  importScripts('https://docs.opencv.org/4.10.0/opencv.js');
  let cv=self.cv;
  if(cv&&typeof cv.then==='function')cv=await cv;
  for(let i=0;i<400&&!cv?.Mat;i++){await new Promise(r=>setTimeout(r,100));cv=self.cv;}
  if(!cv?.Mat||!cv?.calcOpticalFlowPyrLK)throw Error('OpenCV.js tidak menyediakan Lucas–Kanade.');
  lib=cv;
}
function track(im,m){
  if(generation!==m.generation){clear();generation=m.generation;}
  if(!points)points=m.points.map(p=>({x:p.x/2,y:p.y/2}));
  const cv=lib;let rgba,gray,p0,p1,back,s1,s2,e1,e2;
  try{
    rgba=cv.matFromImageData(im);gray=new cv.Mat();cv.cvtColor(rgba,gray,cv.COLOR_RGBA2GRAY);
    if(!prev){prev=gray;gray=null;return points.map(p=>({x:p.x*2,y:p.y*2}));}
    p0=cv.matFromArray(3,1,cv.CV_32FC2,points.flatMap(p=>[p.x,p.y]));
    p1=new cv.Mat();back=new cv.Mat();s1=new cv.Mat();s2=new cv.Mat();e1=new cv.Mat();e2=new cv.Mat();
    const win=new cv.Size(15,15),criteria=new cv.TermCriteria(cv.TermCriteria_COUNT|cv.TermCriteria_EPS,20,.03);
    cv.calcOpticalFlowPyrLK(prev,gray,p0,p1,s1,e1,win,2,criteria);
    cv.calcOpticalFlowPyrLK(gray,prev,p1,back,s2,e2,win,2,criteria);
    const next=[];
    for(let i=0;i<3;i++){
      const x=p1.data32F[i*2],y=p1.data32F[i*2+1],err=Math.hypot(back.data32F[i*2]-points[i].x,back.data32F[i*2+1]-points[i].y);
      if(!s1.data[i]||!s2.data[i]||!Number.isFinite(x+y+err)||err>1.5||x<0||x>=im.width||y<0||y>=im.height){clear();return null;}
      next.push({x,y});
    }
    points=next;prev.delete();prev=gray;gray=null;
    return points.map(p=>({x:p.x*2,y:p.y*2}));
  }finally{for(const mat of [rgba,gray,p0,p1,back,s1,s2,e1,e2])mat?.delete();}
}
self.onmessage=async({data:m})=>{try{
  if(m.type==='init'){await init();self.postMessage({type:'ready'});return;}
  if(m.type==='frame')self.postMessage({type:'result',id:m.id,generation:m.generation,points:track(m.image,m)});
}catch(e){clear();self.postMessage({type:'error',message:e.message||String(e)});}};
