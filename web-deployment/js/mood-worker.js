let classicalFeatures;
self.onmessage=async({data:m})=>{try{
  if(m.type==='init'){({classicalFeatures}=await import('./mood.js'));self.postMessage({type:'ready'});return;}
  if(m.type==='frame')self.postMessage({type:'result',id:m.id,generation:m.generation,features:classicalFeatures(m.image)});
}catch(e){self.postMessage({type:'error',message:e.message||String(e)});}};
