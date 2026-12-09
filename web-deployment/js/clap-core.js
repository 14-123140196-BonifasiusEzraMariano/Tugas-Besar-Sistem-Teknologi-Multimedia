/** Short broadband impulse detector, with a delayed decay check to reject speech. */
export class ClapCore {
  /** Initializes FFT buffers, background estimator and transient state. */
  constructor(sampleRate, sensitivity=65) {
    this.rate=sampleRate; this.sensitivity=sensitivity;
    this.floor=.0015; this.previous=.0015; this.elapsed=0; this.last=-Infinity;
    this.warmup=.35; this.quiet=0; this.candidate=null; this.blocked=false;
    this.n=512; this.re=new Float64Array(this.n); this.im=new Float64Array(this.n);
    this.window=Float64Array.from({length:this.n},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(this.n-1)));
  }
  /** Estimates energy spread and spectral flatness across non-DC frequency bands. */
  spectrum(samples) {
    const n=this.n,r=this.re,im=this.im; r.fill(0); im.fill(0);
    for(let i=0;i<n;i++)r[i]=(samples[i]||0)*this.window[i];
    for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){const x=r[i];r[i]=r[j];r[j]=x;}}
    for(let len=2;len<=n;len*=2){for(let k=0;k<len/2;k++){const a=-2*Math.PI*k/len,c=Math.cos(a),s=Math.sin(a);for(let i=k;i<n;i+=len){const j=i+len/2,x=r[j]*c-im[j]*s,y=r[j]*s+im[j]*c;r[j]=r[i]-x;im[j]=im[i]-y;r[i]+=x;im[i]+=y;}}}
    let total=0, mid=0, high=0, upper=0, sum=0, logs=0, bins=0;
    const top=Math.min(10000,this.rate*.48);
    for(let i=1;i<n/2;i++){const f=i*this.rate/n,p=r[i]*r[i]+im[i]*im[i];if(f<100||f>top)continue;total+=p;if(f>=500&&f<2000)mid+=p;if(f>=2000)high+=p;if(f>=4000)upper+=p;if(f>=500){sum+=p;logs+=Math.log(p+1e-12);bins++;}}
    const den=Math.max(total,1e-12);
    return {mid:mid/den,high:high/den,upper:upper/den,flatness:bins?Math.exp(logs/bins)/(sum/bins+1e-12):0};
  }
  /** Checks a short onset for energy spread; sensitivity cannot disable this gate. */
  broadband(samples){const s=this.spectrum(samples);return s.mid>=.045&&s.high>=.28&&s.upper>=.09&&s.flatness>=.12;}
  /** Evaluates a block; emits only after a short impulse has decayed. */
  process(samples){
    let sum=0,peak=0;for(const x of samples){sum+=x*x;peak=Math.max(peak,Math.abs(x));}
    const rms=Math.sqrt(sum/Math.max(1,samples.length)),dt=samples.length/this.rate;
    this.elapsed+=dt;const s=Math.max(0,Math.min(100,this.sensitivity))/100;
    const gate=Math.max(.006+.025*(1-s),this.floor*(3+2*(1-s)));
    const peakGate=Math.max(.025+.085*(1-s),this.floor*7);
    const quietGate=Math.max(.004,gate*.58,this.floor*1.6);
    const quietBefore=this.quiet; let clap=false;
    if(rms<quietGate){this.quiet+=dt;if(this.quiet>=.09)this.blocked=false;}else this.quiet=0;
    if(this.elapsed<=this.warmup){this.floor=Math.max(.0003,this.floor*.96+rms*.04);this.previous=rms;return {clap,rms,peak,level:Math.min(1,Math.max(rms*6,peak*1.7)),gate};}
    if(this.candidate){
      const c=this.candidate;c.age+=dt;c.maxRms=Math.max(c.maxRms,rms);
      // A clap should decay rapidly; speech/shouting often stays loud for much longer.
      const decayGate=Math.max(quietGate,c.maxRms*.12);
      if(rms<=decayGate)c.decay+=dt;else{c.decay=0;c.active+=dt;}
      if(c.active>.085||c.age>.16){this.candidate=null;this.blocked=true;}
      else if(c.age>=.045&&c.decay>=.043){clap=true;this.last=this.elapsed;this.candidate=null;this.blocked=true;this.quiet=0;}
    }else if(!this.blocked&&this.elapsed-this.last>.40&&quietBefore>=.065&&rms>gate&&peak>peakGate&&rms>Math.max(this.previous*2.1,this.floor*3)&&peak/Math.max(rms,1e-8)>1.8){
      if(this.broadband(samples))this.candidate={age:dt,active:dt,decay:0,maxRms:rms};else this.blocked=true;
    }
    // Only learn the background from quiet samples; do not learn loud speech as noise.
    if(!this.candidate&&rms<gate*.65)this.floor=Math.max(.0003,this.floor*.985+rms*.015);
    this.previous=rms;return {clap,rms,peak,level:Math.min(1,Math.max(rms*6,peak*1.7)),gate};
  }
}
