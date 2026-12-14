(() => {
  "use strict";
  const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
  class SquareCropper {
    constructor(canvas, onChange) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.onChange = onChange;
      this.image = null;
      this.drag = null;
      this.state = {zoom:1,x:0,y:0};
      canvas.addEventListener("pointerdown", e => {
        if (!this.image || e.button !== 0 || this.drag) return;
        canvas.setPointerCapture(e.pointerId);
        this.drag = {id:e.pointerId,x:e.clientX,y:e.clientY};
      });
      canvas.addEventListener("pointermove", e => {
        if (e.pointerId !== this.drag?.id) return;
        const size = Math.min(this.canvas.clientWidth,this.canvas.clientHeight) || 1;
        this.move((e.clientX-this.drag.x)/size,(e.clientY-this.drag.y)/size);
        this.drag.x=e.clientX;
        this.drag.y=e.clientY;
      });
      for (const event of ["pointercancel","lostpointercapture","pointerup"]) {
        canvas.addEventListener(event,e => { if (e.pointerId===this.drag?.id) this.drag=null; });
      }
      const directions = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
      canvas.addEventListener("keydown",e => {
        if (!this.image) return;
        const d=directions[e.key];
        if (d) {
          const increment=e.shiftKey ? .05 : .01;
          this.move(d[0]*increment,d[1]*increment);
        } else if (["-","+","="].includes(e.key)) this.setZoom(this.state.zoom+(e.key==="-"?-.1:.1));
        else return;
        e.preventDefault();
      });
    }
    setImage(image,state={zoom:1,x:0,y:0}) {
      this.image=image; this.drag=null; this.state={...state}; this.draw();
    }
    move(x,y) { this.change({...this.state,x:this.state.x+x,y:this.state.y+y}); }
    reset() { this.change({zoom:1,x:0,y:0}); }
    setZoom(raw) {
      const zoom=clamp(Math.round(raw*10)/10,1,3.5);
      const ratio=zoom/this.state.zoom;
      this.change({zoom,x:this.state.x*ratio,y:this.state.y*ratio});
    }
    change(next) {
      if (!this.image) return;
      const w=this.image.naturalWidth,h=this.image.naturalHeight;
      const base=next.zoom/Math.min(w,h);
      const mX=(w*base-1)/2,mY=(h*base-1)/2;
      next.x=clamp(next.x,-mX,mX); next.y=clamp(next.y,-mY,mY);
      if (["x","y","zoom"].every(k=>Math.abs(this.state[k]-next[k])<1e-8)) return;
      this.state=next;this.draw();this.onChange?.(next);
    }
    draw() {
      this.ctx.clearRect(0,0,this.canvas.width,this.canvas.height);
      if (this.image) drawSquare(this.image,this.state,this.canvas);
    }
    exportCroppedCanvas(size=224) { return square(this.image,this.state,size); }
  }
  function drawSquare(image,state,canvas) {
    const {zoom=1,x=0,y=0}=state || {};
    const src=Math.min(image.naturalWidth,image.naturalHeight)/zoom;
    const cx=(image.naturalWidth-src)/2-x*src,cy=(image.naturalHeight-src)/2-y*src;
    canvas.getContext("2d").drawImage(image,cx,cy,src,src,0,0,canvas.width,canvas.height);
  }
  function square(image,state,size=224) {
    const c=document.createElement("canvas");c.width=c.height=size;
    drawSquare(image,state,c);return c;
  }
  function quality(canvas,resolution) {
    const {width:w,height:h}=canvas;
    const {data}=canvas.getContext("2d").getImageData(0,0,w,h);
    let dark=0,bright=0,clear=0,edges=0,peak=0,flat=0;
    const tones=new Set(),luma=new Float32Array(w*h);
    for(let i=0;i<w*h;i++) {
      const j=i*4,r=data[j],g=data[j+1],b=data[j+2];
      const light=.2126*r+.7152*g+.0722*b;
      luma[i]=light;
      if(i>w && i%w && luma[i]===luma[i-1] && luma[i]===luma[i-w]) flat++;
      if(light<18) dark++;
      if(light>244) bright++;
      if(data[j+3]<240) clear++;
      if(tones.size<512) tones.add((r<<16)|(g<<8)|b);
    }
    for(let y=1;y<h-1;y++)for(let x=1;x<w-1;x++) {
      const i=y*w+x;
      const v=luma[i]*4-luma[i-1]-luma[i+1]-luma[i-w]-luma[i+w];
      edges+=v*v;peak=Math.max(peak,Math.abs(v));
    }
    const n=w*h;
    const fail=message=>({blocked:true,message,warn:true});
    if (resolution<96) return fail("Resolusi potongan terlalu kecil. Kurangi zoom atau ganti foto.");
    if (clear/n>.03) return fail("Ada bagian transparan. Gunakan foto tanpa latar transparan.");
    if (tones.size<200 || peak<2 || flat/n>.89) return fail("Detail warna sangat terbatas. Gunakan foto asli tanpa ilustrasi.");
    if (dark/n>.84 || bright/n>.84) return fail("Sebagian besar foto terlalu gelap atau terang. Ambil ulang.");
    const warnings=[];
    if(resolution<224) warnings.push("resolusi rendah");
    if(dark/n>.35||bright/n>.25) warnings.push("pencahayaan tidak merata");
    if(edges/n<12) warnings.push("kemungkinan buram");
    return warnings.length ? {warn:true,message:"Periksa kembali, "+warnings.join(", ")+"."}
      : {warn:false,message:"Periksa fokus, tepi lesi, dan cahaya."};
  }
  function review(image,state) {
    const canvas=square(image,state);
    return {canvas,quality:quality(canvas,Math.min(image.naturalWidth,image.naturalHeight)/(state?.zoom||1))};
  }
  Object.assign(window.Derma,{SquareCropper,square,quality,review});
})();
