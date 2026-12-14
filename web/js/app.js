(() => {
"use strict";
const D=window.Derma,$=id=>document.getElementById(id),all=(selector,root=document)=>[...root.querySelectorAll(selector)];
const {icon}=D, show=(node,on=true)=>{node.hidden=!on;}, on=(id,fn)=>$(id).addEventListener("click",fn);
const modeNames={loading:"Memuat model",ready:"Model aktif",error:"Tanpa model"};
const pages={single:"Pemeriksaan lesi",multi:"Bandingkan lesi",time:"Perkembangan lesi"};
const stamps=new Intl.DateTimeFormat("id-ID",{day:"numeric",month:"short",year:"numeric"});
const modal=$("modal"),body=$("dialogBody");
let current="single",status="loading",runtime=null,modelAttempt=0;
let session="",single=null,result=null,revision=0,loadingFile=false,pending=false,view="crop",opacity=50;
let entries=[],multiRevision=0,comparing=false,adding=false,nextLabel=1;
let past=[null,null],dates=["",""],timeIndex=0,timeRevision=[0,0];
D.icons();
function message(id,text="") {$(id).textContent=text;show($(id),Boolean(text));}
function action(text,symbol,fn,css="btn") {
  const b=document.createElement("button");b.type="button";b.className=css;
  b.innerHTML=icon(symbol);b.append(document.createTextNode(text));b.addEventListener("click",fn);
  return b;
}
function smallAction(label,symbol,fn) {
  const b=action("",symbol,fn,"icon-btn");b.title=label;b.setAttribute("aria-label",label);return b;
}
function el(tag,className="",text="") {
  const node=document.createElement(tag);node.className=className;node.textContent=text;return node;
}
function openBox(title,content,large=false) {
  $("dialogTitle").textContent=title;modal.classList.toggle("full",large);
  body.replaceChildren(content);D.icons(body);modal.showModal();modal.scrollTop=0;
}
modal.addEventListener("close",()=>{if(!modal.open)body.replaceChildren();});
on("close",()=>modal.close());
modal.addEventListener("click",e=>{
  if(e.target!==modal)return;
  const r=modal.getBoundingClientRect();
  if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)modal.close();
});
function ask(title,text,label,done) {
  const box=el("div"),actions=el("div","actions");
  actions.append(action("Batal","X",()=>modal.close()),action(label,"Check",()=>{modal.close();done();},"btn primary"));
  box.append(el("p","",text),actions);openBox(title,box);
}
function stampSession() {
  const bytes=crypto.getRandomValues(new Uint8Array(4));
  session="DT-"+Array.from(bytes,x=>x.toString(16).padStart(2,"0")).join("").toUpperCase();
  $("caseID").textContent=session;$("caseDate").textContent=stamps.format(new Date());
}
function page(name,focus=true) {
  for(const key of Object.keys(pages))show($(key),key===name);
  all("[data-page]").forEach(b=>{
    if(b.dataset.page===name)b.setAttribute("aria-current","page");
    else b.removeAttribute("aria-current");
  });
  current=name;$("heading").textContent=pages[name];document.title="DermaTriage · "+pages[name];
  if(focus){$("heading").focus({preventScroll:true});window.scrollTo(0,0);}
}
all("[data-page]").forEach(b=>b.onclick=()=>page(b.dataset.page));
on("guide",()=>openBox("Panduan foto",$("guideContent").content.cloneNode(true)));
on("about",()=>{
  openBox("Tentang model",$("modelContent").content.cloneNode(true));
  if (window.DermaEmbedded?.downloads) {
    all(".diagrams a",body).forEach(a=>{
      const key=a.getAttribute("href").split("/").pop();
      if(window.DermaEmbedded.downloads[key])a.href="data:image/gif;base64,"+window.DermaEmbedded.downloads[key];
    });
  }
  $("diagramSelect").onchange=e=>{
    const index=e.target.value,wrap=$("diagramView");
    wrap.replaceChildren();show(wrap,index!=="");
    if(index==="")return;
    const image=new Image();image.src=all(".diagrams a",body)[Number(index)].href;
    image.alt=e.target.selectedOptions[0].textContent;
    wrap.append(image,action("Tutup animasi","X",()=>{wrap.replaceChildren();show(wrap,false);$("diagramSelect").value="";},"text"));
  };
  updateStatus();
});
function updateStatus(){
  all(".status").forEach(n=>{n.dataset.state=status;n.querySelector(".state-text").textContent=modeNames[status];});
  show($("systemAlert"),status==="error");
  if($("runtimeDetail"))$("runtimeDetail").textContent=runtime
    ? "MobileNetV4 Conv Small · "+runtime.meta.run_name+" · ONNX, 224 × 224 piksel. Model ini berbeda dari ensemble pada eksperimen lengkap."
    : modeNames[status]+". Belum ada sesi inferensi yang siap.";
}
async function boot(){
  const attempt=++modelAttempt;
  status="loading";runtime=null;updateStatus();updateButtons();multiButtons();
  let timer;
  try{
    const model=await Promise.race([D.loadModel(),new Promise((_,reject)=>{
      timer=setTimeout(()=>reject(new Error("Pemuatan model terlalu lama")),45000);
    })]);
    if(attempt!==modelAttempt)return;
    runtime=model;status="ready";
    if(result && result.score==null) invalidate("Model aktif. Periksa kembali bingkai untuk menjalankan analisis.");
  }catch(error){
    if(attempt!==modelAttempt)return;
    status="error";console.warn("Model tidak tersedia",error);
  }finally{
    clearTimeout(timer);updateStatus();updateButtons();multiButtons();
  }
}
all(".retry").forEach(b=>b.onclick=boot);
function release(entry){if(entry?.url)URL.revokeObjectURL(entry.url);}
async function readPhoto(file){
  if(!file||!file.size)throw new Error("Berkas kosong. Pilih foto lain.");
  if(file.size>20*1024*1024)throw new Error("Foto melebihi 20 MB. Pilih versi yang lebih kecil.");
  if(!/^image\/(jpeg|png|webp|heic|heif)$/i.test(file.type))throw new Error("Format tidak didukung. Pilih JPG, PNG, atau WebP.");
  const url=URL.createObjectURL(file),image=new Image();
  try{
    await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=reject;image.src=url;});
    if(!image.naturalWidth||!image.naturalHeight || image.naturalWidth*image.naturalHeight>50e6)throw new Error("size");
    // Match identical decoded images even if filenames or metadata differ.
    const thumb=document.createElement("canvas");thumb.width=thumb.height=88;
    const tc=thumb.getContext("2d");tc.drawImage(image,0,0,88,88);
    const key=image.naturalWidth+"-"+image.naturalHeight+"-"+thumb.toDataURL("image/png");
    return {url,image,key,file,state:{zoom:1,x:0,y:0}};
  }catch(e){
    URL.revokeObjectURL(url);
    throw new Error(e.message==="size"?"Resolusi foto terlalu besar. Gunakan berkas hingga 50 MP.":"Foto tidak terbaca. Ekspor sebagai JPG atau PNG, lalu coba kembali.");
  }
}
function input(id,handler) {
  $(id).onchange=e=>{
    const files=Array.from(e.target.files||[]);e.target.value="";
    if(files.length)handler(files);
  };
}
function dropTarget(node,over,run){
  node.ondragover=e=>{e.preventDefault();over(true);};
  node.ondragleave=e=>{if(!node.contains(e.relatedTarget))over(false);};
  node.ondrop=e=>{e.preventDefault();over(false);const f=Array.from(e.dataTransfer.files);if(f.length)run(f);};
}
for(const event of ["dragover","drop"]) window.addEventListener(event,e=>{if(e.dataTransfer?.types?.includes("Files"))e.preventDefault();});
function fullView(entry,title,state,map=false){
  const holder=el("div","big-view");
  if(map){
    const c=D.square(entry.image,state,224);
    c.getContext("2d").drawImage($("contrastMap"),0,0);c.style.width="min(72vw, 68vh)";
    holder.append(c);
  }else if(state){
    const canvas=D.square(entry.image,state,Math.min(1850,Math.round(Math.min(entry.image.naturalWidth,entry.image.naturalHeight)/state.zoom)));
    canvas.setAttribute("aria-label",title);holder.append(canvas);
  }else{
    const img=new Image();img.alt=title;img.src=entry.url;img.tabIndex=0;
    img.title="Klik untuk menukar ukuran asli dan ukuran layar";
    img.onclick=()=>img.classList.toggle("actual");
    img.onkeydown=e=>{if(e.key==="Enter")img.click();};holder.append(img);
  }
  openBox(title,holder,true);
}
function tools(target,editor){
  const slider=el("input"),out=el("output");
  Object.assign(slider,{type:"range",min:"1",max:"3.5",step:".1"});
  slider.setAttribute("aria-label","Perbesaran foto");
  const less=smallAction("Perkecil","Minus",()=>editor.setZoom(editor.state.zoom-.1));
  const more=smallAction("Perbesar","Plus",()=>editor.setZoom(editor.state.zoom+.1));
  const reset=action("Atur ulang","RotateCcw",()=>editor.reset(),"text");reset.title="Atur ulang bingkai";
  const sync=()=>{
    slider.value=String(editor.state.zoom);out.textContent=editor.state.zoom.toFixed(1).replace(".",",")+"×";
    less.disabled=editor.state.zoom<=1;more.disabled=editor.state.zoom>=3.5;
  };
  slider.oninput=()=>editor.setZoom(Number(slider.value));target.replaceChildren(less,slider,more,out,reset);sync();
  return sync;
}
function qualityLine(node,check){
  node.classList.toggle("warning",!!check.warn);
  node.innerHTML=icon(check.warn?"CircleAlert":"Focus");
  node.append(document.createTextNode(check.message));
}
let syncZoom=()=>{}, qualityFrame=0;
const cropper=new D.SquareCropper($("cropCanvas"),state=>{
  single.state={...state};syncZoom();
  invalidate("Bingkai berubah. Periksa dan analisis ulang.");
  single.check=null;updateButtons();
  cancelAnimationFrame(qualityFrame);
  qualityFrame=requestAnimationFrame(checkPhoto);
});
function checkPhoto(){
  if(!single)return;
  single.check=D.review(single.image,single.state).quality;
  qualityLine($("quality"),single.check);updateButtons();
}
function renderMap(){
  if(!result)return;
  D.renderHeatmapOverlay($("contrastMap"),result.crop,result.summary.heatmap,224,224,opacity/100);
}
function setView(which){
  if(!single)return;
  view=which==="map"&&!result?"crop":which;
  all("[data-view]").forEach(btn=>btn.setAttribute("aria-pressed",String(btn.dataset.view===view)));
  show($("cropCanvas"),view==="crop");show($("wholeImage"),view==="whole");show($("contrastMap"),view==="map");
  const bar=$("editor");
  if(view==="crop")syncZoom=tools(bar,cropper);
  if(view==="whole")bar.replaceChildren(el("span","","Kembali ke Bingkai untuk mengatur area analisis."));
  if(view==="map"){
    const slider=el("input"),out=el("output");
    Object.assign(slider,{type:"range",min:"0",max:"100",step:"5",value:String(opacity)});
    slider.setAttribute("aria-label","Opasitas peta kontras");
    slider.oninput=()=>{opacity=Number(slider.value);out.textContent=opacity+"%";renderMap();};
    bar.replaceChildren(el("span","map-title","Kontras piksel, bukan CAM"),slider,out);slider.oninput();
  }
  updateButtons();
}
all("[data-view]").forEach(btn=>btn.onclick=()=>setView(btn.dataset.view));
on("enlarge",()=>fullView(single,view==="whole"?"Foto utuh":view==="map"?"Kontras piksel · bukan CAM":"Bingkai lesi",view==="whole"?null:single.state,view==="map"));
function updateButtons(){
  const blocked=!single?.check || single.check.blocked || loadingFile || pending;
  $("confirm").disabled=Boolean(blocked || result || view!=="crop");
  $("analyzeBtn").disabled=Boolean(blocked || !$("confirm").checked || status==="loading" || view!=="crop" || result);
  $("analyzeBtn").querySelector("span").textContent=pending?"Menganalisis…":result?"Selesai":status==="loading"?"Memuat model…":status==="error"?"Tinjau piksel":"Analisis lesi";
  for(const name of ["pdfBtn","pngBtn"])$(name).disabled=!result||pending||loadingFile;
  $("replace").disabled=loadingFile;
}
function invalidate(reason="Pilih foto dan atur bingkai untuk memulai."){
  revision++;pending=false;result=null;opacity=50;$("confirm").checked=false;
  show($("result"),false);show($("emptyResult"));show(document.querySelector('[data-view="map"]'),false);
  $("emptyResult").querySelector("h3").textContent="Belum ada hasil";
  $("emptyResult").querySelector("p").textContent=reason;
  for(const name of ["analyzedImage","contrastMap"])$(name).getContext("2d").clearRect(0,0,224,224);
  $("score").textContent="";$("scoreNote").textContent="";
  message("singleMessage");message("saveMsg");
  if(view!=="crop"&&single)setView("crop");
  updateButtons();
}
function showSingle(entry){
  release(single);single=entry;view="crop";
  cropper.setImage(entry?.image||null);
  $("drop").closest(".viewer").classList.toggle("has-image",Boolean(entry));
  for(const id of ["emptyUpload","photoHint"])show($(id),!entry);
  for(const id of ["stage","photoActions","analysisActions"])show($(id),!!entry);
  if(entry){
    $("wholeImage").src=entry.url;setView("crop");checkPhoto();
  }else{
    $("wholeImage").removeAttribute("src");$("editor").replaceChildren();
  }
  updateButtons();
}
async function loadSingle(files){
  if(files.length!==1){message("singleMessage","Pilih satu foto saja atau gunakan Bandingkan lesi.");return;}
  const replace=async()=>{
    invalidate("Memeriksa foto…");
    const token=revision;
    loadingFile=true;showSingle(null);
    try{
      const entry=await readPhoto(files[0]);
      if(token!==revision){release(entry);return;}
      showSingle(entry);
      $("emptyResult").querySelector("p").textContent="Periksa bingkai lalu pilih "+(status==="error"?"Tinjau piksel.":"Analisis lesi.");
    }catch(err){
      if(token===revision){message("singleMessage",err.message);$("emptyResult").querySelector("p").textContent="Pilih foto lain untuk memulai.";}
    }finally{if(token===revision){loadingFile=false;updateButtons();}}
  };
  if(single && (result||hasNotes()))ask("Ganti foto sesi ini?","Hasil lama akan dibersihkan. Catatan tetap untuk lesi yang sama. Untuk pasien lain, mulai pemeriksaan baru.","Ganti foto",replace);
  else await replace();
}
input("file",loadSingle);input("camera",loadSingle);
for(const key of ["uploadBtn","replace"])on(key,()=>$("file").click());
on("cameraBtn",()=>$("camera").click());
dropTarget($("drop"),active=>show(document.querySelector(".drag-hint"),active),loadSingle);
document.addEventListener("paste",e=>{
  if(current!=="single"||modal.open||["INPUT","TEXTAREA","SELECT"].includes(e.target.tagName))return;
  const images=Array.from(e.clipboardData?.files||[]).filter(file=>file.type.startsWith("image/"));
  if(images.length){e.preventDefault();loadSingle(images);}
});
if(!/Mac|iPhone|iPad/.test(navigator.platform))$("pasteKeys").textContent="Ctrl V";
$("confirm").onchange=updateButtons;
on("analyzeBtn",async()=>{
  if($("analyzeBtn").disabled)return;
  const token=revision;
  pending=true;updateButtons();message("singleMessage");
  const crop=cropper.exportCroppedCanvas();
  $("emptyResult").querySelector("h3").textContent="Menganalisis foto…";
  $("emptyResult").querySelector("p").textContent="Pemrosesan berlangsung di perangkat ini.";
  try{
    const summary=D.pixelSummary(crop);
    const output=runtime?await D.infer(crop,runtime):{score:null,model:"Tinjauan piksel"};
    if(token!==revision)return;
    result={...output,crop,summary,when:new Date()};
    $("analyzedImage").getContext("2d").drawImage(crop,0,0);
    $("scoreLabel").textContent=result.score==null?"Tinjauan visual":"Skor model · skala 0–1";
    $("score").textContent=result.score==null?"Tanpa skor":D.scoreText(result.score);
    $("scoreNote").textContent=result.score==null?"Hanya indikator piksel. Tidak ada prediksi model.":"Skor riset dari satu foto. Tidak menunjukkan peluang kanker individu.";
    show($("emptyResult"),false);show($("result"));show(document.querySelector('[data-view="map"]'));
    if(current==="single"&&matchMedia("(max-width:810px)").matches){
      $("resultHeading").focus({preventScroll:true});$("resultHeading").closest(".summary").scrollIntoView({block:"start"});
    }
  }catch(e){
    if(token===revision){
      invalidate("Analisis gagal. Periksa gambar dan coba lagi.");
      message("singleMessage","Gambar tidak dapat dianalisis. Tidak ada skor yang disimpan.");
    }
  }finally{
    if(token===revision){pending=false;updateButtons();}
  }
});
on("showDetail",()=>{
  if(!result)return;
  const wrap=el("div"),dl=el("dl","details-data"),f=result.summary.features;
  wrap.append(el("p","","Indikator berikut dihitung dari piksel di bingkai. Nilainya tidak mengukur keganasan atau menjelaskan skor model."));
  const values=[["Asimetri horizontal",f.asymmetry],["Gradien tepi",f.borderIrregularity],["Kontras warna",f.colorContrast],["Selisih luminansi",f.luminanceDelta]];
  for(const [name,num] of values){
    const row=el("div");row.append(el("dt","",name),el("dd","",num.toFixed(3).replace(".",",")));dl.append(row);
  }
  wrap.append(dl,el("p","",result.model+(result.latencyMs?" · "+Math.round(result.latencyMs)+" ms":"")+" · 224 × 224 piksel"));
  wrap.append(action("Lihat peta kontras","Scan",()=>{modal.close();setView("map");$("stage").scrollIntoView({block:"nearest"});},"text"));
  openBox("Detail analisis",wrap);
});
$("notes").onsubmit=e=>e.preventDefault();
function hasNotes(){return ["age","diameter","site","note"].some(k=>$(k).value);}
for(const ext of ["pdf","png"])on(ext+"Btn",()=>{
  if(!result||!$("notes").reportValidity())return;
  message("saveMsg");
  try{
    D.saveReport({...result,id:session,date:result.when.toLocaleString("id-ID",{dateStyle:"medium",timeStyle:"short"}),
      age:$("age").value,diameter:$("diameter").value.replace(".",","),site:$("site").value,note:$("note").value.trim()},ext);
  }catch(e){message("saveMsg",e.message.startsWith("Catatan")?e.message:"Laporan gagal dibuat. Coba kembali di browser lain.");}
});
// The list revision changes on every mutation, so delayed predictions cannot repopulate a cleared list.
function clearRanks(){
  multiRevision++;comparing=false;adding=false;show($("multiHelp"),false);
  entries.forEach(entry=>{delete entry.score;});
  $("sameCase").checked=false;show($("statistics"),false);message("comparison");message("multiMsg");
}
function multiButtons(){
  const bad=entries.some(entry=>entry.check.blocked);
  $("compareBtn").disabled=adding||comparing||entries.length<2||bad||!$("sameCase").checked||!runtime;
  $("sameCase").disabled=adding||comparing||entries.length<2||bad;
  $("compareBtn").querySelector("span").textContent=comparing?"Membandingkan…":adding?"Memuat foto…":status==="error"?"Model tidak tersedia":"Bandingkan lesi";
}
function editCrop(entry){
  const shell=el("div","edit-frame"),frame=el("div","photo-frame"),c=el("canvas"),bar=el("div","tools");
  c.width=c.height=720;c.tabIndex=0;c.setAttribute("aria-label","Atur bingkai dengan geser atau tombol panah");frame.append(c);
  const quality=el("div","quality"),actions=el("div","actions");
  const ed=new D.SquareCropper(c,()=>{sync();qualityLine(quality,D.review(entry.image,ed.state).quality);});
  ed.setImage(entry.image,entry.state);
  const sync=tools(bar,ed);qualityLine(quality,entry.check);
  actions.append(action("Batal","X",()=>modal.close()),action("Terapkan","Check",()=>{
    modal.close();
    if(!entries.includes(entry))return;
    clearRanks();
    entry.state={...ed.state};entry.check=D.review(entry.image,entry.state).quality;renderGallery();
  },"btn primary"));
  shell.append(frame,bar,quality,actions);openBox("Bingkai "+entry.label,shell);
}
function photoButton(entry,crop,title) {
  const b=el("button","photo-open");b.setAttribute("aria-label","Perbesar "+title);
  if(crop)b.append(D.square(entry.image,entry.state,512));
  else{const img=new Image();img.alt=title;img.src=entry.url;b.append(img);}
  b.insertAdjacentHTML("beforeend",icon("Maximize2"));
  b.onclick=()=>fullView(entry,title,crop?entry.state:null);
  return b;
}
function renderGallery(){
  const grid=$("gallery"),count=entries.length;
  grid.replaceChildren();$("count").textContent=count+" / 6";
  show($("clearMulti"),count>0);show($("multiFoot"),count>0);
  const ranked=count>1&&entries.every(e=>Number.isFinite(e.score))?D.compareScores(entries):null;
  for(const entry of ranked?.sorted||entries){
    const item=el("article","item"),head=el("div","card-head"),info=el("div","item-info"),location=el("input");
    head.append(el("h3","",entry.label),smallAction("Hapus "+entry.label,"Trash2",()=>{
      clearRanks();release(entry);entries=entries.filter(e=>e!==entry);renderGallery();
    }));
    location.type="text";location.value=entry.location;location.placeholder="Lokasi tubuh";location.maxLength=42;
    location.setAttribute("aria-label","Lokasi "+entry.label);location.autocomplete="off";
    location.oninput=()=>{entry.location=location.value;};
    info.append(location,action("Bingkai","Crop",()=>editCrop(entry),"text"));
    item.append(head,photoButton(entry,true,entry.label),info);
    if(entry.check.warn){const q=el("div","quality");qualityLine(q,entry.check);item.append(q);}
    if(ranked){
      const score=el("div","item-score");
      score.append(el("span","","Skor model"),el("strong","",D.scoreText(entry.score)));item.append(score);
    }
    grid.append(item);
  }
  if(count<6){
    const add=action(count?"Tambah foto":"Pilih atau tarik foto","ImagePlus",()=>$("batch").click(),"add-tile");
    add.disabled=adding;add.append(el("small","","JPG, PNG, WebP · Maks. 20 MB per foto"));
    dropTarget(add,active=>add.classList.toggle("over",active),addEntries);grid.append(add);
  }
  if(ranked){
    show($("statistics"), D.statistics(ranked.sorted).length>0);
    message("comparison",(ranked.allEqual?"Semua skor setara pada ketelitian tampilan.":ranked.tied?"Skor teratas setara pada ketelitian tampilan.":"Diurutkan dari skor model tertinggi.")+" Urutan hanya berlaku pada foto ini dan tidak menetapkan lesi normal atau ganas.");
  }
  multiButtons();
}
on("statistics",()=>{
  const stats=D.statistics(D.compareScores(entries).sorted);
  if(!stats.length)return;
  const wrap=el("div"),data=el("dl","details-data");
  wrap.append(el("p","","Z-score menyatakan jarak skor dari rata-rata semua foto dalam kelompok ini, dalam satuan simpangan baku. Persentil menunjukkan bagian foto dengan skor sama atau lebih rendah."));
  for(const item of stats){
    const row=el("div");
    row.append(el("dt","",item.label),el("dd","","Z "+item.z.toFixed(2).replace(".",",")+" · Persentil "+Math.round(item.pct)));
    data.append(row);
  }
  wrap.append(data,el("p","","Hanya statistik deskriptif pada sampel kecil. Persentil bukan persentase risiko pasien."));
  openBox("Statistik perbandingan",wrap);
});
on("useInGroup",async()=>{
  if(!single||!result)return;
  page("multi");
  if(adding){message("multiMsg","Tunggu sampai foto lain selesai dimuat.");return;}
  if(entries.some(other=>other.key===single.key)){
    message("multiMsg","Foto ini sudah ada. Jika perlu, atur bingkainya di daftar perbandingan.");
    return;
  }
  if(entries.length>=6){message("multiMsg","Daftar penuh. Hapus satu foto sebelum menambah foto pemeriksaan.");return;}
  await addEntries([single.file],{state:{...single.state},location:$("site").value});
});
async function addEntries(files,fromExam=null){
  if(adding)return;
  clearRanks();const token=multiRevision;
  adding=true;renderGallery();
  const errors=[];
  for(const file of files){
    if(entries.length===6){errors.push("Batas enam foto tercapai. Foto berikutnya tidak dimasukkan.");break;}
    try{
      const entry=await readPhoto(file);
      if(multiRevision!==token){release(entry);return;}
      if(entries.some(old=>old.key===entry.key)){release(entry);errors.push("Foto duplikat dilewati.");continue;}
      if(fromExam)entry.state=fromExam.state;
      entry.label="Lesi "+nextLabel++;entry.location=fromExam?.location||"";entry.check=D.review(entry.image,entry.state).quality;entries.push(entry);
    }catch(err){if(multiRevision!==token)return;errors.push(err.message);}
  }
  if(token!==multiRevision)return;
  adding=false;renderGallery();message("multiMsg",[...new Set(errors)].join(" "));
  show($("multiHelp"),Boolean(fromExam&&!errors.length&&entries.length===1));
}
input("batch",addEntries);
$("sameCase").onchange=multiButtons;
on("compareBtn",async()=>{
  if($("compareBtn").disabled)return;
  const token=multiRevision,snapshot=[...entries],model=runtime;
  comparing=true;multiButtons();message("multiMsg");
  try{
    const scores=[],seen=new Set();
    for(const [idx,entry] of snapshot.entries()){
      const crop=D.square(entry.image,entry.state),signature=crop.toDataURL();
      if(seen.has(signature))throw new Error("Ada bingkai yang sama. Periksa kembali foto dan posisi lesi.");
      seen.add(signature);
      $("compareBtn").querySelector("span").textContent="Menganalisis "+(idx+1)+" / "+snapshot.length;
      const res=await D.infer(crop,model);
      if(token!==multiRevision)return;
      scores.push(res.score);
    }
    snapshot.forEach((entry,i)=>{entry.score=scores[i];});renderGallery();
  }catch(e){
    if(token===multiRevision){
      clearRanks();renderGallery();
      message("multiMsg",e.message.startsWith("Ada bingkai")?e.message:"Perbandingan gagal. Periksa foto dan coba kembali.");
    }
  }finally{
    if(token===multiRevision){comparing=false;multiButtons();}
  }
});
function clearGallery(){
  clearRanks();entries.forEach(release);entries=[];nextLabel=1;renderGallery();
}
on("clearMulti",()=>ask("Kosongkan perbandingan?","Semua foto dan lokasi pada tab ini akan dihapus dari sesi.","Kosongkan",clearGallery));
function validateDates(){
  const both=dates[0]&&dates[1];
  message("timeMsg",both&&dates[0]>=dates[1]?"Tanggal foto awal harus lebih dulu dari foto lanjutan.":"");
}
function renderDates(){
  const grid=$("timeGrid");grid.replaceChildren();show($("clearTime"),past.some(Boolean)||dates.some(Boolean));
  ["Foto awal","Foto lanjutan"].forEach((title,i)=>{
    const entry=past[i],item=el("article","item"),head=el("div","card-head");
    const choose=()=>{timeIndex=i;$("timeFile").click();};
    head.append(el("h3","",title));
    if(entry)head.append(action("Ganti foto","ImagePlus",choose,"text"),smallAction("Hapus "+title,"Trash2",()=>{
      timeRevision[i]++;release(entry);past[i]=null;dates[i]="";renderDates();validateDates();
    }));
    const add=entry?photoButton(entry,false,title):action("Pilih "+title.toLowerCase(),"ImagePlus",choose,"add-tile");
    dropTarget(add,active=>add.classList.toggle("over",active),files=>loadDated(files,i));
    const label=el("label","","Tanggal foto"),date=el("input");
    date.type="date";date.value=dates[i];date.setAttribute("aria-label","Tanggal "+title.toLowerCase());
    date.onchange=()=>{dates[i]=date.value;validateDates();show($("clearTime"),past.some(Boolean)||dates.some(Boolean));};
    label.append(date);item.append(head,add,label);grid.append(item);
  });
}
async function loadDated(files,i){
  if(files.length!==1){message("timeMsg","Gunakan satu foto per tanggal.");return;}
  const token=++timeRevision[i];
  try{
    const entry=await readPhoto(files[0]);
    if(token!==timeRevision[i]){release(entry);return;}
    if(entry.key===past[1-i]?.key){release(entry);message("timeMsg","Foto sama dengan pembanding. Gunakan foto dari waktu berbeda.");return;}
    if(past[i])dates[i]="";
    release(past[i]);past[i]=entry;renderDates();validateDates();
  }catch(err){if(token===timeRevision[i])message("timeMsg",err.message);}
}
input("timeFile",files=>loadDated(files,timeIndex));
function clearDates(){
  timeRevision=timeRevision.map(x=>x+1);past.forEach(release);past=[null,null];dates=["",""];message("timeMsg");renderDates();
}
on("clearTime",()=>ask("Kosongkan foto dan tanggal?","Kedua foto dan tanggal akan dihapus dari sesi.","Kosongkan",clearDates));
function newCase(){
  cancelAnimationFrame(qualityFrame);loadingFile=false;
  invalidate();showSingle(null);$("notes").reset();clearGallery();clearDates();stampSession();page("single");
}
on("newCase",()=>{
  if(single||loadingFile||pending||entries.length||adding||past.some(Boolean)||dates.some(Boolean)||hasNotes()){
    ask("Mulai pemeriksaan baru?","Foto, hasil, tanggal, dan catatan di semua tab akan dihapus dari sesi ini. Laporan yang sudah diunduh tetap ada.","Mulai baru",newCase);
  }else newCase();
});
stampSession();renderGallery();renderDates();updateButtons();

if(location.protocol!=="file:" && "serviceWorker" in navigator){
  navigator.serviceWorker.register("./sw.js").catch(()=>{});
}
boot();
})();
