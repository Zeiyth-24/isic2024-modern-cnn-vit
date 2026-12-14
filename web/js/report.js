(() => {
"use strict";
// Render both exports from the same immutable crop and the current form values.
// A local, one-page image PDF keeps accents and line breaks in the clinician's notes.
function drawReport(data) {
  const out=document.createElement("canvas"); out.width=1240; out.height=1754;
  const g=out.getContext("2d");
  const ink="#192e37", muted="#48616b", accent="#086962";
  g.fillStyle="#ffffff";g.fillRect(0,0,1240,1754);
  function write(text,x,y,size=26,color=ink,bold=false) {
    g.fillStyle=color; g.font=(bold?"600 ":"400 ")+size+"px Arial, sans-serif";
    g.fillText(text,x,y);
  }
  function line(y) {g.fillStyle="#d8e3e7";g.fillRect(80,y,1080,2);}
  function wrap(text) {
    const paragraphs=text.trim().split(/\r?\n/);
    const lines=[];
    for(const par of paragraphs) {
      let current="";
      for (const char of par) {
        const next=current+char;
        if (g.measureText(next).width>1070) {
          const gap=current.lastIndexOf(" ");
          if(gap>0){lines.push(current.slice(0,gap));current=current.slice(gap+1)+char;}
          else {lines.push(current);current=char;}
        } else current=next;
      }
      lines.push(current);
    }
    return lines;
  }
  write("DermaTriage",80,100,42,accent,true);
  write("ISIC 2024    /    RISET",907,96,23,muted,true);line(137);
  write("Ringkasan pemeriksaan lesi",80,215,49,ink,true);
  write(data.id+"    ·    "+data.date,80,269,26,muted);
  g.fillStyle="#eef5f5";g.fillRect(80,319,1080,480);
  g.drawImage(data.crop,110,349,420,420);
  write("Bingkai foto  ·  224 × 224 piksel",111,844,23,muted);
  write(data.score==null?"Mode tinjauan visual":"Skor model  /  0–1",585,408,29,accent,true);
  write(data.score==null?"Tanpa skor":window.Derma.scoreText(data.score),583,500,63,ink,true);
  write(data.score==null?"Tidak ada prediksi jaringan saraf.":"Skor riset dari citra tunggal.",585,566,26,muted);
  if(data.score!=null){
    write("Angka ini tidak menunjukkan",585,619,26,muted);
    write("probabilitas kanker individu.",585,654,26,muted);
  } else {
    write("Dokumentasi foto dan catatan",585,619,26,muted);
    write("tanpa penilaian risiko.",585,654,26,muted);
  }
  write(data.model,585,737,22,muted);
  line(895);
  [["Usia", data.age?data.age+" tahun":"—",80],["Lokasi tubuh",data.site||"—",369],["Diameter",data.diameter?data.diameter+" mm":"—",875]]
    .forEach(([k,v,x])=>{write(k,x,960,24,muted);write(v,x,1010,30,ink,true);});
  line(1066); write("Catatan dokter",80,1130,30,ink,true);
  let size=28,lines;
  do {
    g.font="400 "+size+"px Arial, sans-serif";
    lines=wrap(data.note||"Tidak ada catatan.");
    if(lines.length*size*1.36<=345)break;
    size--;
  }while(size>=21);
  if(size<21)throw new Error("Catatan terlalu banyak baris. Gabungkan baris yang pendek sebelum mengunduh.");
  lines.forEach((s,i)=>write(s,80,1188+i*size*1.36,size));
  line(1555); write("Prototipe riset. Tidak untuk diagnosis atau keputusan klinis.",80,1618,27,ink,true);
  write("Catatan dan data pemeriksaan tidak digunakan sebagai masukan model.",80,1668,23,muted);
  return out;
}
function pdfBytes(canvas) {
  const jpeg=Uint8Array.from(atob(canvas.toDataURL("image/jpeg",.95).split(",")[1]),s=>s.charCodeAt(0));
  const encoder=new TextEncoder(),pieces=[],offsets=[0];let length=0;
  function append(chunk){
    const part=typeof chunk==="string"?encoder.encode(chunk):chunk;
    pieces.push(part);length+=part.length;
  }
  function obj(number,body){offsets.push(length);append(number+" 0 obj\n"+body+"\nendobj\n");}
  append("%PDF-1.4\n%âãÏÓ\n");
  obj(1,"<< /Type /Catalog /Pages 2 0 R >>");
  obj(2,"<< /Type /Pages /Count 1 /Kids [3 0 R] >>");
  obj(3,"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Resources << /XObject << /Photo 4 0 R >> >> /Contents 5 0 R >>");
  offsets.push(length);
  append("4 0 obj\n<< /Type /XObject /Subtype /Image /Width "+canvas.width+" /Height "+canvas.height+" /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length "+jpeg.length+" >>\nstream\n");
  append(jpeg);append("\nendstream\nendobj\n");
  const command="q 595.28 0 0 841.89 0 0 cm /Photo Do Q\n";
  obj(5,"<< /Length "+command.length+" >>\nstream\n"+command+"endstream");
  const xref=length;
  append("xref\n0 6\n0000000000 65535 f \n");
  offsets.slice(1).forEach(off=>append(String(off).padStart(10,"0")+" 00000 n \n"));
  append("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"+xref+"\n%%EOF\n");
  return new Blob(pieces,{type:"application/pdf"});
}
function saveReport(data,format) {
  const canvas=drawReport(data),link=document.createElement("a");
  link.download="DermaTriage-"+data.id+"."+format;
  link.href=format==="pdf"?URL.createObjectURL(pdfBytes(canvas)):canvas.toDataURL("image/png");
  document.body.append(link);link.click();link.remove();
  if(format==="pdf")setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}
Object.assign(window.Derma,{saveReport,drawReport,pdfBytes});
})();
