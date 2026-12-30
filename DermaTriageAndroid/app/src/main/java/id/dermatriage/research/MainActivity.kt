package id.dermatriage.research

import ai.onnxruntime.*
import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.content.res.ColorStateList
import android.net.Uri
import android.os.Bundle
import android.view.*
import android.widget.*
import org.json.JSONObject
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import java.util.Locale
import kotlin.math.*

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var env: OrtEnvironment
    private lateinit var meta: JSONObject
    private var session: OrtSession? = null
    private data class Photo(val image: Bitmap, val score: Double, var area: String = "",
                             var diagnosis: String = "", val sourceLabel: String = "", val notes:Observations=Observations())
    private var photos = arrayOfNulls<Photo>(2)
    private var sample = true
    private var page = 0
    private var busy = true
    private var error = ""
    private var ready = false
    private var target = -1
    private var zoom = 1f
    private var panX = 0f
    private var panY = 0f
    private val ink = 0xff142f3b.toInt()
    private val grey = 0xff506a76.toInt()
    private val sea = 0xff006c62.toInt()
    private val mint = 0xffddf4ee.toInt()
    private val paper = 0xfff3f7f8.toInt()
    private val line = 0xffdce6e9.toInt()
    private val white = Color.WHITE
    private fun dp(n:Int)=(resources.displayMetrics.density*n).roundToInt()
    private fun box(color:Int,r:Int=14,border:Int=0)=GradientDrawable().apply {
        setColor(color)
        cornerRadius=dp(r).toFloat()
        if(border!=0) setStroke(dp(1),border)
    }
    private fun View.pad(x:Int,y:Int=x)=setPadding(dp(x),dp(y),dp(x),dp(y))
    private fun View.action(f:()->Unit) {
        isFocusable=true
        foreground=RippleDrawable(ColorStateList.valueOf(0x22107877),null,box(white,10))
        setOnClickListener { f() }
    }
    private fun stack(horizontal:Boolean=false)=LinearLayout(this).apply {
        orientation=if(horizontal) LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
        gravity=Gravity.CENTER_VERTICAL
    }
    private fun <T:View> LinearLayout.put(v:T,w:Int=-1,h:Int=-2,top:Int=0,left:Int=0,weight:Float=0f):T {
        addView(v,LinearLayout.LayoutParams(if(w>0) dp(w) else w,if(h>0) dp(h) else h,weight).apply {
            topMargin=dp(top); leftMargin=dp(left)
        })
        return v
    }
    private fun txt(s:String,size:Int=12,c:Int=ink,b:Boolean=false)=TextView(this).apply {
        text=s
        textSize=size.toFloat()
        setTextColor(c)
        typeface=Typeface.create(if(b) "sans-serif-medium" else "sans-serif",Typeface.NORMAL)
        includeFontPadding=false
        gravity=Gravity.CENTER_VERTICAL
        setLineSpacing(0f,1.08f)
    }
    private fun compactDialog(title:String?=null)=AlertDialog.Builder(this).apply {
        if(title!=null) setCustomTitle(txt(title,16,ink,true).apply {
            setPadding(dp(20),dp(18),dp(20),dp(4))
            isAccessibilityHeading=true
        })
    }
    private fun AlertDialog.showCompact(){
        show()
        findViewById<TextView>(android.R.id.message)?.textSize=13f
        getButton(AlertDialog.BUTTON_POSITIVE)?.textSize=13f
        getButton(AlertDialog.BUTTON_NEGATIVE)?.textSize=13f
    }
    private fun tag(s:String,bg:Int=mint,c:Int=sea)=txt(s,12,c,true).apply {
        background=box(bg,18); pad(10,5)
    }
    private fun icon(kind:String,color:Int=sea)=object:View(this) {
        override fun onDraw(canvas:Canvas) {
            val p=Paint(Paint.ANTI_ALIAS_FLAG).apply {
                this.color=color;style=Paint.Style.STROKE;strokeWidth=1.85f
                strokeCap=Paint.Cap.ROUND;strokeJoin=Paint.Join.ROUND
            }
            canvas.translate(paddingLeft.toFloat(),paddingTop.toFloat())
            canvas.scale((width-paddingLeft-paddingRight)/24f,(height-paddingTop-paddingBottom)/24f)
            fun l(a:Int,b:Int,c:Int,d:Int)=canvas.drawLine(a.toFloat(),b.toFloat(),c.toFloat(),d.toFloat(),p)
            fun rect(a:Int,b:Int,c:Int,d:Int,r:Float=2f)=canvas.drawRoundRect(a.toFloat(),b.toFloat(),c.toFloat(),d.toFloat(),r,r,p)
            when(kind){
                "logo" -> {
                    p.style=Paint.Style.FILL
                    for(i in 0..3){
                        p.color=if(i%2==0) sea else 0xff30ac97.toInt()
                        rect(8,0,16,11,4f);canvas.rotate(90f,12f,12f)
                    }
                    p.color=white;canvas.drawCircle(12f,12f,3.4f,p)
                }
                "photo" -> {rect(2,3,22,21,3f);canvas.drawCircle(8f,9f,2f,p)
                    l(3,18,9,13);l(9,13,12,16);l(12,16,17,11);l(17,11,22,16)}
                "focus" -> {
                    for(i in 0..3){l(3,8,3,3);l(3,3,8,3);canvas.rotate(90f,12f,12f)}
                    canvas.drawCircle(12f,12f,4f,p)
                }
                "sun" -> {
                    canvas.drawCircle(12f,12f,5f,p)
                    for(i in 0..7){l(12,2,12,4);canvas.rotate(45f,12f,12f)}
                }
                "split" -> {rect(2,4,9,20);rect(15,4,22,20)}
                "report" -> {rect(5,4,19,22);p.style=Paint.Style.FILL;rect(8,1,16,6)
                    l(9,11,15,11);l(9,15,14,15)}
                "swap" -> {l(3,8,20,8);l(16,4,20,8);l(4,16,21,16);l(4,16,8,20)}
                "zoom" -> {canvas.drawCircle(10f,10f,7f,p);l(15,15,21,21);l(7,10,13,10);l(10,7,10,13)}
                "add" -> {l(4,12,20,12);l(12,4,12,20)}
                "right" -> {l(9,6,15,12);l(15,12,9,18)}
                "edit" -> {l(4,15,16,3);l(16,3,21,8);l(21,8,9,20);l(4,15,3,21);l(3,21,9,20)}
                "close" -> {l(6,6,18,18);l(18,6,6,18)}
                "info" -> {canvas.drawCircle(12f,12f,9f,p);l(12,11,12,16);l(12,7,12,7)}
                "dot" -> {p.style=Paint.Style.FILL;canvas.drawCircle(12f,12f,7f,p)}
            }
        }
    }
    private fun button(s:String,glyph:String,solid:Boolean=true,f:()->Unit)=stack(true).apply {
        val c=if(solid) white else sea
        background=box(if(solid) sea else white,13,if(solid) 0 else line)
        minimumHeight=dp(48);gravity=Gravity.CENTER;pad(8,10)
        put(icon(glyph,c),20,20)
        put(txt(s,13,c,true),-2,left=9)
        action(f)
    }
    private fun card()=stack().apply {background=box(white,16,line);pad(12)}
    private fun score(p:Photo)=String.format(Locale.forLanguageTag("id-ID"),"%.4f",p.score)
    private fun area(i:Int)=photos[i]?.area?.ifBlank { "Foto ${"AB"[i]}" } ?: "Foto ${"AB"[i]}"
    private fun letter(i:Int)=txt("AB"[i].toString(),12,white,true).apply {
        gravity=Gravity.CENTER;background=box(if(i==0) sea else 0xff435887.toInt(),7)
    }
    private fun thumb(i:Int)=ImageView(this).apply {
        setImageBitmap(photos[i]!!.image)
        contentDescription="Foto ${"AB"[i]}, ${area(i)}"
        scaleType=ImageView.ScaleType.FIT_CENTER
        background=box(white,12);clipToOutline=true
        action { inspectImage(i) }
    }

    override fun onCreate(state:Bundle?) {
        super.onCreate(state)
        window.statusBarColor=white
        window.navigationBarColor=white
        window.decorView.systemUiVisibility=View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        if(state?.getBoolean("private")==true) {
            sample=false;page=0;target=state.getInt("target",-1)
            window.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        }
        render()
        worker.execute {
            try {
                meta=JSONObject(assets.open("model_meta.json").bufferedReader().use { it.readText() })
                threshold=meta.getJSONObject("metrics").getDouble("op_threshold_tpr80")
                check(threshold>0 && threshold<1)
                env=OrtEnvironment.getEnvironment()
                OrtSession.SessionOptions().use { options ->
                    options.setIntraOpNumThreads(2)
                    options.setInterOpNumThreads(1)
                    session=env.createSession(assets.open("isic2024_vision.onnx").use { it.readBytes() },options)
                }
                val test=IntArray(224*224) { i -> Color.rgb(3*i%251,(3*i+1)%251,(3*i+2)%251) }
                check(abs(runModel(test)+3.3842912)<0.001)
                show { ready=true; if(sample) samples() else {busy=false;render()} }
            } catch(e:Throwable) {
                show {busy=false;error="Model lokal gagal dimuat. Tutup dan buka lagi aplikasi.";render()}
            }
        }
    }
    override fun onSaveInstanceState(out:Bundle) {
        super.onSaveInstanceState(out)
        out.putBoolean("private",!sample); out.putInt("target",target)
    }
    private fun show(f:()->Unit)=runOnUiThread {if(!isDestroyed && !isFinishing) f()}
    private fun runModel(pixels:IntArray):Double {
        val n=224*224
        val tensor=FloatArray(3*n)
        for (c in 0..2) {
            val mean=meta.getJSONArray("mean").getDouble(c)
            val std=meta.getJSONArray("std").getDouble(c)
            val lut=FloatArray(256) { ((it/255.0-mean)/std).toFloat() }
            for(i in 0 until n) tensor[n*c+i]=lut[(pixels[i] ushr (16-8*c)) and 255]
        }
        OnnxTensor.createTensor(env,FloatBuffer.wrap(tensor),longArrayOf(1,3,224,224)).use { input ->
            session!!.run(mapOf("image" to input),setOf("logits")).use { output ->
                val value=(output[0] as OnnxTensor).floatBuffer.get(0).toDouble()
                check(value.isFinite())
                return value
            }
        }
    }
    private fun analyse(source:ImageDecoder.Source):Photo {
        val image=ImageDecoder.decodeBitmap(source) { decoder,info,_ ->
            val w=info.size.width
            val h=info.size.height
            require(w.toLong()*h<=50_000_000 && min(w,h)>=224 && max(w,h)<=4*min(w,h))
            val scale=896.0/min(w,h)
            if(scale<1) decoder.setTargetSize((w*scale).roundToInt(),(h*scale).roundToInt())
            decoder.allocator=ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
        }
        val side=min(image.width,image.height)
        var square=Bitmap.createBitmap(image,(image.width-side)/2,(image.height-side)/2,side,side)
        if(square!==image) image.recycle()
        val original=square
        while(square.width>224) {
            val size=max(224,square.width/2)
            val next=Bitmap.createScaledBitmap(square,size,size,true)
            if(square!==original) square.recycle()
            square=next
        }
        val pixels=IntArray(224*224)
        square.getPixels(pixels,0,224,0,0,224,224)
        if(square!==original) square.recycle()
        require(pixels.none { Color.alpha(it)!=255 })
        return Photo(original,1.0/(1.0+exp(-runModel(pixels))))
    }
    private fun samples(){
        technical=false;sample=true;showLabels=true;busy=true;photos=arrayOfNulls(2);page=0;error="";render()
        worker.execute {
            try {
                val a=analyse(ImageDecoder.createSource(assets,"sample_a.png")).copy(area="Punggung",sourceLabel="Nevus")
                val b=analyse(ImageDecoder.createSource(assets,"sample_b.png")).copy(area="Lengan bawah",sourceLabel="Karsinoma sel basal")
                show {
                    photos=arrayOf(a,b);busy=false;render()
                    android.util.Log.i("DermaTriage","PAD demo OK A="+score(a)+" B="+score(b))
                }
            } catch(e:Exception) {
                show {busy=false;page=0;error="Sampel gagal dimuat. Silakan pilih foto sendiri.";render()}
            }
        }
    }
    private fun choose(index:Int) {
        if(!ready||busy) return
        target=index
        val picker=Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type="image/*"
            putExtra(Intent.EXTRA_LOCAL_ONLY,true)
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE,index<0)
            putExtra(Intent.EXTRA_MIME_TYPES,arrayOf("image/jpeg","image/png"))
        }
        try {startActivityForResult(picker,5)} catch(e:android.content.ActivityNotFoundException){
            toast("Pemilih foto tidak tersedia.")
        }
    }
    private fun toast(s:String)=Toast.makeText(this,s,Toast.LENGTH_LONG).show()
    override fun onActivityResult(requestCode:Int,resultCode:Int,data:Intent?) {
        super.onActivityResult(requestCode,resultCode,data)
        if(requestCode!=5||resultCode!=RESULT_OK||data==null) return
        val list=data.clipData?.let { clip ->
            if(clip.itemCount>2) return toast("Pilih maksimal dua foto.")
            List(clip.itemCount){clip.getItemAt(it).uri}
        } ?: listOfNotNull(data.data)
        val dest=target
        if(list.isEmpty() || list.size>1 && dest>=0 || list.any { it.scheme!="content" })
            return toast("Pilih foto lokal yang valid.")
        window.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        val updated=if(sample||dest<0) arrayOfNulls<Photo>(2) else photos.copyOf()
        busy=true;error="";render()
        worker.execute {
            try {
                list.forEachIndexed { j,uri -> updated[if(dest<0) j else dest]=analyse(ImageDecoder.createSource(contentResolver,uri)) }
                val duplicate=updated[0]?.image?.sameAs(updated[1]?.image)==true
                show {
                    if(duplicate) error="Foto sama. Pilih dua gambar berbeda."
                    else {photos=updated;sample=false;page=0;resetZoom()}
                    busy=false;render()
                }
            } catch(e:Exception) {
                show {busy=false;error="Foto gagal dibaca. Gunakan JPG atau PNG tanpa transparansi, minimal 224 piksel per sisi dan maksimal 50 MP.";render()}
            }
        }
    }
    private fun resetZoom(){zoom=1f;panX=0f;panY=0f}
    private fun confirm(message:String,yes:String,done:()->Unit) {
        compactDialog().setMessage(message).setNegativeButton("Batal",null)
            .setPositiveButton(yes){_,_->done()}.create().showCompact()
    }
    private fun edit(i:Int){
        val p=photos[i]?:return
        if(sample) return
        val fields=stack().apply { pad(20,8) }
        fun field(title:String,value:String):EditText {
            fields.put(txt(title,12,grey,true),top=12)
            return fields.put(EditText(this).apply {
                textSize=14f;hint=title;setText(value);setSingleLine()
                filters=arrayOf(android.text.InputFilter.LengthFilter(90))
                imeOptions=android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
                importantForAutofill=View.IMPORTANT_FOR_AUTOFILL_NO
            })
        }
        val location=field("Bagian tubuh",p.area)
        val diagnosis=field("Diagnosis dokter (opsional)",p.diagnosis)
        fields.put(txt("Hanya untuk sesi ini. Hindari data identitas pasien.",12,grey),top=10)
        compactDialog("Catatan foto ${"AB"[i]}").setView(ScrollView(this).apply {addView(fields)})
            .setPositiveButton("Terapkan"){_,_->p.area=location.text.toString().trim();p.diagnosis=diagnosis.text.toString().trim();render()}
            .setNegativeButton("Batal",null).create().apply {window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE);showCompact()}
    }
    private fun inspectImage(i:Int) {
        val p=photos[i]?:return
        val content=stack().apply {pad(16)}
        val frame=FrameLayout(this)
        val v=thumb(i).apply {setOnClickListener(null);isClickable=false}
        frame.addView(v,FrameLayout.LayoutParams(-1,-1))
        content.put(frame,h=min(300,resources.configuration.screenWidthDp-84))
        var lastX=0f;var lastY=0f
        v.setOnTouchListener { _,event ->
            val lim=frame.width*(v.scaleX-1)/2
            if(event.action==MotionEvent.ACTION_MOVE){
                v.translationX=(v.translationX+event.rawX-lastX).coerceIn(-lim,lim)
                v.translationY=(v.translationY+event.rawY-lastY).coerceIn(-lim,lim)
            }
            lastX=event.rawX;lastY=event.rawY;true
        }
        content.put(txt("Geser gambar saat diperbesar.",12,grey),top=10)
        content.put(slider(0){z->
            v.scaleX=z;v.scaleY=z;v.translationX=0f;v.translationY=0f
        },h=48)
        val dialog=compactDialog("Foto ${"AB"[i]} · "+area(i)).setView(content)
            .setPositiveButton("Tutup",null).create()
        if(!sample) dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        dialog.showCompact()
    }
    private fun slider(value:Int,change:(Float)->Unit)=SeekBar(this).apply {
        max=200;progress=value;contentDescription="Perbesaran foto"
        setOnSeekBarChangeListener(object:SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s:SeekBar,p:Int,user:Boolean)=change(1+p/100f)
            override fun onStartTrackingTouch(s:SeekBar){}
            override fun onStopTrackingTouch(s:SeekBar){}
        })
    }
    private fun render(scrollPosition:Int=0){
        val root=stack().apply {setBackgroundColor(paper);fitsSystemWindows=true}
        val header=root.put(stack(true).apply {pad(18,10);setBackgroundColor(white)})
        header.put(icon("logo"),27,27)
        header.put(txt("DermaTriage",16,ink,true),0,left=9,weight=1f)
        header.put(icon("dot"),13,13)
        header.put(txt("Offline",12,sea,true),-2,left=4)
        val scroll=root.put(ScrollView(this),h=0,weight=1f)
        val body=stack().apply {pad(16,12)}
        scroll.addView(body)
        val titles=listOf("Kelola foto","Bandingkan foto","Catatan kulit",if(technical) "Hasil teknis" else "Hasil awal")
        val h=body.put(stack(true))
        h.put(txt(titles[page],18,ink,true),0,weight=1f)
        h.put(if(sample) tag("Sampel",0xffffedc8.toInt(),0xff805116.toInt()) else tag("Riset"),-2,left=4)
        if(error.isNotEmpty()) body.put(txt(error,12,0xffa13027.toInt()),top=12)
        if(busy) {
            body.put(ProgressBar(this),48,48,top=24)
            body.put(txt("Memproses di perangkat…"),top=12)
        } else if(ready) {
            when(page) {0->input(body);1->compare(body);2->notesPage(body,root,scroll);else->results(body)}
        }
        root.put(View(this).apply {setBackgroundColor(line)},h=1)
        val nav=root.put(stack(true).apply {setBackgroundColor(white);pad(6,5)})
        listOf("Foto","Bandingkan","Catatan","Hasil").forEachIndexed {i,title->
            val active=i==page
            val color=if(active) sea else grey
            val tab=nav.put(stack().apply {
                gravity=Gravity.CENTER;pad(2,4)
                if(active) background=box(mint)
                isSelected=active
                if(!busy && ready) action {error="";when(i){2->openNotes();3->goToResults();else->{page=i;render()}}}
            },0,left=2,weight=1f)
            tab.put(icon(listOf("photo","split","edit","report")[i],color),22,22)
            tab.put(txt(title,12,color,true),-2,top=3)
        }
        setContentView(root)
        if(scrollPosition>0) scroll.post {scroll.scrollTo(0,scrollPosition)}
    }
    private fun photoGuide(){
        val content=stack().apply {pad(20,10)}
        fun tip(key:String,title:String,detail:String){
            val row=content.put(stack(true).apply {gravity=Gravity.TOP},top=12)
            row.put(icon(key),22,22)
            val words=row.put(stack(),0,left=12,weight=1f)
            words.put(txt(title,14,ink,true))
            words.put(txt(detail,12,grey),top=3)
        }
        tip("focus","Pastikan foto tajam","Ketuk area kulit di layar kamera untuk mengatur fokus. Ambil ulang jika detailnya buram.")
        tip("sun","Gunakan cahaya merata","Pilih tempat terang. Hindari bayangan, pantulan lampu, dan filter yang mengubah warna kulit.")
        tip("photo","Tampilkan seluruh tepi","Letakkan satu bercak di tengah, termasuk sedikit kulit di sekitarnya. Periksa pratinjau agar tepinya tidak terpotong.")
        tip("info","Jaga privasi","Hindari wajah, nama, atau identitas lain. Foto diproses di perangkat ini.")
        compactDialog("Panduan foto").setView(ScrollView(this).apply {addView(content)})
            .setPositiveButton("Mengerti",null).create().apply {
                if(!sample) window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
                showCompact()
            }
    }
    private fun input(body:LinearLayout){
        val guide=body.put(stack().apply {background=box(mint,14);pad(12,9)},top=9)
        val head=guide.put(stack(true))
        head.put(txt("Sebelum memilih foto",13,ink,true),0,weight=1f)
        head.put(txt("Panduan foto",12,sea,true),-2)
        head.put(icon("right"),16,16,left=3)
        guide.action {photoGuide()}
        fun hint(key:String,copy:String){
            val row=guide.put(stack(true),top=6)
            row.put(icon(key),18,18)
            row.put(txt(copy,12,ink),0,left=9,weight=1f)
        }
        hint("focus","Fokus tajam, tidak buram")
        hint("sun","Terang, tanpa bayangan atau pantulan")
        hint("photo","Seluruh bercak terlihat di tengah foto")
        if(sample||photos.all {it==null}) body.put(button("Pilih 1–2 foto dari galeri","photo"){choose(-1)},top=10)
        if(sample){
            body.put(txt("JPG atau PNG · Foto diproses di perangkat.",12,grey).apply {gravity=Gravity.CENTER},top=6)
            body.put(txt("Coba dengan dua foto sampel",14,ink,true),top=14)
            val row=body.put(stack(true).apply {gravity=Gravity.TOP},top=7)
            photos.forEachIndexed { i,photo ->
                if(photo!=null){
                    val tile=row.put(stack().apply {background=box(white,12,line);pad(8)},0,left=if(i==0) 0 else 8,weight=1f)
                    tile.put(thumb(i),h=78)
                    val caption=tile.put(stack(true),top=6)
                    caption.put(letter(i),20,20)
                    caption.put(txt(area(i),12,ink,true),0,left=6,weight=1f)
                }
            }
            val actions=body.put(stack(true),top=10)
            actions.put(button("Bandingkan","split",false){page=1;render()},0,weight=1f)
            actions.put(button("Lanjut","right"){goToResults()},0,left=8,weight=1f)
            body.put(txt("Hasil bisa kurang akurat. Tetap periksakan diri ke dokter.",12,sea,true),top=9)
            credit(body)
            return
        }
        photos.forEachIndexed { i,p ->
            if(p==null){
                if(photos.any {it!=null}) body.put(button("Tambah foto ${"AB"[i]}","add",false){choose(i)},top=10)
            } else {
                val card=body.put(card(),top=10)
                val row=card.put(stack(true))
                row.put(thumb(i),72,72)
                val info=row.put(stack(),0,left=12,weight=1f)
                info.put(txt("FOTO ${"AB"[i]}",12,sea,true))
                info.put(txt(p.area.ifBlank {"Isi bagian tubuh"},14,ink,true),top=4)
                info.put(txt("Edit catatan",12,grey),top=3)
                if(!sample){
                    info.action {edit(i)}
                    row.put(icon("edit").apply {pad(12);contentDescription="Edit foto ${"AB"[i]}";action{edit(i)}},46,48)
                    val bar=card.put(stack(true),top=4)
                    bar.put(txt("Ganti foto",12,sea,true).apply {gravity=Gravity.CENTER;action {
                        confirm("Ganti foto beserta catatannya?","Pilih foto"){choose(i)}
                    }},0,48,weight=1f)
                    bar.put(txt("Hapus",12,0xffaa4432.toInt(),true).apply {gravity=Gravity.CENTER;action {
                        confirm("Hapus foto ${"AB"[i]} dan catatannya dari sesi?","Hapus"){photos[i]=null;resetZoom();render()}
                    }},0,48,weight=1f)
                }
            }
        }
        if(photos.all {it!=null}) body.put(button("Bandingkan foto","split",!sample){page=1;render()},top=12)
        if(!sample && photos.any {it!=null}) {
            body.put(button("Lanjut","right",false){goToResults()},top=10)
            body.put(button("Akhiri sesi","close",false){
                confirm("Semua foto dan catatan sesi akan dilepas dari memori. Berkas asli tetap ada.","Akhiri"){
                    technical=false;photos=arrayOfNulls(2);resetZoom();error="";render()
                }
            },top=10)
        }
        if(!sample && photos.all {it==null}) body.put(button("Buka sampel","photo",false){resetZoom();samples()},top=10)
        body.put(txt("Foto dan catatan hanya tersedia selama sesi ini.",12,grey),top=10)
        body.put(txt("Hasil bisa kurang akurat. Tetap periksakan diri ke dokter.",12,sea,true),top=8)
    }
    private fun credit(body:LinearLayout){
        body.put(txt("PAD-UFES-20 · Pacheco dkk. · CC BY 4.0",12,grey),top=6)
    }
    private fun compare(body:LinearLayout){
        if(photos.any {it==null}){
            body.put(txt("Tambahkan dua foto untuk membandingkan. Satu foto sudah cukup untuk melihat hasil.",13,grey),top=12)
            body.put(button("Kelola foto","photo"){page=0;render()},top=14)
            return
        }
        body.put(txt(if(sample) "Dua kasus berbeda. Ketuk foto untuk detail." else "Ketuk foto untuk melihat detail.",12,grey),top=6)
        val row=body.put(stack(true).apply {gravity=Gravity.TOP},top=12)
        val images=ArrayList<ImageView>()
        val side=(min(resources.configuration.screenWidthDp,540)-44)/2
        fun sync(){
            for(v in images){
                v.scaleX=zoom;v.scaleY=zoom
                v.translationX=panX*v.width;v.translationY=panY*v.height
            }
        }
        for(i in 0..1){
            val col=row.put(stack(),0,left=if(i==1) 12 else 0,weight=1f)
            val head=col.put(stack(true))
            head.put(letter(i),24,24)
            head.put(txt(area(i),12,ink,true).apply {maxLines=1;ellipsize=android.text.TextUtils.TruncateAt.END},0,left=7,weight=1f)
            val frame=col.put(FrameLayout(this).apply {
                background=box(white,14);clipToOutline=true
            },h=side,top=8)
            frame.addOnLayoutChangeListener { v,l,_,r,_,_,_,_,_ ->
                if(r-l>0 && v.height!=r-l) v.layoutParams=v.layoutParams.apply {height=r-l}
            }
            val view=thumb(i)
            frame.addView(view,FrameLayout.LayoutParams(-1,-1))
            images.add(view)
            var x=0f;var y=0f;var moved=false
            view.setOnTouchListener { v,event ->
                if(zoom==1f) return@setOnTouchListener false
                when(event.action){
                    MotionEvent.ACTION_DOWN->{x=event.rawX;y=event.rawY;moved=false;v.parent.requestDisallowInterceptTouchEvent(true)}
                    MotionEvent.ACTION_MOVE->{
                        val lim=(zoom-1)/2
                        val dx=event.rawX-x;val dy=event.rawY-y
                        if(abs(dx)+abs(dy)>2) moved=true
                        panX=(panX+dx/v.width).coerceIn(-lim,lim)
                        panY=(panY+dy/v.height).coerceIn(-lim,lim)
                        x=event.rawX;y=event.rawY;sync()
                    }
                    MotionEvent.ACTION_UP->if(!moved) v.performClick()
                }
                true
            }
        }
        row.post {sync()}
        val tools=body.put(stack(true).apply {background=box(white,12,line);pad(12,3)},top=12)
        tools.put(icon("zoom"),20,20)
        val amount=txt("",12,sea,true)
        fun update(z:Float) {
            zoom=z
            val lim=(z-1)/2
            panX=panX.coerceIn(-lim,lim);panY=panY.coerceIn(-lim,lim)
            amount.text=String.format(Locale.forLanguageTag("id-ID"),"%.1f×",zoom)
            sync()
        }
        tools.put(slider(((zoom-1)*100).roundToInt()){update(it)},0,44,weight=1f)
        tools.put(amount,-2)
        update(zoom)
        val change=body.put(stack(true),top=2)
        change.put(txt("Zoom bersama",12,grey),0,weight=1f)
        change.put(txt("Atur ulang",12,sea,true).apply {action {resetZoom();render()};pad(5,0)},-2,48)
        change.put(icon("swap").apply {
            pad(12);contentDescription="Tukar foto A dan B beserta catatan"
            action {photos.reverse();render()}
        },48,48,left=5)
        body.put(button("Lanjut","right"){goToResults()},top=2)
        body.put(txt("Zoom tidak menunjukkan ukuran sebenarnya.",12,grey),top=10)
        if(sample) credit(body)
    }
    private var selectedPhoto=0
    private fun openNotes(index:Int=photos.indexOfFirst { it!=null && !it.notes.reviewed }){
        selectedPhoto=if(index in photos.indices && photos[index]!=null) index else photos.indexOfFirst {it!=null}
        page=2
        render()
    }
    private fun goToResults(){
        if(photos.any {it!=null && !it.notes.reviewed}) openNotes()
        else {page=3;render()}
    }
    private fun noteDialog(dialog:AlertDialog){
        if(!sample) dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        dialog.showCompact()
    }
    private fun dayEntry(notes:Observations,day:java.time.LocalDate,refresh:()->Unit){
        val field=EditText(this).apply {
            textSize=14f
            hint="Contoh: tepi makin lebar, diameter 4 mm"
            setText(notes.history[day].orEmpty())
            filters=arrayOf(android.text.InputFilter.LengthFilter(240))
            maxLines=5
            importantForAutofill=View.IMPORTANT_FOR_AUTOFILL_NO
            imeOptions=android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
            inputType=android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE or android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        }
        val section=stack().apply {pad(20,8)}
        section.put(txt("Catat ukuran atau perubahan tanpa nama pasien. Hanya untuk sesi ini.",12,grey))
        section.put(field,top=6)
        val builder=compactDialog(day.format(Observations.dateFormat)).setView(section)
            .setPositiveButton("Simpan"){_,_->
                val value=field.text.toString().trim()
                if(value.isNotEmpty()){notes.history[day]=value;refresh()}
            }.setNegativeButton("Batal",null)
        if(day in notes.history) builder.setNeutralButton("Hapus"){_,_-> notes.history.remove(day);refresh()}
        noteDialog(builder.create())
    }
    private fun notesPage(body:LinearLayout,root:LinearLayout,scroll:ScrollView){
        if(photos.all {it==null}){
            body.put(button("Pilih foto","photo"){page=0;render()},top=12)
            return
        }
        val p=photos.getOrNull(selectedPhoto)?:return openNotes()
        val notes=p.notes
        body.put(txt("Opsional · Isi yang Anda ketahui untuk dibahas dengan dokter. Model hanya membaca foto.",12,grey),top=6)
        val tabs=body.put(stack(true),top=10)
        photos.forEachIndexed { i,x ->
            if(x==null) return@forEachIndexed
            val current=i==selectedPhoto
            val tile=tabs.put(stack(true).apply {
                background=box(if(current) mint else white,12,if(current) sea else line)
                pad(7);isSelected=current
                action {openNotes(i)}
            },0,left=if(i==1 && photos[0]!=null) 8 else 0,weight=1f)
            tile.put(thumb(i).apply {isClickable=false;isFocusable=false},40,40)
            val name=tile.put(stack(),0,left=7,weight=1f)
            name.put(txt("Foto "+ "AB"[i],12,sea,true))
            name.put(txt(area(i),12,ink).apply {maxLines=1;ellipsize=android.text.TextUtils.TruncateAt.END},top=2)
        }
        fun refresh(){
            val old=scroll.scrollY
            render(old)
        }
        val jump=body.put(stack(true))
        jump.put(txt("Riwayat perubahan ↓",12,sea,true).apply {action {scroll.fullScroll(View.FOCUS_DOWN)}},0,40,weight=1f)
        jump.put(txt("Perbesar foto",12,sea,true).apply {action {inspectImage(selectedPhoto)}},-2,40)
        val head=body.put(stack(true),top=2)
        head.put(txt("Ciri bercak · Foto "+ "AB"[selectedPhoto],14,ink,true),0,weight=1f)
        head.put(txt("Isi seperlunya",12,grey),-2)
        val panel=body.put(stack().apply {background=box(white,14,line);pad(12,2)},top=6)
        features.forEachIndexed { n,f ->
            if(n>0) panel.put(View(this).apply {setBackgroundColor(line)},h=1)
            val row=panel.put(stack(true).apply {minimumHeight=dp(48);pad(0,5)})
            row.put(txt(f.title,13,ink,true),0,weight=0.43f)
            row.put(txt(notes.answers[f]?:"Pilih",12,if(f in notes.answers) sea else grey).apply {gravity=Gravity.END},0,weight=0.57f)
            row.put(icon("right"),15,15,left=6)
            row.action {
                val opts=f.choices+listOf("Tidak yakin","Kosongkan")
                val choices=stack().apply {pad(16,6)}
                val dialog=compactDialog(f.prompt).setView(ScrollView(this).apply {addView(choices)})
                    .setNegativeButton("Batal",null).create()
                opts.forEach {option ->
                    choices.put(RadioButton(this).apply {
                        text=option;textSize=14f;setTextColor(ink);minimumHeight=dp(48)
                        isChecked=notes.answers[f]==option
                        setOnClickListener {
                            if(option=="Kosongkan") notes.answers.remove(f) else notes.answers[f]=option
                            dialog.dismiss();refresh()
                        }
                    })
                }
                noteDialog(dialog)
            }
        }
        body.put(txt("Perubahan dari waktu ke waktu",14,ink,true),top=14)
        body.put(txt("Masukkan tanggal pengamatan dan perubahan yang diingat. Catatan hilang saat sesi berakhir.",12,grey),top=4)
        notes.history.forEach { (date,value) ->
            val item=body.put(card(),top=6)
            item.put(txt(date.format(Observations.dateFormat)+"   ·   Edit",12,sea,true))
            item.put(txt(value,13,ink),top=4)
            item.action {dayEntry(notes,date,::refresh)}
        }
        body.put(button("Tambah tanggal dan catatan","add",false){
            val now=java.time.LocalDate.now()
            val picker=android.app.DatePickerDialog(this,{_,year,month,day->
                dayEntry(notes,java.time.LocalDate.of(year,month+1,day),::refresh)
            },now.year,now.monthValue-1,now.dayOfMonth)
            picker.datePicker.maxDate=System.currentTimeMillis()
            if(!sample) picker.window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
            picker.show()
        },top=8)
        val footer=root.put(stack().apply {setBackgroundColor(white);pad(16,6)})
        val filled=photos.any {it?.notes?.filled()==true}
        footer.put(button(if(filled) "Lihat hasil dan catatan" else "Lewati dan lihat hasil","report"){
            photos.forEach {it?.notes?.reviewed=true}
            goToResults()
        })
    }
    private val disclaimer="Hasil ini bisa kurang akurat dan bukan diagnosis. Temui dokter untuk pemeriksaan dan rujukan ke spesialis bila perlu."
    private var technical=false
    private var showLabels=true
    private var threshold=Double.NaN

    private fun results(body:LinearLayout){
        if(photos.all {it==null}){
            body.put(button("Pilih foto","photo"){choose(-1)},top=14)
            return
        }
        val notice=body.put(stack(true).apply {background=box(0xffe2efef.toInt());pad(10)},top=9)
        notice.put(icon("info"),20,20)
        notice.put(txt(disclaimer,12,ink,true),0,left=9,weight=1f)
        if(sample){
            val toggle=Switch(this).apply {
                text="Lihat hasil biopsi sampel"
                setTextColor(ink);textSize=13f
                isChecked=showLabels
                setOnCheckedChangeListener { _,value -> showLabels=value;render() }
            }
            body.put(toggle,h=46)
        } else body.put(txt("Ketuk pensil untuk mencatat diagnosis dokter.",12,grey),top=7)
        photos.forEachIndexed { i,p ->
            if(p==null) return@forEachIndexed
            val signal=p.score>=threshold
            val reference=if(sample) {
                if(showLabels) p.sourceLabel else ""
            } else p.diagnosis
            val card=body.put(card().apply {pad(12,8)},top=6)
            val row=card.put(stack(true))
            row.put(thumb(i),66,66)
            val data=row.put(stack(),0,left=12,weight=1f)
            val title=data.put(stack(true))
            title.put(letter(i),22,22)
            title.put(txt(area(i),12,grey,true),0,left=7,weight=1f)
            val falseAlarm=sample && reference=="Nevus" && signal
            val uncertain=!technical && (!signal || falseAlarm || !sample || reference.isBlank())
            val headline=when {
                technical -> if(signal) "Ambang riset tercapai" else "Di bawah ambang riset"
                uncertain -> "Diagnosis tidak dapat ditentukan dari foto ini."
                else -> "Dugaan kanker kulit"
            }
            val note=when {
                uncertain && signal && !falseAlarm -> "Ada tanda yang perlu diperiksa dokter."
                uncertain -> null
                falseAlarm -> "Positif palsu"
                !signal -> "Hasil ini belum bisa menyingkirkan kanker."
                reference.isBlank() -> "Jenis belum diketahui."
                else -> "Dugaan ini perlu diperiksa dokter."
            }
            data.put(txt(headline,14,if(signal && !uncertain) 0xff894609.toInt() else ink,true),top=5)
            if(note!=null) data.put(txt(note,12,grey),top=3)
            card.put(View(this).apply {setBackgroundColor(line)},h=1,top=6)
            val strip=card.put(stack(true),top=5)
            if(reference.isNotBlank()){
                strip.put(txt(if(sample) "Biopsi" else "Dokter",12,grey),-2)
                val label=if(sample && !technical) when(reference){
                    "Nevus" -> "Tahi lalat jinak"
                    "Karsinoma sel basal" -> "Kanker kulit (karsinoma sel basal)"
                    else -> reference
                } else reference
                strip.put(txt(label,12,ink,true).apply {gravity=Gravity.END},0,left=8,weight=1f)
            } else {
                strip.put(txt(if(sample) "Hasil biopsi disembunyikan" else "Isi diagnosis dokter",12,grey),0,weight=1f)
                if(sample) strip.put(txt("Simulasi",12,sea,true),-2)
            }
            if(!sample) {
                strip.minimumHeight=dp(46)
                strip.put(icon("edit").apply {pad(9)},38,38,left=4)
                strip.action {edit(i)}
            }
            if(p.notes.filled()){
                card.put(View(this).apply {setBackgroundColor(line)},h=1,top=8)
                card.put(txt(if(sample) "Catatan simulasi · Edit" else "Catatan pengguna · Edit",12,sea,true).apply {
                    action {openNotes(i)}
                },h=38)
                card.put(txt(p.notes.summary(),13,ink))
                card.put(txt("Catatan untuk dokter. Tidak mengubah hasil model.",12,grey),top=5)
            }
        }
        if(!technical && !sample) body.put(button("Periksa atau ganti foto","photo",false){page=0;render()},top=8)
        body.put(Switch(this).apply {
            text="Mode teknis"
            setTextColor(ink);textSize=13f
            isChecked=technical
            setOnCheckedChangeListener { _,value -> technical=value;render() }
        },h=48)
        if(!sample) body.put(txt("Catatan tidak disimpan setelah sesi berakhir.",12,grey),top=8)
        if(!technical) return
        val details=body.put(stack(true).apply {minimumHeight=dp(48)})
        details.put(txt("Detail skor riset",12,sea,true),0,weight=1f)
        details.put(icon("right"),18,18)
        details.action {
            val values=photos.mapIndexedNotNull { j,x -> x?.let { "Foto ${"AB"[j]}    "+score(it) } }.joinToString("\n")
            val cut=String.format(Locale.forLanguageTag("id-ID"),"%.5f",threshold)
            val dialog=compactDialog("Skor mentah model")
                .setMessage(values+"\n\nAmbang riset ISIC    "+cut+
                    "\n\nSkor yang mencapai ambang ditandai sebagai dugaan. Angka ini belum dikalibrasi sebagai persentase risiko pasien. Hasil di bawah ambang tidak menyingkirkan kanker. Jangan gunakan skor ini sebagai dasar tunggal keputusan klinis.\n\n"+disclaimer)
                .setPositiveButton("Tutup",null).create()
            if(!sample) dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
            dialog.showCompact()
        }
        details.post { (body.parent as? ScrollView)?.fullScroll(View.FOCUS_DOWN) }
    }
    override fun onConfigurationChanged(config:android.content.res.Configuration){
        super.onConfigurationChanged(config)
        render()
    }
    override fun onBackPressed(){
        if(page!=0 && !busy) {page=0;render()}
        else if(!sample && photos.any {it!=null}) confirm("Keluar dan hapus sesi ini?","Keluar"){finish()}
        else finish()
    }
    override fun onDestroy(){
        worker.execute {session?.close()}
        worker.shutdown()
        super.onDestroy()
    }
}
