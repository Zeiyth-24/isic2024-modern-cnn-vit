package id.dermatriage.research

import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale

internal data class Feature(val title:String, val prompt:String, val choices:List<String>)

// Descriptive history only. Never use these answers as classifier inputs or weights.
internal val features = listOf(
    Feature("Simetri", "Apakah kedua sisi bercak tampak serupa?", listOf("Simetris", "Tidak simetris")),
    Feature("Tepi bercak", "Bagaimana garis tepi bercak?", listOf("Rata", "Bergerigi atau berlekuk", "Batas samar")),
    Feature("Tekstur", "Bagaimana permukaan bercak?", listOf("Halus", "Kasar atau bersisik", "Berkerak", "Menonjol")),
    Feature("Warna", "Apakah warnanya merata?", listOf("Satu warna", "Beberapa warna")),
    Feature("Kepekatan", "Dibanding bercak lain di tubuh, bagaimana warnanya?", listOf("Lebih terang", "Serupa", "Lebih gelap atau hitam pekat", "Tidak ada pembanding")),
    Feature("Kulit sekitar", "Apa yang terlihat di sekitar bercak?", listOf("Seperti biasa", "Kemerahan", "Bengkak", "Warna menyebar melewati tepi")),
    Feature("Perubahan", "Apa perubahan yang paling terlihat sejak pertama diamati?", listOf("Baru muncul", "Tampak tetap", "Membesar", "Bentuk berubah", "Warna berubah", "Tekstur berubah")),
    Feature("Keluhan", "Keluhan apa yang paling terasa?", listOf("Tidak ada", "Gatal", "Nyeri", "Berdarah", "Luka belum sembuh"))
)

internal class Observations {
    val answers=linkedMapOf<Feature,String>()
    val history=sortedMapOf<LocalDate,String>()
    var reviewed=false
    fun filled()=answers.isNotEmpty() || history.isNotEmpty()
    fun summary():String {
        val lines=features.mapNotNull { f -> answers[f]?.let { f.title+" · "+it } }
        return (lines + history.map { (day,note) -> day.format(dateFormat)+" · "+note }).joinToString("\n")
    }
    companion object {
        val dateFormat=DateTimeFormatter.ofPattern("d MMM yyyy",Locale.forLanguageTag("id-ID"))
    }
}
