package com.kickoman.matrixgui.ui.words

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.kickoman.matrixgui.core.Journal
import com.kickoman.matrixgui.core.JournalTag
import com.kickoman.matrixgui.core.NativeCore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject

data class WordRow(val word: String, val score: Double)

data class WordsResult(
    val ok: Boolean,
    val message: String,
    val caption: String,
    val scale: String,
    val rows: List<WordRow>,
)

/** The four segments in the design, in the order they appear. */
enum class WordsMode(val label: String, val hint: String, val sample: String) {
    NEIGHBOURS("Susiedzi", "słova", "karaleva"),
    EXPRESSION("Vyraz", "karol - mužčyna + žančyna", "karol - mužčyna + žančyna"),
    AXIS("Vość", "dobry - drenny", "dobry - drenny"),
    ODD_ONE_OUT("Lišni", "słovy praz prabieł", "kot pies vołk stoł"),
}

class WordsViewModel : ViewModel() {

    var mode by mutableIntStateOf(0)
        private set
    var query by mutableStateOf(WordsMode.NEIGHBOURS.sample)
    var result by mutableStateOf<WordsResult?>(null)
        private set
    var running by mutableStateOf(false)
        private set

    fun selectMode(index: Int) {
        if (index == mode) return
        mode = index
        query = WordsMode.entries[index].sample
        result = null
    }

    fun run(handle: Long, battery: Boolean = false) {
        if (handle == 0L || running) return
        val requestedMode = if (battery) BATTERY_MODE else mode
        val text = query.trim()
        if (!battery && text.isEmpty()) return

        running = true
        viewModelScope.launch {
            try {
                val answer = withContext(Dispatchers.Default) {
                    NativeCore.wordsQuery(handle, requestedMode, text, ROW_COUNT, AXIS_RESTRICT)
                }
                result = parse(answer)
            } catch (failure: Throwable) {
                val message = failure.message ?: failure.toString()
                result = WordsResult(false, message, "", "", emptyList())
                Journal.append(JournalTag.WORDS, "query failed: $message")
            } finally {
                running = false
            }
        }
    }

    private fun parse(answer: String): WordsResult {
        val json = JSONObject(answer)
        val rows = json.optJSONArray("rows")
        val parsed = buildList {
            if (rows != null) {
                for (index in 0 until rows.length()) {
                    val row = rows.getJSONObject(index)
                    add(WordRow(row.optString("word"), row.optDouble("score", 0.0)))
                }
            }
        }
        // The report text is the CLI's own output — straight into the Žurnał.
        json.optString("log").takeIf { it.isNotEmpty() }?.let {
            Journal.append(JournalTag.WORDS, it)
        }
        return WordsResult(
            ok = json.optBoolean("ok", true),
            message = json.optString("message"),
            caption = json.optString("caption"),
            scale = json.optString("scale"),
            rows = parsed,
        )
    }

    private companion object {
        const val ROW_COUNT = 10
        const val AXIS_RESTRICT = 20000
        const val BATTERY_MODE = 4
    }
}
