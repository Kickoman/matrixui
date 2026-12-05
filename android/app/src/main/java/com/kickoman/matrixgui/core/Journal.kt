package com.kickoman.matrixgui.core

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class JournalTag(val label: String) {
    DIGITS("Ličby"),
    WORDS("Słovy"),
    FUNCTIONS("Funkcyi"),
    SYSTEM("Systema"),
}

data class JournalLine(val tag: JournalTag, val text: String)

/**
 * The Žurnał screen. The core's report writers take a `std::ostream`, so the
 * bridge hands back the very text `MatrixGui_words` or `MatrixGui_functions`
 * would have printed and it lands here verbatim — the terminal on the phone
 * shows the same output as the desktop terminal.
 */
object Journal {

    private const val MAX_LINES = 4000

    private val _lines = MutableStateFlow<List<JournalLine>>(emptyList())
    val lines: StateFlow<List<JournalLine>> = _lines.asStateFlow()

    fun append(tag: JournalTag, text: String) {
        if (text.isEmpty()) return
        val incoming = text.trimEnd('\n').split('\n').map { JournalLine(tag, it) }
        _lines.value = (_lines.value + incoming).let {
            if (it.size > MAX_LINES) it.subList(it.size - MAX_LINES, it.size) else it
        }
    }

    fun clear() {
        _lines.value = emptyList()
    }

    fun render(tags: Set<JournalTag>): String =
        _lines.value.filter { it.tag in tags }.joinToString("\n") { it.text }
}
