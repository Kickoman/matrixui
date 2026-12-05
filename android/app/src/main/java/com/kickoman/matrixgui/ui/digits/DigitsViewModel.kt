package com.kickoman.matrixgui.ui.digits

import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.geometry.Offset
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.kickoman.matrixgui.core.Journal
import com.kickoman.matrixgui.core.JournalTag
import com.kickoman.matrixgui.core.NativeCore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class DigitsViewModel : ViewModel() {

    /** reader::kUpdateDebounceMs — the desktop waits this long after a change too. */
    private val debounceMs = 100L

    val strokes = mutableStateListOf<SnapshotStateList<Offset>>()

    var probabilities by mutableStateOf(FloatArray(0))
        private set
    var preview by mutableStateOf(FloatArray(0))
        private set
    var error by mutableStateOf<String?>(null)
        private set
    private var predictJob: Job? = null

    fun begin(point: Offset) {
        strokes.add(mutableStateListOf(point))
    }

    fun extend(point: Offset) {
        strokes.lastOrNull()?.add(point)
    }

    fun clear() {
        predictJob?.cancel()
        strokes.clear()
        probabilities = FloatArray(0)
        preview = FloatArray(0)
        error = null
    }

    fun schedulePredict(handle: Long, canvasSide: Float) {
        if (handle == 0L || strokes.isEmpty() || canvasSide <= 0f) return
        val snapshot = strokes.map { it.toList() }
        predictJob?.cancel()
        predictJob = viewModelScope.launch {
            delay(debounceMs)
            try {
                val packed = withContext(Dispatchers.Default) {
                    val ink = InkRaster.rasterize(snapshot, canvasSide)
                    NativeCore.recognizerPredict(handle, ink, InkRaster.RASTER)
                }
                val classes = packed.size - 784
                if (classes <= 0) {
                    error = "niečakany adkaz sietki"
                    return@launch
                }
                probabilities = packed.copyOfRange(0, classes)
                preview = packed.copyOfRange(classes, packed.size)
                error = null
            } catch (failure: Throwable) {
                error = failure.message ?: failure.toString()
                Journal.append(JournalTag.DIGITS, "predict failed: ${error}")
            }
        }
    }

    fun bestIndex(): Int? {
        if (probabilities.isEmpty()) return null
        var best = 0
        for (index in probabilities.indices) {
            if (probabilities[index] > probabilities[best]) best = index
        }
        return best
    }

    /** The three strongest classes, which is what the mobile frame has room for. */
    fun topThree(): List<Pair<Int, Float>> =
        probabilities.mapIndexed { index, value -> index to value }
            .sortedByDescending { it.second }
            .take(3)

    override fun onCleared() {
        predictJob?.cancel()
        super.onCleared()
    }
}
