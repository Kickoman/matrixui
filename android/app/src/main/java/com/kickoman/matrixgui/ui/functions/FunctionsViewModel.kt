package com.kickoman.matrixgui.ui.functions

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.kickoman.matrixgui.core.Journal
import com.kickoman.matrixgui.core.JournalTag
import com.kickoman.matrixgui.core.NativeCore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.sin
import org.json.JSONObject

data class DataPoint(val x: Double, val y: Double)

data class ExpressionRow(val expression: String, val error: Double, val rank: Double)

data class Population(
    val epoch: Int = 0,
    val unique: Int = 0,
    val total: Int = 0,
    val rows: List<ExpressionRow> = emptyList(),
    val curveFrom: Double = 0.0,
    val curveTo: Double = 0.0,
    /** null marks a gap — a division by zero or a root of a negative number. */
    val curve: List<Double?> = emptyList(),
)

enum class FunctionsTab(val label: String) {
    PLOT("Hrafik"),
    POINTS("Punkty"),
    EXPRESSIONS("Vyrazy"),
}

class FunctionsViewModel : ViewModel() {

    val points = mutableStateListOf<DataPoint>().apply { addAll(defaultPoints()) }

    var tab by mutableIntStateOf(0)
    var advancedOpen by mutableStateOf(false)
    var population by mutableStateOf("2000")
    var tournament by mutableStateOf("5")
    var operators by mutableStateOf("+-*/^")
    var depth by mutableStateOf("4")

    var running by mutableStateOf(false)
        private set
    var state by mutableStateOf(Population())
        private set
    var error by mutableStateOf<String?>(null)
        private set

    private var handle = 0L
    private var loop: Job? = null
    private var batches = 0

    fun toggleRun() {
        if (running) stop() else start()
    }

    private fun start() {
        if (running) return
        if (points.size < 2) {
            error = "patrebna chacia b dva punkty"
            return
        }
        error = null
        running = true
        val snapshot = points.toList()
        loop = viewModelScope.launch {
            try {
                if (handle == 0L) {
                    handle = withContext(Dispatchers.Default) {
                        NativeCore.functionsCreate(
                            snapshot.map { it.x }.toDoubleArray(),
                            snapshot.map { it.y }.toDoubleArray(),
                            population.toIntOrNull() ?: 2000,
                            tournament.toIntOrNull() ?: 5,
                            operators.ifBlank { "+-*/^" },
                            depth.toIntOrNull() ?: 4,
                            RANDOM_SEEDS,
                            SEED,
                        )
                    }
                    Journal.append(
                        JournalTag.FUNCTIONS,
                        "run: ${snapshot.size} points, population ${population}, operators ${operators}",
                    )
                }
                while (isActive) {
                    batches++
                    val withLog = batches % LOG_EVERY_BATCHES == 0
                    val answer = withContext(Dispatchers.Default) {
                        NativeCore.functionsRunEpochs(handle, EPOCHS_PER_BATCH, TOP_ROWS, withLog)
                    }
                    state = parse(answer)
                }
            } catch (failure: Throwable) {
                if (failure !is kotlinx.coroutines.CancellationException) {
                    error = failure.message ?: failure.toString()
                    Journal.append(JournalTag.FUNCTIONS, "run failed: $error")
                }
            } finally {
                running = false
            }
        }
    }

    fun stop() {
        loop?.cancel()
        loop = null
        running = false
    }

    /** A new set of points needs a new session: the rank cache is keyed on them. */
    fun reset() {
        stop()
        closeHandle()
        batches = 0
        state = Population()
        error = null
    }

    fun addPoint(point: DataPoint) {
        points.add(point)
        reset()
    }

    fun removeLastPoint() {
        if (points.isNotEmpty()) {
            points.removeAt(points.size - 1)
            reset()
        }
    }

    fun resetPoints() {
        points.clear()
        points.addAll(defaultPoints())
        reset()
    }

    private fun parse(answer: String): Population {
        val json = JSONObject(answer)
        val top = json.optJSONArray("top")
        val rows = buildList {
            if (top != null) {
                for (index in 0 until top.length()) {
                    val row = top.getJSONObject(index)
                    add(
                        ExpressionRow(
                            expression = row.optString("expr"),
                            error = row.optDouble("err", -1.0),
                            rank = row.optDouble("rank", 0.0),
                        )
                    )
                }
            }
        }
        val curveArray = json.optJSONArray("curve")
        val curve = buildList<Double?> {
            if (curveArray != null) {
                for (index in 0 until curveArray.length()) {
                    if (curveArray.isNull(index)) add(null) else add(curveArray.getDouble(index))
                }
            }
        }
        json.optString("log").takeIf { it.isNotEmpty() }?.let {
            Journal.append(JournalTag.FUNCTIONS, it)
        }
        return Population(
            epoch = json.optInt("epoch"),
            unique = json.optInt("unique"),
            total = json.optInt("total"),
            rows = rows,
            curveFrom = json.optDouble("x0", 0.0),
            curveTo = json.optDouble("x1", 0.0),
            curve = curve,
        )
    }

    private fun closeHandle() {
        if (handle != 0L) {
            NativeCore.functionsClose(handle)
            handle = 0L
        }
    }

    override fun onCleared() {
        stop()
        closeHandle()
        super.onCleared()
    }

    private companion object {
        const val EPOCHS_PER_BATCH = 5
        const val TOP_ROWS = 10
        const val RANDOM_SEEDS = 200
        const val LOG_EVERY_BATCHES = 10
        const val SEED = 20260919L

        /**
         * The design's example is x·sin(x), so the screen opens with points off
         * that curve instead of an empty plot.
         */
        fun defaultPoints(): List<DataPoint> =
            listOf(-7.5, -5.0, -2.5, 0.8, 3.2, 5.8, 8.0).map { x -> DataPoint(x, x * sin(x)) }
    }
}
