package com.kickoman.matrixgui.ui.functions

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.kickoman.matrixgui.ui.kit.Hairline
import com.kickoman.matrixgui.ui.kit.FieldBox
import com.kickoman.matrixgui.ui.kit.IconButtonBox
import com.kickoman.matrixgui.ui.kit.PrimaryButton
import com.kickoman.matrixgui.ui.kit.SecondaryButton
import com.kickoman.matrixgui.ui.kit.SectionCaption
import com.kickoman.matrixgui.ui.kit.Segmented
import com.kickoman.matrixgui.ui.kit.TopBar
import com.kickoman.matrixgui.ui.kit.blueprint
import com.kickoman.matrixgui.ui.theme.MatrixIcons
import com.kickoman.matrixgui.ui.theme.MatrixTheme
import com.kickoman.matrixgui.ui.theme.MonoFamily

private const val X_MIN = -10.0
private const val X_MAX = 10.0
private const val Y_MIN = -8.0
private const val Y_MAX = 8.0

@Composable
fun FunctionsScreen(
    viewModel: FunctionsViewModel,
    onOpenLog: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    var tallPlot by remember { mutableStateOf(false) }
    val state = viewModel.state

    Column(modifier = modifier.fillMaxSize()) {
        TopBar(
            title = "Symvaĺnaja regresija",
            subtitle = if (state.epoch > 0) {
                "epocha ${state.epoch} · unikaĺnych ${state.unique} / ${state.total}"
            } else {
                "${viewModel.points.size} punktaŭ · nie zapuščana"
            },
            trailingIcon = MatrixIcons.Terminal,
            onTrailingClick = onOpenLog,
        )

        Box(modifier = Modifier.padding(start = 16.dp, end = 16.dp, top = 16.dp)) {
            Plot(
                points = viewModel.points,
                state = state,
                height = if (tallPlot) 420.dp else 250.dp,
                pickingEnabled = viewModel.tab == FunctionsTab.POINTS.ordinal,
                onPick = { viewModel.addPoint(it) },
            )
        }

        Row(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Segmented(
                options = FunctionsTab.entries.map { it.label },
                selectedIndex = viewModel.tab,
                onSelect = { viewModel.tab = it },
                modifier = Modifier.weight(1f),
            )
            IconButtonBox(
                pathData = MatrixIcons.Expand,
                onClick = { tallPlot = !tallPlot },
                size = 42.dp,
                iconSize = 18.dp,
            )
        }

        Hairline()

        Column(modifier = Modifier.weight(1f)) {
            when (viewModel.tab) {
                FunctionsTab.POINTS.ordinal -> PointsList(viewModel)
                else -> ExpressionsList(
                    state = state,
                    detailed = viewModel.tab == FunctionsTab.EXPRESSIONS.ordinal,
                )
            }
        }

        viewModel.error?.let { message ->
            BasicText(
                text = message,
                style = type.bodyMuted.copy(color = colors.warm),
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
            )
        }

        Advanced(viewModel)

        Hairline()
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            PrimaryButton(
                text = if (viewModel.running) "Spynić" else "Zapuscić",
                onClick = { viewModel.toggleRun() },
                modifier = Modifier.weight(1f),
                minHeight = 50.dp,
            )
            SecondaryButton(
                text = "Skinuć",
                onClick = { viewModel.reset() },
                modifier = Modifier.width(110.dp),
                minHeight = 50.dp,
            )
        }
    }
}

@Composable
private fun Plot(
    points: List<DataPoint>,
    state: Population,
    height: Dp,
    pickingEnabled: Boolean,
    onPick: (DataPoint) -> Unit,
) {
    val colors = MatrixTheme.colors
    val measurer = rememberTextMeasurer()
    val tickStyle = TextStyle(fontFamily = MonoFamily, fontSize = 10.sp, color = colors.textMuted)

    // Room for the y labels on the left and the x labels underneath, as in the frame.
    val leftGutter = 34.dp
    val bottomGutter = 22.dp

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(height)
            .background(colors.canvas)
            .blueprint()
            .then(
                if (pickingEnabled) {
                    Modifier.pointerInput(height) {
                        detectTapGestures { tap ->
                            val left = leftGutter.toPx()
                            val bottom = size.height - bottomGutter.toPx()
                            val plotWidth = size.width - left
                            if (plotWidth <= 0f || bottom <= 0f) return@detectTapGestures
                            if (tap.x < left || tap.y > bottom) return@detectTapGestures
                            val x = X_MIN + (X_MAX - X_MIN) * ((tap.x - left) / plotWidth)
                            val y = Y_MAX - (Y_MAX - Y_MIN) * (tap.y / bottom)
                            onPick(DataPoint(x, y))
                        }
                    }
                } else {
                    Modifier
                }
            ),
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val left = leftGutter.toPx()
            val bottom = size.height - bottomGutter.toPx()
            val plotWidth = size.width - left
            if (plotWidth <= 0f || bottom <= 0f) return@Canvas

            fun sx(x: Double): Float = (left + plotWidth * ((x - X_MIN) / (X_MAX - X_MIN))).toFloat()
            fun sy(y: Double): Float = (bottom * ((Y_MAX - y) / (Y_MAX - Y_MIN))).toFloat()

            val hairline = 1.dp.toPx()
            val gridColor = colors.divider.copy(alpha = 0.5f)

            listOf(-10.0, -5.0, 0.0, 5.0, 10.0).forEach { tick ->
                drawLine(gridColor, Offset(sx(tick), 0f), Offset(sx(tick), bottom), hairline)
            }
            listOf(-6.0, 0.0, 6.0).forEach { tick ->
                drawLine(gridColor, Offset(left, sy(tick)), Offset(size.width, sy(tick)), hairline)
            }

            // Axes read stronger than the grid.
            drawLine(colors.textFaint, Offset(sx(0.0), 0f), Offset(sx(0.0), bottom), hairline)
            drawLine(colors.textFaint, Offset(left, sy(0.0)), Offset(size.width, sy(0.0)), hairline)

            // The best expression the search has found so far.
            if (state.curve.size >= 2 && state.curveTo > state.curveFrom) {
                val step = (state.curveTo - state.curveFrom) / (state.curve.size - 1)
                var path: Path? = null
                state.curve.forEachIndexed { index, value ->
                    val x = state.curveFrom + step * index
                    if (value == null || value < Y_MIN * 2 || value > Y_MAX * 2 || x < X_MIN || x > X_MAX) {
                        path?.let { drawPath(it, colors.accent, style = Stroke(width = 2.5.dp.toPx())) }
                        path = null
                        return@forEachIndexed
                    }
                    val point = Offset(sx(x), sy(value))
                    if (path == null) {
                        path = Path().apply { moveTo(point.x, point.y) }
                    } else {
                        path?.lineTo(point.x, point.y)
                    }
                }
                path?.let { drawPath(it, colors.accent, style = Stroke(width = 2.5.dp.toPx())) }
            }

            points.forEach { point ->
                if (point.x < X_MIN || point.x > X_MAX) return@forEach
                val center = Offset(sx(point.x), sy(point.y.coerceIn(Y_MIN, Y_MAX)))
                drawCircle(color = colors.canvas, radius = 6.dp.toPx(), center = center)
                drawCircle(color = colors.text, radius = 5.dp.toPx(), center = center)
            }

            drawRect(
                color = colors.text,
                topLeft = Offset(left, 0f),
                size = Size(size.width - left, bottom),
                style = Stroke(width = hairline),
            )

            // Tick labels, same values as the frame's axes.
            listOf(-10.0, -5.0, 0.0, 5.0, 10.0).forEach { tick ->
                val label = measurer.measure(tick.toInt().toString(), tickStyle)
                drawText(
                    textLayoutResult = label,
                    topLeft = Offset(sx(tick) - label.size.width / 2f, bottom + 4.dp.toPx()),
                )
            }
            listOf(6.0, 0.0, -6.0).forEach { tick ->
                val label = measurer.measure(tick.toInt().toString(), tickStyle)
                drawText(
                    textLayoutResult = label,
                    topLeft = Offset(left - label.size.width - 6.dp.toPx(), sy(tick) - label.size.height / 2f),
                )
            }
        }

        if (pickingEnabled) {
            BasicText(
                text = "kranicie hrafik, kab dadać punkt",
                style = MatrixTheme.type.meta,
                modifier = Modifier.align(Alignment.TopEnd).padding(6.dp),
            )
        }
    }
}

@Composable
private fun ColumnScope.ExpressionsList(state: Population, detailed: Boolean) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    SectionCaption(
        left = "Papulacyja — lepšyja vyrazy",
        right = if (detailed) "rank" else "pamyłka",
    )
    if (state.rows.isEmpty()) {
        BasicText(
            text = "nacisni «Zapuscić», kab paczać evalucyju",
            style = type.bodyMuted,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
        )
        return
    }
    LazyColumn(modifier = Modifier.weight(1f)) {
        itemsIndexed(items = state.rows) { index, row ->
            Column {
                Hairline()
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(10.dp)
                            .background(
                                when (index) {
                                    0 -> colors.accent
                                    1 -> colors.warm
                                    else -> colors.textFaint.copy(alpha = 0.5f)
                                }
                            )
                    )
                    BasicText(
                        text = row.expression,
                        style = type.mono.copy(fontSize = 15.sp),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                    BasicText(
                        text = if (detailed) {
                            "%.4f".format(row.rank)
                        } else if (row.error >= 0) {
                            "%.4f".format(row.error)
                        } else {
                            "—"
                        },
                        style = type.mono.copy(color = colors.textMuted, textAlign = TextAlign.End),
                    )
                }
            }
        }
    }
}

@Composable
private fun ColumnScope.PointsList(viewModel: FunctionsViewModel) {
    val type = MatrixTheme.type
    SectionCaption(left = "Punkty — ${viewModel.points.size}", right = "x · y")
    LazyColumn(modifier = Modifier.weight(1f)) {
        itemsIndexed(items = viewModel.points) { index, point ->
            Column {
                Hairline()
                Row(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    BasicText(
                        text = (index + 1).toString(),
                        style = type.monoSmall,
                        modifier = Modifier.width(24.dp),
                    )
                    BasicText(
                        text = "%.2f".format(point.x),
                        style = type.mono,
                        modifier = Modifier.weight(1f),
                    )
                    BasicText(
                        text = "%.2f".format(point.y),
                        style = type.mono.copy(textAlign = TextAlign.End),
                        modifier = Modifier.width(80.dp),
                    )
                }
            }
        }
    }
    Row(
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        SecondaryButton(
            text = "Zdumać apošni",
            onClick = { viewModel.removeLastPoint() },
            modifier = Modifier.weight(1f),
            minHeight = 44.dp,
        )
        SecondaryButton(
            text = "Pačatkovyja",
            onClick = { viewModel.resetPoints() },
            modifier = Modifier.weight(1f),
            minHeight = 44.dp,
        )
    }
}

@Composable
private fun Advanced(viewModel: FunctionsViewModel) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    Column {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable { viewModel.advancedOpen = !viewModel.advancedOpen }
                .padding(horizontal = 16.dp, vertical = 14.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            BasicText(text = "Dadatkovyja nałady", style = type.body.copy(fontSize = 14.sp))
            BasicText(
                text = if (viewModel.advancedOpen) "schavać" else "papulacyja, aperatary, hłybinia",
                style = type.label,
            )
        }
        if (viewModel.advancedOpen) {
            Column(
                modifier = Modifier.padding(start = 16.dp, end = 16.dp, bottom = 16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    FieldBox(
                        label = "Papulacyja",
                        value = viewModel.population,
                        onValueChange = { viewModel.population = it },
                        modifier = Modifier.weight(1f),
                        enabled = !viewModel.running,
                    )
                    FieldBox(
                        label = "Turnir",
                        value = viewModel.tournament,
                        onValueChange = { viewModel.tournament = it },
                        modifier = Modifier.weight(1f),
                        enabled = !viewModel.running,
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    FieldBox(
                        label = "Aperatary",
                        value = viewModel.operators,
                        onValueChange = { viewModel.operators = it },
                        modifier = Modifier.weight(1f),
                        enabled = !viewModel.running,
                    )
                    FieldBox(
                        label = "Hłybinia",
                        value = viewModel.depth,
                        onValueChange = { viewModel.depth = it },
                        modifier = Modifier.weight(1f),
                        enabled = !viewModel.running,
                    )
                }
                BasicText(
                    text = "Zmieny nałaŭ i punktaŭ pačynajuć novuju sesiju evalucyi.",
                    style = type.meta.copy(color = colors.textMuted),
                )
            }
        }
    }
}
