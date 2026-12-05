package com.kickoman.matrixgui.ui.digits

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.kickoman.matrixgui.core.ModelsState
import com.kickoman.matrixgui.ui.kit.BarMeter
import com.kickoman.matrixgui.ui.kit.PrimaryButton
import com.kickoman.matrixgui.ui.kit.SecondaryButton
import com.kickoman.matrixgui.ui.kit.TopBar
import com.kickoman.matrixgui.ui.kit.blueprint
import com.kickoman.matrixgui.ui.theme.MatrixIcons
import com.kickoman.matrixgui.ui.theme.MatrixTheme
import com.kickoman.matrixgui.ui.theme.Metrics

@Composable
fun DigitsScreen(
    models: ModelsState,
    viewModel: DigitsViewModel,
    onOpenModels: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    var canvasSide by remember { mutableFloatStateOf(0f) }

    Column(modifier = modifier.fillMaxSize()) {
        TopBar(
            title = "Raspaznavaĺnik ličbaŭ",
            subtitle = when {
                models.digitsReady -> "${models.digitsName} · ${models.digitsLayers}"
                else -> "sietka nie zahružana"
            },
            trailingIcon = MatrixIcons.Menu,
            onTrailingClick = onOpenModels,
        )

        Column(
            modifier = Modifier
                .weight(1f)
                .padding(Metrics.screenPadding),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(1f)
                    .background(colors.canvas)
                    .blueprint()
                    .onSizeChanged { canvasSide = it.width.toFloat() }
                    .pointerInput(models.digitsHandle) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            viewModel.begin(down.position)
                            drag(down.id) { change ->
                                viewModel.extend(change.position)
                                change.consume()
                                viewModel.schedulePredict(models.digitsHandle, canvasSide)
                            }
                            viewModel.schedulePredict(models.digitsHandle, canvasSide)
                        }
                    },
            ) {
                InkStrokes(viewModel = viewModel, color = colors.text)
                if (viewModel.strokes.isEmpty()) {
                    BasicText(
                        text = "napišy ličbu palcam",
                        style = type.meta.copy(textAlign = TextAlign.Center),
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .fillMaxWidth()
                            .padding(bottom = 10.dp),
                    )
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                val best = viewModel.bestIndex()
                Box(
                    modifier = Modifier
                        .width(96.dp)
                        .height(96.dp)
                        .border(Metrics.hairline, colors.divider),
                    contentAlignment = Alignment.Center,
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        BasicText(
                            text = best?.toString() ?: "—",
                            style = type.display,
                        )
                        BasicText(
                            text = best?.let { "${(viewModel.probabilities[it] * 100).toInt()}%" } ?: "—",
                            style = type.meta.copy(color = colors.textMuted),
                        )
                    }
                }

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(7.dp),
                ) {
                    val top = viewModel.topThree()
                    if (top.isEmpty()) {
                        BasicText(
                            text = if (models.digitsReady) {
                                "namaluj ličbu — sietka adkaža adrazu"
                            } else {
                                "adčyni fajł sietki (.wgt) praz «Sietka…»"
                            },
                            style = type.bodyMuted,
                        )
                    } else {
                        top.forEach { (digit, probability) ->
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                BasicText(
                                    text = digit.toString(),
                                    style = type.mono.copy(color = colors.text),
                                    modifier = Modifier.width(12.dp),
                                )
                                BarMeter(
                                    fraction = probability,
                                    modifier = Modifier
                                        .weight(1f)
                                        .padding(horizontal = 8.dp),
                                    color = if (digit == top.first().first) colors.accent else colors.accentSoft,
                                )
                                BasicText(
                                    text = (probability * 100).toInt().toString(),
                                    style = type.meta.copy(color = colors.textMuted, textAlign = TextAlign.End),
                                    modifier = Modifier.width(34.dp),
                                )
                            }
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth().padding(top = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        BasicText(text = "28×28 uvachod", style = type.meta)
                        MnistPreview(frame = viewModel.preview)
                    }
                }
            }

            viewModel.error?.let { message ->
                BasicText(text = message, style = type.bodyMuted.copy(color = colors.warm))
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                SecondaryButton(
                    text = "Ačyścić",
                    onClick = { viewModel.clear() },
                    modifier = Modifier.weight(1f),
                )
                PrimaryButton(
                    text = "Sietka…",
                    onClick = onOpenModels,
                    modifier = Modifier.weight(1f),
                )
            }
        }
    }
}

@Composable
private fun InkStrokes(viewModel: DigitsViewModel, color: Color) {
    // The stroke lists are snapshot state, and a state read inside a draw lambda
    // re-runs just the draw phase, so appending a point while a finger is down
    // repaints without recomposing the screen.
    Canvas(modifier = Modifier.fillMaxSize()) {
        val brush = size.minDimension * InkRaster.BRUSH_FRACTION
        val stroke = Stroke(width = brush, cap = StrokeCap.Round, join = StrokeJoin.Round)
        viewModel.strokes.forEach { points ->
            when {
                points.isEmpty() -> Unit
                points.size == 1 -> drawCircle(color = color, radius = brush / 2f, center = points[0])
                else -> {
                    val path = Path().apply {
                        moveTo(points[0].x, points[0].y)
                        for (index in 1 until points.size) {
                            lineTo(points[index].x, points[index].y)
                        }
                    }
                    drawPath(path = path, color = color, style = stroke)
                }
            }
        }
    }
}

/** The small tile in the design: the 28×28 frame the network was handed. */
@Composable
private fun MnistPreview(frame: FloatArray) {
    val colors = MatrixTheme.colors
    Box(
        modifier = Modifier
            .size(34.dp)
            .background(colors.text),
    ) {
        if (frame.size >= 784) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val cell = size.minDimension / 28f
                for (y in 0 until 28) {
                    for (x in 0 until 28) {
                        val ink = frame[y * 28 + x]
                        if (ink > 0.02f) {
                            drawRect(
                                color = Color.White.copy(alpha = ink.coerceIn(0f, 1f)),
                                topLeft = Offset(x * cell, y * cell),
                                size = androidx.compose.ui.geometry.Size(cell, cell),
                            )
                        }
                    }
                }
            }
        }
    }
}
