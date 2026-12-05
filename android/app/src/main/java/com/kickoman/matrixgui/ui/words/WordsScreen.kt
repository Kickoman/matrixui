package com.kickoman.matrixgui.ui.words

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.kickoman.matrixgui.core.ModelsState
import com.kickoman.matrixgui.ui.kit.BarMeter
import com.kickoman.matrixgui.ui.kit.Hairline
import com.kickoman.matrixgui.ui.kit.SecondaryButton
import com.kickoman.matrixgui.ui.kit.SectionCaption
import com.kickoman.matrixgui.ui.kit.Segmented
import com.kickoman.matrixgui.ui.kit.TopBar
import com.kickoman.matrixgui.ui.theme.MatrixIcons
import com.kickoman.matrixgui.ui.theme.MatrixTheme
import com.kickoman.matrixgui.ui.theme.Metrics
import com.kickoman.matrixgui.ui.theme.StrokeIcon

@Composable
fun WordsScreen(
    models: ModelsState,
    viewModel: WordsViewModel,
    onOpenModels: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    val keyboard = LocalSoftwareKeyboardController.current

    Column(modifier = modifier.fillMaxSize()) {
        TopBar(
            title = "Viektary słovaŭ",
            subtitle = if (models.wordsReady) models.wordsInfo else "madel nie zahružana",
            trailingIcon = MatrixIcons.Menu,
            onTrailingClick = onOpenModels,
        )

        Column(
            modifier = Modifier.padding(start = 16.dp, end = 16.dp, top = 14.dp, bottom = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(Metrics.touchTarget)
                        .background(colors.canvas)
                        .border(Metrics.hairline, colors.divider)
                        .padding(horizontal = 10.dp),
                    contentAlignment = Alignment.CenterStart,
                ) {
                    BasicTextField(
                        value = viewModel.query,
                        onValueChange = { viewModel.query = it },
                        singleLine = true,
                        enabled = models.wordsReady,
                        textStyle = type.listItem,
                        cursorBrush = SolidColor(colors.accent),
                        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                        keyboardActions = KeyboardActions(onSearch = {
                            keyboard?.hide()
                            viewModel.run(models.wordsHandle)
                        }),
                        modifier = Modifier.fillMaxWidth(),
                    )
                    if (viewModel.query.isEmpty()) {
                        BasicText(
                            text = WordsMode.entries[viewModel.mode].hint,
                            style = type.listItem.copy(color = colors.textFaint),
                        )
                    }
                }

                Box(
                    modifier = Modifier
                        .size(Metrics.touchTarget)
                        .background(if (models.wordsReady) colors.accent else colors.accent.copy(alpha = 0.45f))
                        .border(Metrics.hairline, colors.accent)
                        .clickable(enabled = models.wordsReady) {
                            keyboard?.hide()
                            viewModel.run(models.wordsHandle)
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    StrokeIcon(pathData = MatrixIcons.Search, color = colors.onAccent, size = 20.dp)
                }
            }

            Segmented(
                options = WordsMode.entries.map { it.label },
                selectedIndex = viewModel.mode,
                onSelect = { viewModel.selectMode(it) },
                modifier = Modifier.fillMaxWidth(),
            )
        }
        Hairline()

        val result = viewModel.result
        Column(modifier = Modifier.weight(1f)) {
            when {
                !models.wordsReady -> Notice(
                    text = "Dla getaha režymu patrebny dva fajły: słoŭnik i embedynhi. " +
                        "Adčyni ich praz menu ŭ pravym vierchnim kucie.",
                )

                viewModel.running -> Notice(text = "zapyt vykonvajecca…")

                result == null -> Notice(text = "uviadzi zapyt i nacisni pošuk")

                !result.ok -> Notice(text = result.message.ifEmpty { "zapyt nie ŭdaŭsia" })

                else -> {
                    SectionCaption(left = result.caption, right = result.scale)
                    val maximum = result.rows.maxOfOrNull { kotlin.math.abs(it.score) } ?: 1.0
                    LazyColumn(modifier = Modifier.weight(1f)) {
                        itemsIndexed(items = result.rows) { index, row ->
                            Column {
                                Hairline()
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 16.dp, vertical = 11.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    BasicText(
                                        text = (index + 1).toString(),
                                        style = type.monoSmall,
                                        modifier = Modifier.width(18.dp),
                                    )
                                    BasicText(
                                        text = row.word,
                                        style = type.listItem,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        modifier = Modifier.weight(1f).padding(end = 10.dp),
                                    )
                                    BarMeter(
                                        fraction = if (maximum > 0.0) {
                                            (kotlin.math.abs(row.score) / maximum).toFloat()
                                        } else {
                                            0f
                                        },
                                        modifier = Modifier.width(74.dp),
                                        height = 8.dp,
                                    )
                                    BasicText(
                                        text = formatScore(row.score),
                                        style = type.mono.copy(
                                            color = colors.textMuted,
                                            textAlign = TextAlign.End,
                                        ),
                                        modifier = Modifier.width(48.dp).padding(start = 6.dp),
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        Hairline()
        Box(modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp)) {
            SecondaryButton(
                text = "Standartnaja batareja zapytaŭ",
                onClick = { viewModel.run(models.wordsHandle, battery = true) },
                modifier = Modifier.fillMaxWidth(),
                minHeight = 44.dp,
                enabled = models.wordsReady && !viewModel.running,
            )
        }
    }
}

@Composable
private fun Notice(text: String) {
    BasicText(
        text = text,
        style = MatrixTheme.type.bodyMuted,
        modifier = Modifier.padding(horizontal = 16.dp, vertical = 16.dp),
    )
}

private fun formatScore(score: Double): String =
    if (score >= 0) "%.3f".format(score) else "%.2f".format(score)
