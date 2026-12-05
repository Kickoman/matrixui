package com.kickoman.matrixgui.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.kickoman.matrixgui.core.Journal
import com.kickoman.matrixgui.core.JournalTag
import com.kickoman.matrixgui.core.ModelRegistry
import com.kickoman.matrixgui.ui.digits.DigitsScreen
import com.kickoman.matrixgui.ui.digits.DigitsViewModel
import com.kickoman.matrixgui.ui.functions.FunctionsScreen
import com.kickoman.matrixgui.ui.functions.FunctionsViewModel
import com.kickoman.matrixgui.ui.kit.Hairline
import com.kickoman.matrixgui.ui.log.LogScreen
import com.kickoman.matrixgui.ui.theme.MatrixGuiTheme
import com.kickoman.matrixgui.ui.theme.MatrixIcons
import com.kickoman.matrixgui.ui.theme.MatrixTheme
import com.kickoman.matrixgui.ui.theme.Metrics
import com.kickoman.matrixgui.ui.theme.StrokeIcon
import com.kickoman.matrixgui.ui.words.WordsScreen
import com.kickoman.matrixgui.ui.words.WordsViewModel

enum class ThemeMode(val label: String) {
    SYSTEM("Systemnaja"),
    LIGHT("Śvietłaja"),
    DARK("Ciomnaja"),
}

/** Direction 1a: the three modes stay under the thumb, the journal is the fourth tab. */
private enum class Destination(val label: String, val icon: String) {
    DIGITS("Ličby", MatrixIcons.Digits),
    WORDS("Słovy", MatrixIcons.Words),
    FUNCTIONS("Funkcyi", MatrixIcons.Functions),
    JOURNAL("Žurnał", MatrixIcons.Terminal),
}

@Composable
fun MatrixGuiApp() {
    var themeMode by rememberSaveable { mutableStateOf(ThemeMode.SYSTEM) }
    val dark = when (themeMode) {
        ThemeMode.SYSTEM -> isSystemInDarkTheme()
        ThemeMode.LIGHT -> false
        ThemeMode.DARK -> true
    }

    MatrixGuiTheme(dark = dark) {
        val colors = MatrixTheme.colors
        val context = LocalContext.current
        val models by ModelRegistry.state.collectAsState()

        var selected by rememberSaveable { mutableIntStateOf(0) }
        var sheetOpen by remember { mutableStateOf(false) }

        val digits: DigitsViewModel = viewModel()
        val words: WordsViewModel = viewModel()
        val functions: FunctionsViewModel = viewModel()

        LaunchedEffect(Unit) {
            Journal.append(JournalTag.SYSTEM, "MatrixGui mobile — inference only")
            ModelRegistry.restore(context)
        }

        BackHandler(enabled = selected != Destination.DIGITS.ordinal) {
            selected = Destination.DIGITS.ordinal
        }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(colors.bg)
                .systemBarsPadding()
                .imePadding(),
        ) {
            Box(modifier = Modifier.weight(1f)) {
                when (Destination.entries[selected]) {
                    Destination.DIGITS -> DigitsScreen(
                        models = models,
                        viewModel = digits,
                        onOpenModels = { sheetOpen = true },
                    )

                    Destination.WORDS -> WordsScreen(
                        models = models,
                        viewModel = words,
                        onOpenModels = { sheetOpen = true },
                    )

                    Destination.FUNCTIONS -> FunctionsScreen(
                        viewModel = functions,
                        onOpenLog = { selected = Destination.JOURNAL.ordinal },
                    )

                    Destination.JOURNAL -> LogScreen()
                }
            }

            BottomTabs(selected = selected, onSelect = { selected = it })
        }

        if (sheetOpen) {
            ModelSheet(
                models = models,
                themeMode = themeMode,
                onThemeModeChange = { themeMode = it },
                onDismiss = { sheetOpen = false },
            )
        }
    }
}

@Composable
private fun BottomTabs(selected: Int, onSelect: (Int) -> Unit) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    Column {
        Hairline()
        Row(modifier = Modifier.fillMaxWidth()) {
            Destination.entries.forEachIndexed { index, destination ->
                val active = index == selected
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .then(
                            // The active tab is marked by a 2 dp accent rule sitting
                            // on the bar's own hairline, as in the design.
                            if (active) {
                                Modifier.drawBehind {
                                    val thickness = Metrics.activeTabMark.toPx()
                                    drawLine(
                                        color = colors.accent,
                                        start = Offset(0f, thickness / 2f),
                                        end = Offset(size.width, thickness / 2f),
                                        strokeWidth = thickness,
                                    )
                                }
                            } else {
                                Modifier
                            }
                        )
                        .clickable { onSelect(index) }
                        .padding(top = 9.dp, bottom = 11.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    StrokeIcon(
                        pathData = destination.icon,
                        color = if (active) colors.accentStrong else colors.textMuted,
                        size = 22.dp,
                    )
                    BasicText(
                        text = destination.label,
                        style = if (active) type.tabActive else type.tab,
                    )
                }
            }
        }
    }
}
