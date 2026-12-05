package com.kickoman.matrixgui.ui.log

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.collectAsState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import android.content.Intent
import com.kickoman.matrixgui.core.Journal
import com.kickoman.matrixgui.core.JournalTag
import com.kickoman.matrixgui.ui.kit.Hairline
import com.kickoman.matrixgui.ui.kit.IconButtonBox
import com.kickoman.matrixgui.ui.kit.SecondaryButton
import com.kickoman.matrixgui.ui.kit.Tag
import com.kickoman.matrixgui.ui.theme.MatrixIcons
import com.kickoman.matrixgui.ui.theme.MatrixTheme
import com.kickoman.matrixgui.ui.theme.Metrics

/**
 * Žurnał — the desktop's shared terminal, on its own screen. The text is what
 * the core's report writers produced, so it matches the CLI output line for line.
 */
@Composable
fun LogScreen(modifier: Modifier = Modifier) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    val context = LocalContext.current
    val clipboard = LocalClipboardManager.current

    val lines by Journal.lines.collectAsState()
    var active by remember { mutableStateOf(JournalTag.entries.toSet()) }
    var autoScroll by remember { mutableStateOf(true) }

    val visible = remember(lines, active) { lines.filter { it.tag in active } }
    val listState = rememberLazyListState()

    LaunchedEffect(visible.size, autoScroll) {
        if (autoScroll && visible.isNotEmpty()) {
            listState.scrollToItem(visible.size - 1)
        }
    }

    Column(modifier = modifier.fillMaxSize()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            BasicText(text = "Žurnał", style = type.screenTitle)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                IconButtonBox(
                    pathData = MatrixIcons.Copy,
                    onClick = {
                        clipboard.setText(AnnotatedString(visible.joinToString("\n") { it.text }))
                    },
                    size = 40.dp,
                    iconSize = 18.dp,
                )
                IconButtonBox(
                    pathData = MatrixIcons.Trash,
                    onClick = { Journal.clear() },
                    size = 40.dp,
                    iconSize = 18.dp,
                )
            }
        }
        Hairline()

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            JournalTag.entries.forEach { tag ->
                val selected = tag in active
                Box(
                    modifier = Modifier.clickable {
                        active = if (selected) active - tag else active + tag
                    }
                ) {
                    Tag(text = tag.label, accent = selected)
                }
            }
            Box(
                modifier = Modifier
                    .weight(1f)
                    .clickable { autoScroll = !autoScroll },
                contentAlignment = Alignment.CenterEnd,
            ) {
                BasicText(
                    text = if (autoScroll) "autaskrol" else "bieź autaskrolu",
                    style = type.meta.copy(
                        color = if (autoScroll) colors.accentStrong else colors.textFaint,
                    ),
                )
            }
        }
        Hairline()

        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .background(colors.terminalBg),
        ) {
            if (visible.isEmpty()) {
                BasicText(
                    text = "žurnał pusty",
                    style = type.terminal.copy(color = colors.terminalText.copy(alpha = 0.6f)),
                    modifier = Modifier.padding(12.dp),
                )
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.fillMaxSize().padding(12.dp),
                ) {
                    items(items = visible) { line ->
                        BasicText(text = line.text, style = type.terminal)
                    }
                }
            }
        }

        Hairline()
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            SecondaryButton(
                text = "Padzialicca",
                onClick = {
                    val send = Intent(Intent.ACTION_SEND).apply {
                        setType("text/plain")
                        putExtra(Intent.EXTRA_TEXT, visible.joinToString("\n") { it.text })
                    }
                    context.startActivity(Intent.createChooser(send, "Žurnał"))
                },
                modifier = Modifier.weight(1f),
                minHeight = 46.dp,
                enabled = visible.isNotEmpty(),
            )
            SecondaryButton(
                text = "Ačyścić",
                onClick = { Journal.clear() },
                modifier = Modifier.weight(1f),
                minHeight = 46.dp,
            )
        }
    }
}
