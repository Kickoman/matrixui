package com.kickoman.matrixgui.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.kickoman.matrixgui.core.ModelRegistry
import com.kickoman.matrixgui.core.ModelsState
import com.kickoman.matrixgui.ui.kit.Hairline
import com.kickoman.matrixgui.ui.kit.PrimaryButton
import com.kickoman.matrixgui.ui.kit.SecondaryButton
import com.kickoman.matrixgui.ui.kit.Segmented
import com.kickoman.matrixgui.ui.kit.blueprint
import com.kickoman.matrixgui.ui.theme.MatrixTheme
import kotlinx.coroutines.launch

/**
 * Models come from the system picker: nothing is bundled, so the same .wgt and
 * embedding files the desktop and the CLI use can be dropped in from storage or
 * from a cloud provider. The picked document is copied into the app's own
 * directory, because the core opens models by path and memory maps one of them.
 */
@Composable
fun ModelSheet(
    models: ModelsState,
    themeMode: ThemeMode,
    onThemeModeChange: (ThemeMode) -> Unit,
    onDismiss: () -> Unit,
) {
    val colors = MatrixTheme.colors
    val type = MatrixTheme.type
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var vocabulary by remember { mutableStateOf<Uri?>(null) }
    var embeddings by remember { mutableStateOf<Uri?>(null) }

    val pickDigits = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            scope.launch { ModelRegistry.importDigits(context, uri) }
        }
    }
    val pickVocabulary = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) vocabulary = uri
    }
    val pickEmbeddings = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) embeddings = uri
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false),
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(colors.text.copy(alpha = 0.5f))
                .padding(20.dp),
            contentAlignment = Alignment.Center,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(colors.bg)
                    .blueprint()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                BasicText(text = "Madeli", style = type.cardTitle)

                Slot(
                    caption = "Sietka ličbaŭ (.wgt)",
                    value = models.digitsName ?: "nie vybrana",
                    action = "Adčynić…",
                    onAction = { pickDigits.launch(arrayOf("*/*")) },
                )

                Hairline()

                BasicText(
                    text = "Viektary słovaŭ patrabujuć dvuch fajłaŭ z adnoj i toj ža treniroŭki.",
                    style = type.bodyMuted,
                )
                Slot(
                    caption = "Słoŭnik",
                    value = vocabulary?.let { "vybrana" } ?: models.vocabularyName ?: "nie vybrana",
                    action = "Adčynić…",
                    onAction = { pickVocabulary.launch(arrayOf("*/*")) },
                )
                Slot(
                    caption = "Embedynhi",
                    value = embeddings?.let { "vybrana" } ?: models.embeddingsName ?: "nie vybrana",
                    action = "Adčynić…",
                    onAction = { pickEmbeddings.launch(arrayOf("*/*")) },
                )
                PrimaryButton(
                    text = if (models.busy) "Zahružajecca…" else "Zahruzić viektary",
                    onClick = {
                        val first = vocabulary
                        val second = embeddings
                        if (first != null && second != null) {
                            scope.launch { ModelRegistry.importWords(context, first, second) }
                        }
                    },
                    modifier = Modifier.fillMaxWidth(),
                    enabled = vocabulary != null && embeddings != null && !models.busy,
                )

                Hairline()

                BasicText(text = "Tema", style = type.label)
                Segmented(
                    options = ThemeMode.entries.map { it.label },
                    selectedIndex = themeMode.ordinal,
                    onSelect = { onThemeModeChange(ThemeMode.entries[it]) },
                    modifier = Modifier.fillMaxWidth(),
                )

                SecondaryButton(
                    text = "Zakryć",
                    onClick = onDismiss,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }
}

@Composable
private fun Slot(caption: String, value: String, action: String, onAction: () -> Unit) {
    val type = MatrixTheme.type
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            BasicText(text = caption, style = type.label)
            BasicText(text = value, style = type.body, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        SecondaryButton(
            text = action,
            onClick = onAction,
            modifier = Modifier.width(110.dp),
            minHeight = 44.dp,
        )
    }
}
