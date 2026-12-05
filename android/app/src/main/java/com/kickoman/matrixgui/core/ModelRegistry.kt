package com.kickoman.matrixgui.core

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext

/**
 * Native handles are process-wide resources, so they live here rather than in a
 * ViewModel: a rotation must not reload a 70 MB embedding table.
 */
data class ModelsState(
    val digitsName: String? = null,
    val digitsLayers: String = "",
    val digitsHandle: Long = 0L,
    val vocabularyName: String? = null,
    val embeddingsName: String? = null,
    val wordsInfo: String = "",
    val wordsHandle: Long = 0L,
    val busy: Boolean = false,
) {
    val digitsReady: Boolean get() = digitsHandle != 0L
    val wordsReady: Boolean get() = wordsHandle != 0L
}

object ModelRegistry {

    private const val PREFS = "models"
    private const val KEY_DIGITS = "digits_name"
    private const val KEY_VOCABULARY = "vocabulary_name"
    private const val KEY_EMBEDDINGS = "embeddings_name"

    const val SLOT_DIGITS = "digits.wgt"
    const val SLOT_VOCABULARY = "vocabulary.bin"
    const val SLOT_EMBEDDINGS = "embeddings.bin"

    private val _state = MutableStateFlow(ModelsState())
    val state: StateFlow<ModelsState> = _state.asStateFlow()

    /** Reopens whatever was in use last time the app ran. */
    suspend fun restore(context: Context) = guarded {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val store = ModelStore(context)

        val digitsName = prefs.getString(KEY_DIGITS, null)
        if (digitsName != null && store.pathFor(SLOT_DIGITS).exists()) {
            openDigits(store.pathFor(SLOT_DIGITS).absolutePath, digitsName)
        }

        val vocabularyName = prefs.getString(KEY_VOCABULARY, null)
        val embeddingsName = prefs.getString(KEY_EMBEDDINGS, null)
        if (vocabularyName != null && embeddingsName != null &&
            store.pathFor(SLOT_VOCABULARY).exists() && store.pathFor(SLOT_EMBEDDINGS).exists()
        ) {
            openWords(
                store.pathFor(SLOT_VOCABULARY).absolutePath,
                store.pathFor(SLOT_EMBEDDINGS).absolutePath,
                vocabularyName,
                embeddingsName,
            )
        }
    }

    suspend fun importDigits(context: Context, uri: Uri) = guarded {
        val store = ModelStore(context)
        val name = store.displayName(uri)
        Journal.append(JournalTag.DIGITS, "load network: $name")
        val file = withContext(Dispatchers.IO) { store.import(uri, SLOT_DIGITS) }
        openDigits(file.absolutePath, name)
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_DIGITS, name).apply()
    }

    suspend fun importWords(context: Context, vocabulary: Uri, embeddings: Uri) = guarded {
        val store = ModelStore(context)
        val vocabularyName = store.displayName(vocabulary)
        val embeddingsName = store.displayName(embeddings)
        Journal.append(JournalTag.WORDS, "load model: $vocabularyName + $embeddingsName")
        val vocabularyFile = withContext(Dispatchers.IO) { store.import(vocabulary, SLOT_VOCABULARY) }
        val embeddingsFile = withContext(Dispatchers.IO) { store.import(embeddings, SLOT_EMBEDDINGS) }
        openWords(
            vocabularyFile.absolutePath,
            embeddingsFile.absolutePath,
            vocabularyName,
            embeddingsName,
        )
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_VOCABULARY, vocabularyName)
            .putString(KEY_EMBEDDINGS, embeddingsName)
            .apply()
    }

    private suspend fun openDigits(path: String, name: String) {
        val handle = withContext(Dispatchers.Default) { NativeCore.recognizerOpen(path) }
        val previous = _state.value.digitsHandle
        if (previous != 0L) NativeCore.recognizerClose(previous)
        val layers = NativeCore.recognizerLayers(handle)
        _state.value = _state.value.copy(digitsHandle = handle, digitsName = name, digitsLayers = layers)
        Journal.append(JournalTag.DIGITS, "network ready: $name  $layers")
    }

    private suspend fun openWords(
        vocabularyPath: String,
        embeddingsPath: String,
        vocabularyName: String,
        embeddingsName: String,
    ) {
        val handle = withContext(Dispatchers.Default) {
            NativeCore.wordsOpen(vocabularyPath, embeddingsPath)
        }
        val previous = _state.value.wordsHandle
        if (previous != 0L) NativeCore.wordsClose(previous)
        val info = NativeCore.wordsInfo(handle)
        _state.value = _state.value.copy(
            wordsHandle = handle,
            vocabularyName = vocabularyName,
            embeddingsName = embeddingsName,
            wordsInfo = info,
        )
        Journal.append(JournalTag.WORDS, "model ready: $info")
    }

    private suspend fun guarded(body: suspend () -> Unit) {
        _state.value = _state.value.copy(busy = true)
        try {
            body()
        } catch (error: Throwable) {
            Journal.append(JournalTag.SYSTEM, "error: ${error.message ?: error.toString()}")
        } finally {
            _state.value = _state.value.copy(busy = false)
        }
    }
}
