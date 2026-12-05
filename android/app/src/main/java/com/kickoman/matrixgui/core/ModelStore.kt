package com.kickoman.matrixgui.core

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File

/**
 * The core opens models with `std::ifstream`, and one of them gets memory
 * mapped, so a `content://` URI from the system picker is not enough: the picked
 * file is copied into the app's private directory once and the real path is what
 * crosses into native code.
 */
class ModelStore(private val context: Context) {

    private val directory: File = File(context.filesDir, "models").apply { mkdirs() }

    fun pathFor(slot: String): File = File(directory, slot)

    fun displayName(uri: Uri): String {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (index >= 0) {
                        val name = cursor.getString(index)
                        if (!name.isNullOrBlank()) return name
                    }
                }
            }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "madel"
    }

    /** Copies the picked document into `filesDir/models/<slot>` and returns it. */
    fun import(uri: Uri, slot: String): File {
        val target = pathFor(slot)
        val partial = File(directory, "$slot.part")
        context.contentResolver.openInputStream(uri)
            ?.use { input -> partial.outputStream().use { output -> input.copyTo(output) } }
            ?: throw java.io.IOException("nie ŭdałosia adčynić: $uri")
        if (target.exists() && !target.delete()) {
            partial.delete()
            throw java.io.IOException("nie ŭdałosia zamianić: ${target.name}")
        }
        if (!partial.renameTo(target)) {
            partial.delete()
            throw java.io.IOException("nie ŭdałosia zapisać: ${target.name}")
        }
        return target
    }
}
