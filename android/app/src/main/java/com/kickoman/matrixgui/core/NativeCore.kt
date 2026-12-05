package com.kickoman.matrixgui.core

/**
 * The whole native surface. Every entry point is implemented in
 * app/src/main/cpp and calls straight into the MatrixGui core libraries, which
 * carry no Qt and compile for Android unchanged.
 *
 * All of these throw [RuntimeException] carrying the core's own message when the
 * core throws (a missing file, a vocabulary that does not match its embeddings,
 * an unparsable expression), so callers can show that text as it is.
 */
object NativeCore {

    init {
        System.loadLibrary("matrixgui_bridge")
    }

    // Ličby — core/nn
    external fun recognizerOpen(path: String): Long
    external fun recognizerClose(handle: Long)
    external fun recognizerLayers(handle: Long): String
    external fun recognizerClasses(handle: Long): Int

    /**
     * @param ink the rasterised canvas, `side * side` values, row-major,
     *   0 = paper and 1 = stroke.
     * @return the class probabilities followed by the 28×28 frame the network
     *   saw, so the preview tile can show the real input.
     */
    external fun recognizerPredict(handle: Long, ink: FloatArray, side: Int): FloatArray

    // Słovy — core/words
    external fun wordsOpen(vocabularyPath: String, embeddingsPath: String): Long
    external fun wordsClose(handle: Long)
    external fun wordsInfo(handle: Long): String

    /** @param mode 0 Susiedzi, 1 Vyraz, 2 Vość, 3 Lišni, 4 the standard battery. */
    external fun wordsQuery(handle: Long, mode: Int, query: String, count: Int, restrictTo: Int): String

    // Funkcyi — core/functions
    external fun functionsCreate(
        xs: DoubleArray,
        ys: DoubleArray,
        population: Int,
        tournament: Int,
        operators: String,
        depth: Int,
        randomCount: Int,
        seed: Long,
    ): Long

    external fun functionsClose(handle: Long)
    external fun functionsRunEpochs(handle: Long, epochs: Int, top: Int, withLog: Boolean): String
}
