package com.kickoman.matrixgui.ui.digits

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Canvas
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Paint
import androidx.compose.ui.graphics.PaintingStyle
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.toPixelMap

/**
 * Turns the drawn strokes into the ink buffer the native side crops and scales.
 * Rasterising here rather than reading back the on-screen canvas keeps the input
 * independent of the view's size, which the desktop gets for free by rendering
 * the QGraphicsScene into a fixed frame.
 */
object InkRaster {

    /** 10x the MNIST frame: fine enough for the box filter, cheap enough to redraw live. */
    const val RASTER = 280

    /**
     * PaintScene draws with BRUSH_SIZE = 40 scene units on a scene that is the
     * view minus kSceneViewChromePx (20), so on the desktop's roughly 400 px view
     * the stroke covers about a tenth of the canvas. Keeping that ratio is what
     * makes a phone-drawn digit land in the same place in the network's input as
     * a mouse-drawn one.
     */
    const val BRUSH_FRACTION = 40f / 380f

    fun rasterize(strokes: List<List<Offset>>, canvasSide: Float, raster: Int = RASTER): FloatArray {
        val ink = FloatArray(raster * raster)
        if (strokes.isEmpty() || canvasSide <= 0f) {
            return ink
        }

        val bitmap = ImageBitmap(raster, raster)
        val canvas = Canvas(bitmap)
        val scale = raster / canvasSide
        val brush = BRUSH_FRACTION * raster

        canvas.drawRect(
            left = 0f,
            top = 0f,
            right = raster.toFloat(),
            bottom = raster.toFloat(),
            paint = Paint().apply { color = Color.White },
        )

        val line = Paint().apply {
            color = Color.Black
            style = PaintingStyle.Stroke
            strokeWidth = brush
            strokeCap = StrokeCap.Round
            strokeJoin = StrokeJoin.Round
            isAntiAlias = true
        }
        // A tap without movement is a dot on the desktop too (PaintScene adds an
        // ellipse on press), and a stroked path of one point would draw nothing.
        val dot = Paint().apply {
            color = Color.Black
            style = PaintingStyle.Fill
            isAntiAlias = true
        }

        strokes.forEach { stroke ->
            when {
                stroke.isEmpty() -> Unit
                stroke.size == 1 -> canvas.drawCircle(
                    center = Offset(stroke[0].x * scale, stroke[0].y * scale),
                    radius = brush / 2f,
                    paint = dot,
                )
                else -> {
                    val path = Path().apply {
                        moveTo(stroke[0].x * scale, stroke[0].y * scale)
                        for (index in 1 until stroke.size) {
                            lineTo(stroke[index].x * scale, stroke[index].y * scale)
                        }
                    }
                    canvas.drawPath(path, line)
                }
            }
        }

        val pixels = bitmap.toPixelMap()
        for (y in 0 until raster) {
            val row = y * raster
            for (x in 0 until raster) {
                // Grayscale by construction, so one channel is the whole story.
                ink[row + x] = 1f - pixels[x, y].red
            }
        }
        return ink
    }
}
