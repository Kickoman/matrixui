package com.kickoman.matrixgui.ui.theme

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * The icon set is Lucide at stroke-width 1.5, so the icons stay as the very path
 * data the design frames carry and get stroked at draw time instead of being
 * re-authored as vector drawables.
 */
object MatrixIcons {
    const val Menu = "M4 7h16M4 12h16M4 17h10"
    const val Digits = "M12 19l7-7 3 3-7 7-3-3zM18 13l-1.5-7.5L2 2l3.5 14.5L13 18l5-5zM2 2l7.586 7.586"
    const val Words = "M4 7V5h16v2M9 20h6M12 5v15"
    const val Functions = "M3 20c4 0 4-16 8-16s4 16 8 16M6 12h9"
    const val Terminal = "M3 4h18v16H3zM7 9l3 3-3 3M13 15h4"
    const val Search = "M18 11a7 7 0 1 1-14 0 7 7 0 0 1 14 0M20 20l-4.2-4.2"
    const val Back = "M15 5l-7 7 7 7"
    const val ChevronRight = "M9 5l7 7-7 7"
    const val Copy = "M8 5h10v14H8zM5 16V2h10"
    const val Trash = "M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14"
    const val Expand = "M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"
    const val Plus = "M12 5v14M5 12h14"
    const val Share = "M12 16V4M8 8l4-4 4 4M5 14v5h14v-5"
}

/**
 * @param strokeWidth in viewBox units, the way the SVG declares it, so the
 *   stroke thickens with the icon exactly as it does in the design.
 */
@Composable
fun StrokeIcon(
    pathData: String,
    color: Color,
    modifier: Modifier = Modifier,
    size: Dp = 22.dp,
    strokeWidth: Float = 1.5f,
    viewBox: Float = 24f,
) {
    val path = remember(pathData) { PathParser().parsePathString(pathData).toPath() }
    Canvas(modifier = modifier.size(size)) {
        val factor = this.size.minDimension / viewBox
        scale(scaleX = factor, scaleY = factor, pivot = Offset.Zero) {
            drawPath(
                path = path,
                color = color,
                style = Stroke(width = strokeWidth, cap = StrokeCap.Round, join = StrokeJoin.Round),
            )
        }
    }
}
