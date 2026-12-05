package com.kickoman.matrixgui.ui.theme

import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import com.kickoman.matrixgui.R

/**
 * Barlow Condensed for headings over Barlow for body text, as the design system
 * specifies. The families are bundled (SIL Open Font License, see
 * android/OFL.txt) rather than fetched through downloadable fonts: the app has
 * to look right offline, which is the whole point of on-device inference.
 */
internal val W500 = FontWeight.Medium
internal val W600 = FontWeight.SemiBold
internal val W700 = FontWeight.Bold

val BodyFamily = FontFamily(
    Font(R.font.barlow_regular, FontWeight.Normal),
    Font(R.font.barlow_medium, FontWeight.Medium),
    Font(R.font.barlow_semibold, FontWeight.SemiBold),
    Font(R.font.barlow_bold, FontWeight.Bold),
)

val HeadingFamily = FontFamily(
    Font(R.font.barlow_condensed_semibold, FontWeight.SemiBold),
    Font(R.font.barlow_condensed_bold, FontWeight.Bold),
)

/** The terminal and every numeric column in the design are monospaced. */
val MonoFamily = FontFamily.Monospace
