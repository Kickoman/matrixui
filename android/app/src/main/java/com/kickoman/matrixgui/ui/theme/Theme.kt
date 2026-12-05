package com.kickoman.matrixgui.ui.theme

import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.ProvidableCompositionLocal
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Immutable
data class MatrixColors(
    val bg: Color,
    val surface: Color,
    val canvas: Color,
    val text: Color,
    val textMuted: Color,
    val textFaint: Color,
    val divider: Color,
    val accent: Color,
    val accentStrong: Color,
    val accentPressed: Color,
    val accentSoft: Color,
    val onAccent: Color,
    val track: Color,
    val tagBg: Color,
    val tagText: Color,
    val tagNeutralBg: Color,
    val tagNeutralText: Color,
    val terminalBg: Color,
    val terminalText: Color,
    val terminalCaret: Color,
    val warm: Color,
    val dark: Boolean,
)

// --color-bg #f2f2f3, --color-text #1d1f20, --color-accent #5980a6, divider is
// the text colour at 16%. The ramps are the OKLCH steps from the token sheet.
val LightColors = MatrixColors(
    bg = Color(0xFFF2F2F3),
    surface = Color(0xFFE9E9EA),
    canvas = Color(0xFFFFFFFF),
    text = Color(0xFF1D1F20),
    textMuted = Color(0xFF5D5D60),
    textFaint = Color(0xFF98989B),
    divider = Color(0x291D1F20),
    accent = Color(0xFF5980A6),
    accentStrong = Color(0xFF416180),
    accentPressed = Color(0xFF2C455D),
    accentSoft = Color(0xFF94BCE3),
    onAccent = Color(0xFFF2F2F3),
    track = Color(0xFFE7E7EA),
    tagBg = Color(0xFFEEF6FF),
    tagText = Color(0xFF2C455D),
    tagNeutralBg = Color(0xFFF5F5F8),
    tagNeutralText = Color(0xFF424244),
    terminalBg = Color(0xFF1E1E1E),
    terminalText = Color(0xFFDCDCDC),
    terminalCaret = Color(0xFF80C342),
    warm = Color(0xFFAA5454),
    dark = false,
)

val DarkColors = MatrixColors(
    bg = Color(0xFF1D2126),
    surface = Color(0xFF22272D),
    canvas = Color(0xFF0F1317),
    text = Color(0xFFE7E7EA),
    textMuted = Color(0xFF98989B),
    textFaint = Color(0xFF7A7A7D),
    divider = Color(0xFF3A4149),
    accent = Color(0xFF5980A6),
    accentStrong = Color(0xFF94BCE3),
    accentPressed = Color(0xFF416180),
    accentSoft = Color(0xFF94BCE3),
    onAccent = Color(0xFF0F1317),
    track = Color(0xFF2F353B),
    tagBg = Color(0xFF1D2D3D),
    tagText = Color(0xFF94BCE3),
    tagNeutralBg = Color(0xFF2F353B),
    tagNeutralText = Color(0xFFB7B7BA),
    terminalBg = Color(0xFF1E1E1E),
    terminalText = Color(0xFFDCDCDC),
    terminalCaret = Color(0xFF80C342),
    warm = Color(0xFFAA5454),
    dark = true,
)

/**
 * The type scale, read off the mobile frames. The design frame is 412 units
 * wide, so the px figures in the mock are dp/sp one to one.
 */
@Immutable
data class MatrixType(
    val screenTitle: TextStyle,
    val screenSubtitle: TextStyle,
    val pageTitle: TextStyle,
    val cardTitle: TextStyle,
    val kicker: TextStyle,
    val display: TextStyle,
    val body: TextStyle,
    val bodyMuted: TextStyle,
    val listItem: TextStyle,
    val label: TextStyle,
    val meta: TextStyle,
    val mono: TextStyle,
    val monoSmall: TextStyle,
    val button: TextStyle,
    val tab: TextStyle,
    val tabActive: TextStyle,
    val terminal: TextStyle,
)

fun matrixType(colors: MatrixColors): MatrixType = MatrixType(
    screenTitle = TextStyle(
        fontFamily = HeadingFamily,
        fontWeight = W600,
        fontSize = 19.sp,
        lineHeight = 21.sp,
        letterSpacing = 0.19.sp,
        color = colors.text,
    ),
    screenSubtitle = TextStyle(
        fontFamily = BodyFamily,
        fontSize = 11.sp,
        lineHeight = 13.sp,
        color = colors.textMuted,
    ),
    pageTitle = TextStyle(
        fontFamily = HeadingFamily,
        fontWeight = W700,
        fontSize = 34.sp,
        lineHeight = 36.sp,
        color = colors.text,
    ),
    cardTitle = TextStyle(
        fontFamily = HeadingFamily,
        fontWeight = W600,
        fontSize = 22.sp,
        lineHeight = 24.sp,
        color = colors.text,
    ),
    kicker = TextStyle(
        fontFamily = MonoFamily,
        fontWeight = W600,
        fontSize = 10.sp,
        letterSpacing = 1.6.sp,
        color = colors.accentStrong,
    ),
    display = TextStyle(
        fontFamily = HeadingFamily,
        fontWeight = W700,
        fontSize = 52.sp,
        lineHeight = 52.sp,
        color = colors.accentStrong,
    ),
    body = TextStyle(
        fontFamily = BodyFamily,
        fontSize = 13.sp,
        lineHeight = 19.sp,
        color = colors.text,
    ),
    bodyMuted = TextStyle(
        fontFamily = BodyFamily,
        fontSize = 13.sp,
        lineHeight = 19.sp,
        color = colors.textMuted,
    ),
    listItem = TextStyle(
        fontFamily = BodyFamily,
        fontWeight = W500,
        fontSize = 15.sp,
        lineHeight = 20.sp,
        color = colors.text,
    ),
    label = TextStyle(
        fontFamily = BodyFamily,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        color = colors.textMuted,
    ),
    meta = TextStyle(
        fontFamily = BodyFamily,
        fontSize = 11.sp,
        lineHeight = 16.sp,
        color = colors.textFaint,
    ),
    mono = TextStyle(
        fontFamily = MonoFamily,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        color = colors.text,
    ),
    monoSmall = TextStyle(
        fontFamily = MonoFamily,
        fontSize = 11.sp,
        lineHeight = 14.sp,
        color = colors.textFaint,
    ),
    button = TextStyle(
        fontFamily = HeadingFamily,
        fontWeight = W600,
        fontSize = 14.sp,
        lineHeight = 17.sp,
    ),
    tab = TextStyle(
        fontFamily = BodyFamily,
        fontSize = 11.sp,
        lineHeight = 13.sp,
        color = colors.textMuted,
    ),
    tabActive = TextStyle(
        fontFamily = BodyFamily,
        fontWeight = W500,
        fontSize = 11.sp,
        lineHeight = 13.sp,
        color = colors.accentStrong,
    ),
    terminal = TextStyle(
        fontFamily = MonoFamily,
        fontSize = 12.sp,
        lineHeight = 18.sp,
        color = colors.terminalText,
    ),
)

/** Radii are 0 and borders are hairlines — see the "Don't" list in the DS guide. */
object Metrics {
    val hairline = 1.dp
    val activeTabMark = 2.dp
    val screenPadding = 16.dp
    val touchTarget = 48.dp
    val iconButton = 44.dp
    val registrationMark = 11.dp
    val registrationOffset = 6.dp
}

val LocalMatrixColors: ProvidableCompositionLocal<MatrixColors> =
    staticCompositionLocalOf { LightColors }
val LocalMatrixType: ProvidableCompositionLocal<MatrixType> =
    staticCompositionLocalOf { matrixType(LightColors) }

object MatrixTheme {
    val colors: MatrixColors
        @Composable get() = LocalMatrixColors.current
    val type: MatrixType
        @Composable get() = LocalMatrixType.current
}

@Composable
fun MatrixGuiTheme(dark: Boolean, content: @Composable () -> Unit) {
    val colors = if (dark) DarkColors else LightColors
    CompositionLocalProvider(
        LocalMatrixColors provides colors,
        LocalMatrixType provides matrixType(colors),
        content = content,
    )
}
