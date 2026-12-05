package com.kickoman.matrixgui.ui.kit

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.kickoman.matrixgui.ui.theme.MatrixTheme
import com.kickoman.matrixgui.ui.theme.Metrics
import com.kickoman.matrixgui.ui.theme.StrokeIcon

/**
 * The wireframe frame every card, figure and primary button wears: a square
 * hairline border plus the four "+" registration marks that straddle its
 * corners. `.blueprint` + four `<i class="corner">` in the design system.
 */
fun Modifier.blueprint(border: Color, mark: Color, marks: Boolean = true): Modifier = drawBehind {
    val hairline = Metrics.hairline.toPx()
    drawRect(color = border, style = Stroke(width = hairline))
    if (!marks) return@drawBehind

    val outside = Metrics.registrationOffset.toPx()
    val inside = (Metrics.registrationMark - Metrics.registrationOffset).toPx()
    val corners = listOf(
        Offset(0f, 0f),
        Offset(size.width, 0f),
        Offset(0f, size.height),
        Offset(size.width, size.height),
    )
    corners.forEach { corner ->
        drawLine(
            color = mark,
            start = Offset(corner.x, corner.y - outside),
            end = Offset(corner.x, corner.y + inside),
            strokeWidth = hairline,
        )
        drawLine(
            color = mark,
            start = Offset(corner.x - outside, corner.y),
            end = Offset(corner.x + inside, corner.y),
            strokeWidth = hairline,
        )
    }
}

@Composable
fun Modifier.blueprint(marks: Boolean = true): Modifier {
    val colors = MatrixTheme.colors
    val markColor = if (colors.dark) colors.textMuted else colors.text.copy(alpha = 0.55f)
    return blueprint(border = colors.divider, mark = markColor, marks = marks)
}

@Composable
fun Hairline(modifier: Modifier = Modifier, color: Color = MatrixTheme.colors.divider) {
    Box(modifier.fillMaxWidth().height(Metrics.hairline).background(color))
}

@Composable
fun PrimaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    minHeight: Dp = Metrics.touchTarget,
    enabled: Boolean = true,
) {
    val colors = MatrixTheme.colors
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    // Pressed states come from the accent ramp, one step past the base.
    val fill = when {
        !enabled -> colors.accent.copy(alpha = 0.45f)
        pressed -> colors.accentPressed
        else -> colors.accent
    }
    Box(
        modifier = modifier
            .defaultMinSize(minHeight = minHeight)
            .background(fill)
            .border(Metrics.hairline, colors.accent)
            .clickable(
                enabled = enabled,
                interactionSource = interaction,
                indication = null,
                onClick = onClick,
            )
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        BasicText(
            text = text,
            style = MatrixTheme.type.button.copy(color = colors.onAccent, textAlign = TextAlign.Center),
            maxLines = 1,
        )
    }
}

@Composable
fun SecondaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    minHeight: Dp = Metrics.touchTarget,
    enabled: Boolean = true,
) {
    val colors = MatrixTheme.colors
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    Box(
        modifier = modifier
            .defaultMinSize(minHeight = minHeight)
            .background(if (pressed) colors.text.copy(alpha = 0.14f) else Color.Transparent)
            .border(Metrics.hairline, colors.divider)
            .clickable(
                enabled = enabled,
                interactionSource = interaction,
                indication = null,
                onClick = onClick,
            )
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        BasicText(
            text = text,
            style = MatrixTheme.type.button.copy(
                color = if (enabled) colors.text else colors.textFaint,
                textAlign = TextAlign.Center,
            ),
            maxLines = 1,
        )
    }
}

@Composable
fun IconButtonBox(
    pathData: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    size: Dp = Metrics.iconButton,
    bordered: Boolean = true,
    tint: Color = MatrixTheme.colors.text,
    iconSize: Dp = 20.dp,
) {
    val colors = MatrixTheme.colors
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    Box(
        modifier = modifier
            .size(size)
            .background(if (pressed) colors.text.copy(alpha = 0.10f) else Color.Transparent)
            .then(if (bordered) Modifier.border(Metrics.hairline, colors.divider) else Modifier)
            .clickable(interactionSource = interaction, indication = null, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        StrokeIcon(pathData = pathData, color = tint, size = iconSize)
    }
}

/** The four-way control the Słovy and Funkcyi screens use. */
@Composable
fun Segmented(
    options: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = MatrixTheme.colors
    Row(modifier = modifier.border(Metrics.hairline, colors.divider)) {
        options.forEachIndexed { index, option ->
            val selected = index == selectedIndex
            Box(
                modifier = Modifier
                    .weight(1f)
                    .then(
                        if (index > 0) {
                            Modifier.drawBehind {
                                drawLine(
                                    color = colors.divider,
                                    start = Offset.Zero,
                                    end = Offset(0f, size.height),
                                    strokeWidth = Metrics.hairline.toPx(),
                                )
                            }
                        } else {
                            Modifier
                        }
                    )
                    .background(if (selected) colors.accent else Color.Transparent)
                    .clickable { onSelect(index) }
                    .padding(vertical = 10.dp),
                contentAlignment = Alignment.Center,
            ) {
                BasicText(
                    text = option,
                    style = MatrixTheme.type.body.copy(
                        color = if (selected) colors.onAccent else colors.text,
                        textAlign = TextAlign.Center,
                    ),
                    maxLines = 1,
                    overflow = TextOverflow.Clip,
                )
            }
        }
    }
}

@Composable
fun Tag(text: String, modifier: Modifier = Modifier, accent: Boolean = false, outline: Boolean = false) {
    val colors = MatrixTheme.colors
    val background = when {
        outline -> Color.Transparent
        accent -> colors.tagBg
        else -> colors.tagNeutralBg
    }
    val textColor = when {
        outline -> colors.accentStrong
        accent -> colors.tagText
        else -> colors.tagNeutralText
    }
    Box(
        modifier = modifier
            .background(background)
            .then(if (outline) Modifier.border(Metrics.hairline, colors.accent) else Modifier)
            .padding(horizontal = 10.dp, vertical = 3.dp),
    ) {
        BasicText(text = text, style = MatrixTheme.type.meta.copy(color = textColor), maxLines = 1)
    }
}

/** A `.field` + `.input` pair: caption above, hairline box below. */
@Composable
fun FieldBox(
    label: String,
    value: String,
    onValueChange: (String) -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    singleLine: Boolean = true,
) {
    val colors = MatrixTheme.colors
    Column(modifier = modifier) {
        BasicText(text = label, style = MatrixTheme.type.label)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .defaultMinSize(minHeight = 44.dp)
                .background(colors.canvas)
                .border(Metrics.hairline, colors.divider)
                .padding(horizontal = 10.dp, vertical = 6.dp),
            contentAlignment = Alignment.CenterStart,
        ) {
            BasicTextField(
                value = value,
                onValueChange = onValueChange,
                enabled = enabled,
                singleLine = singleLine,
                textStyle = MatrixTheme.type.body.copy(color = colors.text),
                cursorBrush = SolidColor(colors.accent),
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

/** The thin value bars the recogniser and the neighbour list use. */
@Composable
fun BarMeter(
    fraction: Float,
    modifier: Modifier = Modifier,
    height: Dp = 10.dp,
    color: Color = MatrixTheme.colors.accent,
    track: Color = MatrixTheme.colors.track,
) {
    Box(
        modifier = modifier
            .height(height)
            .background(track)
            .drawBehind {
                val clamped = fraction.coerceIn(0f, 1f)
                if (clamped > 0f) {
                    drawRect(color = color, size = size.copy(width = size.width * clamped))
                }
            }
    )
}

/** The screen header: title, subtitle and one trailing action. */
@Composable
fun TopBar(
    title: String,
    subtitle: String?,
    modifier: Modifier = Modifier,
    trailingIcon: String? = null,
    onTrailingClick: (() -> Unit)? = null,
) {
    val colors = MatrixTheme.colors
    Column(modifier = modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 16.dp, end = 16.dp, top = 10.dp, bottom = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                BasicText(text = title, style = MatrixTheme.type.screenTitle, maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (subtitle != null) {
                    BasicText(text = subtitle, style = MatrixTheme.type.screenSubtitle, maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
            if (trailingIcon != null && onTrailingClick != null) {
                IconButtonBox(pathData = trailingIcon, onClick = onTrailingClick, tint = colors.text)
            }
        }
        Hairline()
    }
}

@Composable
fun SectionCaption(left: String, right: String?, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, top = 10.dp, bottom = 6.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        BasicText(text = left, style = MatrixTheme.type.meta)
        if (right != null) {
            BasicText(text = right, style = MatrixTheme.type.meta)
        }
    }
}
