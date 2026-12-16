package com.pokegrader.scanner.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.MaterialExpressiveTheme
import androidx.compose.material3.MotionScheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

private val CollectorDarkColorScheme = darkColorScheme(
    primary = Color(0xFF93A8FF),
    onPrimary = Color(0xFF0A1D56),
    primaryContainer = Color(0xFF283E8C),
    onPrimaryContainer = Color(0xFFE0E6FF),
    secondary = Color(0xFFFFD166),
    onSecondary = Color(0xFF3E2900),
    secondaryContainer = Color(0xFF5A3F00),
    onSecondaryContainer = Color(0xFFFFE5A8),
    tertiary = Color(0xFF5CE1A6),
    onTertiary = Color(0xFF003824),
    tertiaryContainer = Color(0xFF005237),
    onTertiaryContainer = Color(0xFFA7F7D0),
    background = Color(0xFF0B0E17),
    onBackground = Color(0xFFF2F4FA),
    surface = Color(0xFF121726),
    onSurface = Color(0xFFF2F4FA),
    surfaceVariant = Color(0xFF1E263B),
    onSurfaceVariant = Color(0xFFB8C2DB),
    surfaceContainerLowest = Color(0xFF080B12),
    surfaceContainerLow = Color(0xFF121726),
    surfaceContainer = Color(0xFF171E30),
    surfaceContainerHigh = Color(0xFF1E263B),
    surfaceContainerHighest = Color(0xFF27314B),
    outline = Color(0xFF6B7796),
    outlineVariant = Color(0xFF35405C),
    error = Color(0xFFFF7A85),
    onError = Color(0xFF4D000B),
    errorContainer = Color(0xFF7D1622),
    onErrorContainer = Color(0xFFFFD9DC),
)

private val ExpressiveShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(18.dp),
    large = RoundedCornerShape(24.dp),
    extraLarge = RoundedCornerShape(32.dp),
)

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun PokeGraderScannerTheme(
    content: @Composable () -> Unit,
) {
    MaterialExpressiveTheme(
        colorScheme = CollectorDarkColorScheme,
        typography = Typography,
        shapes = ExpressiveShapes,
        motionScheme = MotionScheme.expressive(),
        content = content,
    )
}
