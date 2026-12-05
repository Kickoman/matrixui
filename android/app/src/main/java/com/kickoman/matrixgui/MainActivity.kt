package com.kickoman.matrixgui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.kickoman.matrixgui.ui.MatrixGuiApp

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        // The frames in the design run edge to edge under the status bar and the
        // gesture pill; the app pads for the insets itself.
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            MatrixGuiApp()
        }
    }
}
