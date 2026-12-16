package com.pokegrader.scanner.ui

import android.Manifest
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.view.MotionEvent
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentPaste
import androidx.compose.material.icons.rounded.FlashOff
import androidx.compose.material.icons.rounded.FlashOn
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularWavyProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.IconToggleButton
import androidx.compose.material3.LinearWavyProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.ProgressIndicatorDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import coil.ImageLoader
import coil.compose.AsyncImage
import com.pokegrader.scanner.camera.CardCropper
import com.pokegrader.scanner.camera.CroppedCard
import com.pokegrader.scanner.data.CardMatch
import com.pokegrader.scanner.data.HealthInfo
import com.pokegrader.scanner.data.IdentifyResult
import com.pokegrader.scanner.data.ScannerApiClient
import com.pokegrader.scanner.data.ServerPrefs
import java.net.URI
import java.util.Locale
import kotlin.math.min
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private sealed interface ConnectionState {
    data object Checking : ConnectionState
    data class Online(val health: HealthInfo) : ConnectionState
    data class Offline(val reason: String) : ConnectionState
}

private sealed interface ScanState {
    data object Ready : ScanState
    data class Identifying(val croppedBitmap: Bitmap) : ScanState
    data class Matched(
        val croppedBitmap: Bitmap,
        val result: IdentifyResult,
    ) : ScanState
    data class Failed(
        val croppedBitmap: Bitmap?,
        val message: String,
    ) : ScanState
}

private data class GuideGeometry(
    val previewWidth: Int = 0,
    val previewHeight: Int = 0,
    val left: Float = 0f,
    val top: Float = 0f,
    val width: Float = 0f,
    val height: Float = 0f,
)

@OptIn(ExperimentalMaterial3ExpressiveApi::class, ExperimentalMaterial3Api::class)
@Composable
fun ScannerScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val imageLoader = remember(context) {
        ImageLoader.Builder(context)
            .okHttpClient(ScannerApiClient.httpClient)
            .crossfade(true)
            .build()
    }

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { granted ->
        hasCameraPermission = granted
    }

    var serverUrl by remember { mutableStateOf(ServerPrefs.getServerUrl(context)) }
    var connectionState by remember { mutableStateOf<ConnectionState>(ConnectionState.Checking) }
    var scanState by remember { mutableStateOf<ScanState>(ScanState.Ready) }
    var showSettingsDialog by remember { mutableStateOf(false) }
    var torchEnabled by remember { mutableStateOf(false) }

    fun refreshConnection(targetUrl: String = serverUrl) {
        scope.launch {
            connectionState = ConnectionState.Checking
            val res = ScannerApiClient.checkHealth(targetUrl)
            connectionState = res.fold(
                onSuccess = { ConnectionState.Online(it) },
                onFailure = { ConnectionState.Offline(it.message ?: "Сервер недоступен") },
            )
        }
    }

    LaunchedEffect(serverUrl) {
        refreshConnection(serverUrl)
    }

    fun submitCroppedCard(cropped: CroppedCard) {
        scanState = ScanState.Identifying(cropped.previewBitmap)
        scope.launch {
            val res = ScannerApiClient.identifyCard(
                baseUrl = serverUrl,
                jpegBytes = cropped.jpegBytes,
                topK = 3,
            )
            scanState = res.fold(
                onSuccess = { result ->
                    if (result.matches.isEmpty()) {
                        ScanState.Failed(
                            croppedBitmap = cropped.previewBitmap,
                            message = "Совпадений в каталоге не найдено",
                        )
                    } else {
                        ScanState.Matched(
                            croppedBitmap = cropped.previewBitmap,
                            result = result,
                        )
                    }
                },
                onFailure = { err ->
                    ScanState.Failed(
                        croppedBitmap = cropped.previewBitmap,
                        message = err.message ?: "Ошибка запроса к серверу",
                    )
                },
            )
        }
    }

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) {
            scope.launch {
                val prepared = withContext(Dispatchers.Default) {
                    runCatching { CardCropper.prepareFromUri(context, uri) }
                }
                prepared.fold(
                    onSuccess = { submitCroppedCard(it) },
                    onFailure = { err ->
                        Toast.makeText(
                            context,
                            err.message ?: "Не удалось открыть фото",
                            Toast.LENGTH_SHORT,
                        ).show()
                    },
                )
            }
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background),
    ) {
        if (!hasCameraPermission) {
            PermissionGateContent(
                onRequestPermission = { permissionLauncher.launch(Manifest.permission.CAMERA) },
                onPickFromGallery = {
                    galleryLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                    )
                },
                onOpenSettings = { showSettingsDialog = true },
            )
        } else {
            CameraScannerViewport(
                torchEnabled = torchEnabled,
                isBusy = scanState is ScanState.Identifying,
                onToggleTorch = { torchEnabled = it },
                onPickFromGallery = {
                    galleryLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                    )
                },
                onCaptured = { cropped -> submitCroppedCard(cropped) },
                onCaptureError = { msg ->
                    Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                },
                topContent = {
                    TopStatusPill(
                        serverUrl = serverUrl,
                        connectionState = connectionState,
                        onRefreshClick = { refreshConnection() },
                        onSettingsClick = { showSettingsDialog = true },
                    )
                },
            )
        }

        when (val state = scanState) {
            is ScanState.Identifying -> {
                IdentifyingOverlay(previewBitmap = state.croppedBitmap)
            }
            is ScanState.Failed -> {
                ErrorOverlay(
                    previewBitmap = state.croppedBitmap,
                    message = state.message,
                    onRetry = { scanState = ScanState.Ready },
                    onOpenSettings = { showSettingsDialog = true },
                )
            }
            is ScanState.Matched -> Unit
            ScanState.Ready -> Unit
        }

        AnimatedVisibility(
            visible = scanState is ScanState.Matched,
            enter = fadeIn() + scaleIn(
                initialScale = 0.92f,
                animationSpec = MaterialTheme.motionScheme.defaultSpatialSpec(),
            ),
            exit = fadeOut() + scaleOut(
                targetScale = 0.94f,
                animationSpec = MaterialTheme.motionScheme.fastSpatialSpec(),
            ),
        ) {
            val matched = scanState as? ScanState.Matched
            if (matched != null) {
                MatchResultOverlay(
                    serverUrl = serverUrl,
                    imageLoader = imageLoader,
                    croppedBitmap = matched.croppedBitmap,
                    result = matched.result,
                    onScanNext = { scanState = ScanState.Ready },
                )
            }
        }
    }

    if (showSettingsDialog) {
        ServerSettingsDialog(
            initialUrl = serverUrl,
            onDismiss = { showSettingsDialog = false },
            onSave = { newUrl ->
                serverUrl = ServerPrefs.saveServerUrl(context, newUrl)
                showSettingsDialog = false
            },
            onReset = {
                ServerPrefs.resetServerUrl(context)
            },
        )
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun PermissionGateContent(
    onRequestPermission: () -> Unit,
    onPickFromGallery: () -> Unit,
    onOpenSettings: () -> Unit,
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(24.dp),
    ) {
        IconButton(
            onClick = onOpenSettings,
            shapes = IconButtonDefaults.shapes(),
            modifier = Modifier.align(Alignment.TopEnd),
        ) {
            Icon(Icons.Rounded.Settings, contentDescription = "Настройки сервера")
        }

        Card(
            modifier = Modifier
                .align(Alignment.Center)
                .fillMaxWidth(),
            shape = MaterialTheme.shapes.extraLarge,
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            ),
        ) {
            Column(
                modifier = Modifier.padding(28.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                Surface(
                    shape = CircleShape,
                    color = MaterialTheme.colorScheme.primaryContainer,
                    modifier = Modifier.size(72.dp),
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Rounded.CameraAlt,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.size(36.dp),
                        )
                    }
                }
                Text(
                    text = "PokeGrader Scanner",
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center,
                )
                Text(
                    text = "Разрешите доступ к камере, чтобы наводить карту в рамку 63×88 мм и мгновенно сверять её с базой из 20 906 карт.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center,
                )
                Button(
                    onClick = onRequestPermission,
                    shapes = ButtonDefaults.shapes(),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Разрешить камеру")
                }
                OutlinedButton(
                    onClick = onPickFromGallery,
                    shapes = ButtonDefaults.shapes(),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Icon(Icons.Rounded.PhotoLibrary, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("Выбрать фото из галереи")
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun CameraScannerViewport(
    torchEnabled: Boolean,
    isBusy: Boolean,
    onToggleTorch: (Boolean) -> Unit,
    onPickFromGallery: () -> Unit,
    onCaptured: (CroppedCard) -> Unit,
    onCaptureError: (String) -> Unit,
    topContent: @Composable () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var guideGeometry by remember { mutableStateOf(GuideGeometry()) }
    var boundCamera by remember { mutableStateOf<Camera?>(null) }
    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
            .build()
    }
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }

    LaunchedEffect(torchEnabled, boundCamera) {
        boundCamera?.cameraControl?.enableTorch(torchEnabled)
    }

    DisposableEffect(lifecycleOwner) {
        val future = ProcessCameraProvider.getInstance(context)
        val executor = ContextCompat.getMainExecutor(context)
        future.addListener(
            {
                runCatching {
                    val provider = future.get()
                    val preview = Preview.Builder().build().apply {
                        surfaceProvider = previewView.surfaceProvider
                    }
                    provider.unbindAll()
                    val camera = provider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        imageCapture,
                    )
                    boundCamera = camera
                    camera.cameraControl.enableTorch(torchEnabled)
                }.onFailure { err ->
                    onCaptureError("Ошибка камеры: ${err.message}")
                }
            },
            executor,
        )
        onDispose {
            runCatching { future.get().unbindAll() }
        }
    }

    val captureInteractionSource = remember { MutableInteractionSource() }
    val isCapturePressed by captureInteractionSource.collectIsPressedAsState()
    val captureScale by animateFloatAsState(
        targetValue = if (isCapturePressed) 0.92f else 1f,
        animationSpec = MaterialTheme.motionScheme.fastSpatialSpec(),
        label = "captureButtonScale",
    )

    Box(modifier = Modifier.fillMaxSize()) {
        AndroidView(
            factory = {
                previewView.apply {
                    setOnTouchListener { _, event ->
                        if (event.action == MotionEvent.ACTION_UP) {
                            val point = meteringPointFactory.createPoint(event.x, event.y)
                            val action = FocusMeteringAction.Builder(point).build()
                            boundCamera?.cameraControl?.startFocusAndMetering(action)
                        }
                        true
                    }
                }
            },
            modifier = Modifier
                .fillMaxSize()
                .onSizeChanged { size ->
                    guideGeometry = computeGuideGeometry(size.width, size.height)
                },
        )

        CardGuideOverlay(
            geometry = guideGeometry,
            modifier = Modifier.fillMaxSize(),
        )

        Box(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp),
        ) {
            topContent()
        }

        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Surface(
                color = Color(0xAA0B0E17),
                shape = RoundedCornerShape(999.dp),
            ) {
                Text(
                    text = "Поместите карту в рамку • тёмный фон без блика",
                    style = MaterialTheme.typography.labelMedium,
                    color = Color.White,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp),
                )
            }

            Surface(
                color = Color(0xD9121726),
                shape = RoundedCornerShape(32.dp),
                border = BorderStroke(1.dp, Color(0x33FFFFFF)),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    FilledTonalIconButton(
                        onClick = onPickFromGallery,
                        enabled = !isBusy,
                        shapes = IconButtonDefaults.shapes(),
                        modifier = Modifier.size(52.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.PhotoLibrary,
                            contentDescription = "Выбрать из галереи",
                        )
                    }

                    Button(
                        onClick = {
                            if (isBusy) return@Button
                            val geom = guideGeometry
                            imageCapture.takePicture(
                                ContextCompat.getMainExecutor(context),
                                object : ImageCapture.OnImageCapturedCallback() {
                                    override fun onCaptureSuccess(image: ImageProxy) {
                                        scope.launch {
                                            val result = withContext(Dispatchers.Default) {
                                                runCatching {
                                                    CardCropper.cropFromImageProxy(
                                                        imageProxy = image,
                                                        previewWidth = geom.previewWidth,
                                                        previewHeight = geom.previewHeight,
                                                        guideLeft = geom.left,
                                                        guideTop = geom.top,
                                                        guideWidth = geom.width,
                                                        guideHeight = geom.height,
                                                    )
                                                }.also {
                                                    image.close()
                                                }
                                            }
                                            result.fold(
                                                onSuccess = onCaptured,
                                                onFailure = { err ->
                                                    onCaptureError(
                                                        err.message ?: "Ошибка обработки кадра"
                                                    )
                                                },
                                            )
                                        }
                                    }

                                    override fun onError(exception: ImageCaptureException) {
                                        onCaptureError("Сбой съёмки: ${exception.message}")
                                    }
                                },
                            )
                        },
                        enabled = !isBusy,
                        shapes = ButtonDefaults.shapes(),
                        interactionSource = captureInteractionSource,
                        contentPadding = PaddingValues(horizontal = 24.dp, vertical = 14.dp),
                        modifier = Modifier
                            .heightIn(min = 56.dp)
                            .graphicsLayer {
                                scaleX = captureScale
                                scaleY = captureScale
                            },
                    ) {
                        Icon(Icons.Rounded.CameraAlt, contentDescription = null)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = "Сканировать",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }

                    IconToggleButton(
                        checked = torchEnabled,
                        onCheckedChange = onToggleTorch,
                        shapes = IconButtonDefaults.toggleableShapes(),
                        modifier = Modifier.size(52.dp),
                    ) {
                        Icon(
                            imageVector = if (torchEnabled) Icons.Rounded.FlashOn else Icons.Rounded.FlashOff,
                            contentDescription = if (torchEnabled) "Выключить вспышку" else "Включить вспышку",
                        )
                    }
                }
            }
        }
    }
}

private fun computeGuideGeometry(previewWidth: Int, previewHeight: Int): GuideGeometry {
    if (previewWidth <= 0 || previewHeight <= 0) return GuideGeometry()
    val w = previewWidth.toFloat()
    val h = previewHeight.toFloat()
    val maxCardW = w * 0.78f
    val maxCardH = h * 0.56f
    val cardW = min(maxCardW, maxCardH * CardCropper.CARD_ASPECT_RATIO)
    val cardH = cardW / CardCropper.CARD_ASPECT_RATIO
    val left = (w - cardW) / 2f
    val top = (h * 0.46f) - (cardH / 2f)
    return GuideGeometry(
        previewWidth = previewWidth,
        previewHeight = previewHeight,
        left = left,
        top = top.coerceAtLeast(h * 0.12f),
        width = cardW,
        height = cardH,
    )
}

@Composable
private fun CardGuideOverlay(
    geometry: GuideGeometry,
    modifier: Modifier = Modifier,
) {
    val bracketColor = MaterialTheme.colorScheme.secondary
    val outlineColor = Color(0x66FFFFFF)

    Canvas(modifier = modifier) {
        if (geometry.width <= 0f || geometry.height <= 0f) return@Canvas

        val rect = Rect(
            left = geometry.left,
            top = geometry.top,
            right = geometry.left + geometry.width,
            bottom = geometry.top + geometry.height,
        )
        val radius = 26.dp.toPx()

        val scrimPath = Path().apply {
            fillType = PathFillType.EvenOdd
            addRect(Rect(0f, 0f, size.width, size.height))
            addRoundRect(RoundRect(rect, CornerRadius(radius, radius)))
        }
        drawPath(path = scrimPath, color = Color(0x88070910))

        drawRoundRect(
            color = outlineColor,
            topLeft = rect.topLeft,
            size = Size(rect.width, rect.height),
            cornerRadius = CornerRadius(radius, radius),
            style = Stroke(width = 1.5.dp.toPx()),
        )

        val cornerLen = min(rect.width, rect.height) * 0.14f
        val stroke = Stroke(width = 4.dp.toPx(), cap = StrokeCap.Round)

        // Top-left
        drawLine(bracketColor, Offset(rect.left, rect.top + cornerLen), Offset(rect.left, rect.top + radius * 0.4f), stroke.width, StrokeCap.Round)
        drawLine(bracketColor, Offset(rect.left + radius * 0.4f, rect.top), Offset(rect.left + cornerLen, rect.top), stroke.width, StrokeCap.Round)
        // Top-right
        drawLine(bracketColor, Offset(rect.right - cornerLen, rect.top), Offset(rect.right - radius * 0.4f, rect.top), stroke.width, StrokeCap.Round)
        drawLine(bracketColor, Offset(rect.right, rect.top + radius * 0.4f), Offset(rect.right, rect.top + cornerLen), stroke.width, StrokeCap.Round)
        // Bottom-left
        drawLine(bracketColor, Offset(rect.left, rect.bottom - cornerLen), Offset(rect.left, rect.bottom - radius * 0.4f), stroke.width, StrokeCap.Round)
        drawLine(bracketColor, Offset(rect.left + radius * 0.4f, rect.bottom), Offset(rect.left + cornerLen, rect.bottom), stroke.width, StrokeCap.Round)
        // Bottom-right
        drawLine(bracketColor, Offset(rect.right - cornerLen, rect.bottom), Offset(rect.right - radius * 0.4f, rect.bottom), stroke.width, StrokeCap.Round)
        drawLine(bracketColor, Offset(rect.right, rect.bottom - radius * 0.4f), Offset(rect.right, rect.bottom - cornerLen), stroke.width, StrokeCap.Round)
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun TopStatusPill(
    serverUrl: String,
    connectionState: ConnectionState,
    onRefreshClick: () -> Unit,
    onSettingsClick: () -> Unit,
) {
    val hostText = remember(serverUrl) {
        runCatching { URI(serverUrl).host ?: serverUrl }.getOrDefault(serverUrl)
    }
    val (dotColor, statusText) = when (connectionState) {
        ConnectionState.Checking -> MaterialTheme.colorScheme.secondary to "Проверка $hostText…"
        is ConnectionState.Online -> MaterialTheme.colorScheme.tertiary to
            "${connectionState.health.catalogCount} карт • ${connectionState.health.device.uppercase(Locale.ROOT)}"
        is ConnectionState.Offline -> MaterialTheme.colorScheme.error to "Нет связи ($hostText)"
    }

    Surface(
        color = Color(0xD9121726),
        shape = RoundedCornerShape(999.dp),
        border = BorderStroke(1.dp, Color(0x33FFFFFF)),
    ) {
        Row(
            modifier = Modifier.padding(start = 14.dp, end = 6.dp, top = 4.dp, bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(10.dp)
                    .clip(CircleShape)
                    .background(dotColor),
            )
            Column(
                modifier = Modifier
                    .weight(1f, fill = false)
                    .clickable(onClick = onRefreshClick),
            ) {
                Text(
                    text = statusText,
                    style = MaterialTheme.typography.labelLarge,
                    color = Color.White,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            IconButton(
                onClick = onRefreshClick,
                shapes = IconButtonDefaults.shapes(),
                modifier = Modifier.size(36.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.Refresh,
                    contentDescription = "Проверить соединение",
                    tint = Color.White,
                    modifier = Modifier.size(18.dp),
                )
            }
            IconButton(
                onClick = onSettingsClick,
                shapes = IconButtonDefaults.shapes(),
                modifier = Modifier.size(36.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.Settings,
                    contentDescription = "Адрес сервера",
                    tint = Color.White,
                    modifier = Modifier.size(18.dp),
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun IdentifyingOverlay(previewBitmap: Bitmap) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xCC070910))
            .padding(24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Card(
            shape = MaterialTheme.shapes.extraLarge,
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            ),
        ) {
            Column(
                modifier = Modifier.padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                Image(
                    bitmap = previewBitmap.asImageBitmap(),
                    contentDescription = "Отправленный скан",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .height(200.dp)
                        .clip(RoundedCornerShape(14.dp)),
                )
                CircularWavyProgressIndicator(modifier = Modifier.size(56.dp))
                Text(
                    text = "Ищем карту в DINOv2 + pgvector…",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ErrorOverlay(
    previewBitmap: Bitmap?,
    message: String,
    onRetry: () -> Unit,
    onOpenSettings: () -> Unit,
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xCC070910))
            .padding(24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Card(
            shape = MaterialTheme.shapes.extraLarge,
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            ),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(
                modifier = Modifier.padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                if (previewBitmap != null) {
                    Image(
                        bitmap = previewBitmap.asImageBitmap(),
                        contentDescription = null,
                        modifier = Modifier
                            .height(140.dp)
                            .clip(RoundedCornerShape(12.dp)),
                    )
                }
                Icon(
                    imageVector = Icons.Rounded.WarningAmber,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.error,
                    modifier = Modifier.size(36.dp),
                )
                Text(
                    text = "Не удалось распознать",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = message,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    OutlinedButton(
                        onClick = onOpenSettings,
                        shapes = ButtonDefaults.shapes(),
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Сервер")
                    }
                    Button(
                        onClick = onRetry,
                        shapes = ButtonDefaults.shapes(),
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Повторить")
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun MatchResultOverlay(
    serverUrl: String,
    imageLoader: ImageLoader,
    croppedBitmap: Bitmap,
    result: IdentifyResult,
    onScanNext: () -> Unit,
) {
    var selectedIdx by remember(result) { mutableIntStateOf(0) }
    val selectedMatch = result.matches.getOrElse(selectedIdx) { result.matches.first() }
    val confidenceFloat = selectedMatch.matchConfidence.toFloat().coerceIn(0f, 1f)
    val animatedConfidence by animateFloatAsState(
        targetValue = confidenceFloat,
        animationSpec = ProgressIndicatorDefaults.ProgressAnimationSpec,
        label = "matchConfidence",
    )
    val lowQuality = result.blurScore < 60.0 || result.glareRatio > 0.12

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color(0xDC06080E))
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(16.dp),
    ) {
        Card(
            shape = MaterialTheme.shapes.extraLarge,
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.surfaceContainer,
            ),
            modifier = Modifier
                .fillMaxSize()
                .align(Alignment.Center),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.CheckCircle,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.tertiary,
                        )
                        Text(
                            text = if (selectedIdx == 0) "Лучшее совпадение" else "Кандидат #${selectedIdx + 1}",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Surface(
                            color = MaterialTheme.colorScheme.surfaceContainerHighest,
                            shape = RoundedCornerShape(999.dp),
                        ) {
                            Text(
                                text = "${result.latencyMs.toInt()} мс",
                                style = MaterialTheme.typography.labelMedium,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                        IconButton(
                            onClick = onScanNext,
                            shapes = IconButtonDefaults.shapes(),
                            modifier = Modifier.size(36.dp),
                        ) {
                            Icon(Icons.Rounded.Close, contentDescription = "Закрыть")
                        }
                    }
                }

                Column(
                    modifier = Modifier
                        .weight(1f)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        Column(
                            modifier = Modifier.weight(1f),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Text(
                                text = "Ваш скан",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Image(
                                bitmap = croppedBitmap.asImageBitmap(),
                                contentDescription = "Ваш скан",
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .aspectRatio(CardCropper.CARD_ASPECT_RATIO)
                                    .clip(RoundedCornerShape(14.dp)),
                            )
                        }

                        Column(
                            modifier = Modifier.weight(1f),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Text(
                                text = "Эталон каталога",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            AsyncImage(
                                model = "$serverUrl${selectedMatch.imageUrl}",
                                imageLoader = imageLoader,
                                contentDescription = selectedMatch.name,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .aspectRatio(CardCropper.CARD_ASPECT_RATIO)
                                    .clip(RoundedCornerShape(14.dp))
                                    .background(MaterialTheme.colorScheme.surfaceContainerHighest),
                            )
                        }
                    }

                    Text(
                        text = selectedMatch.name,
                        style = MaterialTheme.typography.headlineSmall,
                        fontWeight = FontWeight.Bold,
                    )
                    Text(
                        text = "${selectedMatch.setName} (${selectedMatch.setCode}) • #${selectedMatch.cardNumber}",
                        style = MaterialTheme.typography.bodyLarge,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        selectedMatch.rarity?.let { rarity ->
                            AssistChip(
                                onClick = {},
                                label = { Text(rarity) },
                            )
                        }
                        if (selectedMatch.isHolo) {
                            AssistChip(
                                onClick = {},
                                leadingIcon = {
                                    Icon(
                                        imageVector = Icons.Rounded.AutoAwesome,
                                        contentDescription = null,
                                        modifier = Modifier.size(16.dp),
                                    )
                                },
                                label = { Text("Holo") },
                            )
                        }
                    }

                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = "Уверенность совпадения",
                                style = MaterialTheme.typography.labelLarge,
                            )
                            Text(
                                text = String.format(Locale.US, "%.1f%%", confidenceFloat * 100f),
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.tertiary,
                            )
                        }
                        LinearWavyProgressIndicator(
                            progress = { animatedConfidence },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(12.dp),
                        )
                    }

                    if (lowQuality) {
                        Surface(
                            color = MaterialTheme.colorScheme.secondaryContainer,
                            shape = MaterialTheme.shapes.medium,
                        ) {
                            Row(
                                modifier = Modifier.padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.WarningAmber,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.onSecondaryContainer,
                                )
                                Text(
                                    text = "Слабая резкость или сильный блик (резкость ${result.blurScore.toInt()}, блик ${(result.glareRatio * 100).toInt()}%). Попробуйте переснять без прямого света.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                                )
                            }
                        }
                    }

                    if (result.matches.size > 1) {
                        Text(
                            text = "Другие похожие карты",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                        )
                        result.matches.forEachIndexed { idx, candidate ->
                            CandidateRow(
                                index = idx,
                                candidate = candidate,
                                selected = idx == selectedIdx,
                                onClick = { selectedIdx = idx },
                            )
                        }
                    }
                }

                Button(
                    onClick = onScanNext,
                    shapes = ButtonDefaults.shapes(),
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 52.dp),
                ) {
                    Icon(Icons.Rounded.CameraAlt, contentDescription = null)
                    Spacer(Modifier.width(8.dp))
                    Text("Сканировать ещё")
                }
            }
        }
    }
}

@Composable
private fun CandidateRow(
    index: Int,
    candidate: CardMatch,
    selected: Boolean,
    onClick: () -> Unit,
) {
    Surface(
        onClick = onClick,
        shape = MaterialTheme.shapes.medium,
        color = if (selected) {
            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
        } else {
            MaterialTheme.colorScheme.surfaceContainerHigh
        },
        border = if (selected) {
            BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary)
        } else {
            null
        },
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "#${index + 1} ${candidate.name}",
                    style = MaterialTheme.typography.bodyMedium,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = "${candidate.setName} • #${candidate.cardNumber}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Spacer(Modifier.width(8.dp))
            Text(
                text = String.format(Locale.US, "%.1f%%", candidate.matchConfidence * 100.0),
                style = MaterialTheme.typography.labelLarge,
                fontWeight = FontWeight.Bold,
                color = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface,
            )
        }
    }
}

@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
private fun ServerSettingsDialog(
    initialUrl: String,
    onDismiss: () -> Unit,
    onSave: (String) -> Unit,
    onReset: () -> String,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var urlInput by remember(initialUrl) { mutableStateOf(initialUrl) }
    var testing by remember { mutableStateOf(false) }
    var testMessage by remember { mutableStateOf<String?>(null) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Адрес сервера") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(
                    text = "Вставьте HTTPS-ссылку туннеля или локальный адрес ПК в Wi-Fi.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                OutlinedTextField(
                    value = urlInput,
                    onValueChange = { urlInput = it },
                    singleLine = true,
                    label = { Text("Server URL") },
                    modifier = Modifier.fillMaxWidth(),
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    TextButton(
                        onClick = {
                            val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                            val clipText = cm?.primaryClip?.getItemAt(0)?.text?.toString().orEmpty().trim()
                            if (clipText.isNotEmpty()) {
                                urlInput = clipText
                            }
                        },
                    ) {
                        Icon(
                            Icons.Rounded.ContentPaste,
                            contentDescription = null,
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(Modifier.width(4.dp))
                        Text("Вставить")
                    }
                    TextButton(
                        onClick = {
                            urlInput = onReset()
                            testMessage = null
                        },
                    ) {
                        Text("Сбросить")
                    }
                    Spacer(Modifier.weight(1f))
                    FilledTonalButton(
                        onClick = {
                            scope.launch {
                                testing = true
                                testMessage = null
                                val res = ScannerApiClient.checkHealth(urlInput)
                                testing = false
                                testMessage = res.fold(
                                    onSuccess = {
                                        "OK: ${it.catalogCount} карт (${it.device})"
                                    },
                                    onFailure = {
                                        "Ошибка: ${it.message}"
                                    },
                                )
                            }
                        },
                        shapes = ButtonDefaults.shapes(),
                        enabled = !testing,
                    ) {
                        Text("Тест")
                    }
                }
                if (testing) {
                    LinearWavyProgressIndicator(modifier = Modifier.fillMaxWidth())
                }
                testMessage?.let { msg ->
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.bodySmall,
                        color = if (msg.startsWith("OK")) {
                            MaterialTheme.colorScheme.tertiary
                        } else {
                            MaterialTheme.colorScheme.error
                        },
                    )
                }
            }
        },
        confirmButton = {
            Button(
                onClick = { onSave(urlInput) },
                shapes = ButtonDefaults.shapes(),
            ) {
                Text("Сохранить")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Отмена")
            }
        },
    )
}
