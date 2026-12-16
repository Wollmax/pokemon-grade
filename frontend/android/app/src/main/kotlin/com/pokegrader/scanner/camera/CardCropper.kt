package com.pokegrader.scanner.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.camera.core.ImageProxy
import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayOutputStream
import kotlin.math.max
import kotlin.math.roundToInt

data class CroppedCard(
    val previewBitmap: Bitmap,
    val jpegBytes: ByteArray,
)

object CardCropper {
    const val CARD_ASPECT_RATIO = 63f / 88f
    private const val MAX_OUTPUT_DIM = 640
    private const val JPEG_QUALITY = 82
    private const val SAFETY_MARGIN_FRACTION = 0.02f

    fun cropFromImageProxy(
        imageProxy: ImageProxy,
        previewWidth: Int,
        previewHeight: Int,
        guideLeft: Float,
        guideTop: Float,
        guideWidth: Float,
        guideHeight: Float,
    ): CroppedCard {
        val buffer = imageProxy.planes[0].buffer
        val rawBytes = ByteArray(buffer.remaining())
        buffer.get(rawBytes)

        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
            ?: error("Не удалось декодировать кадр камеры")
        val rotated = rotateBitmap(decoded, imageProxy.imageInfo.rotationDegrees)
        if (rotated !== decoded) {
            decoded.recycle()
        }

        val cropped = if (previewWidth > 0 && previewHeight > 0 && guideWidth > 0f && guideHeight > 0f) {
            cropUsingFillCenterMapping(
                bitmap = rotated,
                previewWidth = previewWidth.toFloat(),
                previewHeight = previewHeight.toFloat(),
                guideLeft = guideLeft,
                guideTop = guideTop,
                guideWidth = guideWidth,
                guideHeight = guideHeight,
            )
        } else {
            centerCardCrop(rotated)
        }
        if (cropped !== rotated) {
            rotated.recycle()
        }

        return finalizeCardBitmap(cropped)
    }

    fun prepareFromUri(context: Context, uri: Uri): CroppedCard {
        val rawBytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: error("Не удалось прочитать выбранное изображение")
        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
            ?: error("Файл не является корректным изображением")

        val orientation = runCatching {
            rawBytes.inputStream().use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL,
                )
            }
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

        val oriented = applyExifOrientation(decoded, orientation)
        if (oriented !== decoded) {
            decoded.recycle()
        }
        return finalizeCardBitmap(oriented)
    }

    private fun cropUsingFillCenterMapping(
        bitmap: Bitmap,
        previewWidth: Float,
        previewHeight: Float,
        guideLeft: Float,
        guideTop: Float,
        guideWidth: Float,
        guideHeight: Float,
    ): Bitmap {
        val bmpW = bitmap.width.toFloat()
        val bmpH = bitmap.height.toFloat()
        val scale = max(previewWidth / bmpW, previewHeight / bmpH)
        val scaledW = bmpW * scale
        val scaledH = bmpH * scale
        val offsetX = (scaledW - previewWidth) / 2f
        val offsetY = (scaledH - previewHeight) / 2f

        val marginX = guideWidth * SAFETY_MARGIN_FRACTION
        val marginY = guideHeight * SAFETY_MARGIN_FRACTION

        val leftPx = ((guideLeft - marginX + offsetX) / scale).roundToInt().coerceIn(0, bitmap.width - 2)
        val topPx = ((guideTop - marginY + offsetY) / scale).roundToInt().coerceIn(0, bitmap.height - 2)
        val rightPx = ((guideLeft + guideWidth + marginX + offsetX) / scale)
            .roundToInt()
            .coerceIn(leftPx + 1, bitmap.width)
        val bottomPx = ((guideTop + guideHeight + marginY + offsetY) / scale)
            .roundToInt()
            .coerceIn(topPx + 1, bitmap.height)

        return Bitmap.createBitmap(bitmap, leftPx, topPx, rightPx - leftPx, bottomPx - topPx)
    }

    private fun centerCardCrop(bitmap: Bitmap): Bitmap {
        val bmpW = bitmap.width
        val bmpH = bitmap.height
        val targetW: Int
        val targetH: Int
        if (bmpW.toFloat() / bmpH.toFloat() > CARD_ASPECT_RATIO) {
            targetH = (bmpH * 0.85f).roundToInt()
            targetW = (targetH * CARD_ASPECT_RATIO).roundToInt()
        } else {
            targetW = (bmpW * 0.85f).roundToInt()
            targetH = (targetW / CARD_ASPECT_RATIO).roundToInt()
        }
        val safeW = targetW.coerceIn(1, bmpW)
        val safeH = targetH.coerceIn(1, bmpH)
        val left = ((bmpW - safeW) / 2).coerceAtLeast(0)
        val top = ((bmpH - safeH) / 2).coerceAtLeast(0)
        return Bitmap.createBitmap(bitmap, left, top, safeW, safeH)
    }

    private fun finalizeCardBitmap(source: Bitmap): CroppedCard {
        val maxSide = max(source.width, source.height)
        val scaled = if (maxSide > MAX_OUTPUT_DIM) {
            val ratio = MAX_OUTPUT_DIM.toFloat() / maxSide.toFloat()
            val outW = (source.width * ratio).roundToInt().coerceAtLeast(1)
            val outH = (source.height * ratio).roundToInt().coerceAtLeast(1)
            Bitmap.createScaledBitmap(source, outW, outH, true).also {
                if (it !== source) source.recycle()
            }
        } else {
            source
        }

        val stream = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, stream)
        return CroppedCard(
            previewBitmap = scaled,
            jpegBytes = stream.toByteArray(),
        )
    }

    private fun rotateBitmap(bitmap: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return bitmap
        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.preScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.preScale(-1f, 1f)
            }
            else -> return bitmap
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }
}
