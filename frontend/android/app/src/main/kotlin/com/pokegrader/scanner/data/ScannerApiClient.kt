package com.pokegrader.scanner.data

import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject

data class HealthInfo(
    val status: String,
    val dbConnected: Boolean,
    val catalogCount: Int,
    val device: String,
)

data class CardMatch(
    val externalId: String,
    val name: String,
    val setName: String,
    val setCode: String,
    val cardNumber: String,
    val matchConfidence: Double,
    val rarity: String?,
    val isHolo: Boolean,
    val imageUrl: String,
    val priceRawUsd: Double?,
    val pricePsa9Usd: Double?,
    val pricePsa10Usd: Double?,
)

data class IdentifyResult(
    val matches: List<CardMatch>,
    val latencyMs: Double,
    val blurScore: Double,
    val glareRatio: Double,
    val device: String,
)

object ScannerApiClient {
    val httpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .addInterceptor { chain ->
            val req = chain.request().newBuilder()
                .header("bypass-tunnel-reminder", "true")
                .build()
            chain.proceed(req)
        }
        .build()

    suspend fun checkHealth(baseUrl: String): Result<HealthInfo> = withContext(Dispatchers.IO) {
        runCatching {
            val cleanBase = ServerPrefs.normalizeServerUrl(baseUrl)
            require(cleanBase.isNotBlank()) { "Укажите адрес сервера" }
            val request = Request.Builder()
                .url("$cleanBase/health")
                .get()
                .build()
            httpClient.newCall(request).execute().use { response ->
                val bodyStr = response.body?.string().orEmpty()
                if (!response.isSuccessful) {
                    throw IOException("HTTP ${response.code}: ${extractErrorMessage(bodyStr)}")
                }
                val json = JSONObject(bodyStr)
                HealthInfo(
                    status = json.optString("status", "unknown"),
                    dbConnected = json.optBoolean("db_connected", false),
                    catalogCount = json.optInt("catalog_count", 0),
                    device = json.optString("device", "unknown"),
                )
            }
        }
    }

    suspend fun identifyCard(
        baseUrl: String,
        jpegBytes: ByteArray,
        topK: Int = 3,
    ): Result<IdentifyResult> = withContext(Dispatchers.IO) {
        runCatching {
            val cleanBase = ServerPrefs.normalizeServerUrl(baseUrl)
            require(cleanBase.isNotBlank()) { "Укажите адрес сервера" }

            val fileBody = jpegBytes.toRequestBody("image/jpeg".toMediaType())
            val multipart = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart("file", "scan.jpg", fileBody)
                .build()

            val request = Request.Builder()
                .url("$cleanBase/api/v1/identify?top_k=$topK")
                .post(multipart)
                .build()

            httpClient.newCall(request).execute().use { response ->
                val bodyStr = response.body?.string().orEmpty()
                if (!response.isSuccessful) {
                    throw IOException("HTTP ${response.code}: ${extractErrorMessage(bodyStr)}")
                }
                parseIdentifyResult(bodyStr)
            }
        }
    }

    private fun parseIdentifyResult(bodyStr: String): IdentifyResult {
        val root = JSONObject(bodyStr)
        val arr = root.optJSONArray("matches")
        val matches = buildList {
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val item = arr.getJSONObject(i)
                    val card = item.getJSONObject("card")
                    add(
                        CardMatch(
                            externalId = card.getString("external_id"),
                            name = card.getString("name"),
                            setName = card.getString("set_name"),
                            setCode = item.optString("set_code", ""),
                            cardNumber = card.getString("card_number"),
                            matchConfidence = card.optDouble("match_confidence", 0.0),
                            rarity = item.optNullableString("rarity"),
                            isHolo = item.optBoolean("is_holo", false),
                            imageUrl = item.getString("image_url"),
                            priceRawUsd = item.optNullableDouble("price_raw_usd"),
                            pricePsa9Usd = item.optNullableDouble("price_psa9_usd"),
                            pricePsa10Usd = item.optNullableDouble("price_psa10_usd"),
                        )
                    )
                }
            }
        }
        return IdentifyResult(
            matches = matches,
            latencyMs = root.optDouble("latency_ms", 0.0),
            blurScore = root.optDouble("blur_score", 0.0),
            glareRatio = root.optDouble("glare_ratio", 0.0),
            device = root.optString("device", "unknown"),
        )
    }

    private fun extractErrorMessage(bodyStr: String): String {
        return runCatching {
            val json = JSONObject(bodyStr)
            json.optString("detail").ifBlank { bodyStr.take(160) }
        }.getOrDefault(bodyStr.take(160).ifBlank { "Нет ответа от сервера" })
    }

    private fun JSONObject.optNullableString(key: String): String? =
        if (isNull(key)) null else optString(key).takeIf { it.isNotBlank() }

    private fun JSONObject.optNullableDouble(key: String): Double? =
        if (isNull(key)) null else optDouble(key)
}
