package com.pokegrader.scanner.data

import android.content.Context
import com.pokegrader.scanner.BuildConfig

object ServerPrefs {
    private const val PREFS_NAME = "pokegrader_scanner_prefs"
    private const val KEY_SERVER_URL = "server_url"

    fun defaultServerUrl(): String = normalizeServerUrl(BuildConfig.DEFAULT_SERVER_URL)

    fun getServerUrl(context: Context): String {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val saved = prefs.getString(KEY_SERVER_URL, null)
        val normalized = normalizeServerUrl(saved.orEmpty())
        return normalized.ifBlank { defaultServerUrl() }
    }

    fun saveServerUrl(context: Context, rawUrl: String): String {
        val normalized = normalizeServerUrl(rawUrl).ifBlank { defaultServerUrl() }
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_SERVER_URL, normalized)
            .apply()
        return normalized
    }

    fun resetServerUrl(context: Context): String {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .remove(KEY_SERVER_URL)
            .apply()
        return defaultServerUrl()
    }

    fun normalizeServerUrl(raw: String): String {
        var cleaned = raw.trim().trimEnd('/')
        if (cleaned.isEmpty()) return ""
        if (!cleaned.startsWith("http://", ignoreCase = true) &&
            !cleaned.startsWith("https://", ignoreCase = true)
        ) {
            cleaned = "https://$cleaned"
        }
        return cleaned
    }
}
