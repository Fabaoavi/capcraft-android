package io.github.artcraftandroid.capcraft.captions

import android.content.Context
import io.github.artcraftandroid.capcraft.core.CaptionTrackConfig
import org.json.JSONObject

/** Role of a caption clip inside a bilingual (or monolingual) project. */
enum class CaptionRole { PRIMARY, SECONDARY }

/** Parsed snapshot of `timeline.extra["capcraftCaptionTracks"]`. */
data class CaptionTracksInfo(
    val bilingual: Boolean,
    val primaryLang: String,
    val primaryTrackId: String,
    val primaryIds: List<String>,
    val primaryOffsetY: Double,
    val secondaryLang: String?,
    val secondaryTrackId: String?,
    val secondaryIds: List<String>,
    val secondaryOffsetY: Double?,
    val pairs: List<Pair<String, String>>,
) {
    private val primarySet: Set<String> = primaryIds.toSet()
    private val secondarySet: Set<String> = secondaryIds.toSet()

    fun roleOf(clipId: String): CaptionRole? = when (clipId) {
        in primarySet -> CaptionRole.PRIMARY
        in secondarySet -> CaptionRole.SECONDARY
        else -> null
    }

    fun langOf(clipId: String): String? = when (roleOf(clipId)) {
        CaptionRole.PRIMARY -> primaryLang
        CaptionRole.SECONDARY -> secondaryLang
        null -> null
    }

    fun idsForRole(role: CaptionRole): List<String> = when (role) {
        CaptionRole.PRIMARY -> primaryIds
        CaptionRole.SECONDARY -> secondaryIds
    }

    companion object {
        const val EXTRA_KEY = "capcraftCaptionTracks"

        fun parse(raw: String?): CaptionTracksInfo? {
            if (raw.isNullOrBlank()) return null
            return runCatching {
                val obj = JSONObject(raw)
                val p = obj.optJSONObject("primary") ?: return null
                val s = obj.optJSONObject("secondary")
                fun ids(o: JSONObject?): List<String> {
                    val arr = o?.optJSONArray("clipIds") ?: return emptyList()
                    return (0 until arr.length()).mapNotNull { arr.optString(it).takeIf(String::isNotBlank) }
                }
                val pairsArr = obj.optJSONArray("pairs")
                val pairs = buildList {
                    if (pairsArr != null) {
                        for (i in 0 until pairsArr.length()) {
                            val item = pairsArr.optJSONObject(i) ?: continue
                            val pid = item.optString("primaryId")
                            val sid = item.optString("secondaryId")
                            if (pid.isNotBlank() && sid.isNotBlank()) add(pid to sid)
                        }
                    }
                }
                CaptionTracksInfo(
                    bilingual = obj.optBoolean("bilingual", false) && s != null && ids(s).isNotEmpty(),
                    primaryLang = p.optString("lang", "pt"),
                    primaryTrackId = p.optString("trackId", ""),
                    primaryIds = ids(p),
                    primaryOffsetY = p.optDouble("offsetY", 0.26),
                    secondaryLang = s?.optString("lang")?.takeIf(String::isNotBlank),
                    secondaryTrackId = s?.optString("trackId")?.takeIf(String::isNotBlank),
                    secondaryIds = ids(s),
                    secondaryOffsetY = if (s != null && s.has("offsetY")) s.optDouble("offsetY", 0.36) else null,
                    pairs = pairs,
                )
            }.getOrNull()
        }
    }
}

/**
 * Editable visual and layout settings for one caption language.
 * Saved per language code so Portuguese, English and every additional language keep
 * their own independent look and screen placement across projects.
 */
data class LanguageCaptionStyle(
    val lookName: String = "Outline",
    val fontFamily: String = "Inter",
    val fontSize: Float = 0.034f,
    val fontWeight: Int = 700,
    val italic: Boolean = false,
    val color: String = "#ffffff",
    val strokeWidth: Float = 0.004f,
    val strokeColor: String = "#000000",
    val background: String = "",
    val shadow: Boolean = false,
    val offsetY: Float = 0.26f,
    val maxWords: Int = 6,
) {
    fun toTrackConfig(lang: String): CaptionTrackConfig = CaptionTrackConfig(
        lang = lang,
        fontFamily = fontFamily,
        fontSize = fontSize.toDouble(),
        fontWeight = fontWeight.toDouble(),
        italic = italic,
        color = color,
        strokeWidth = strokeWidth.toDouble(),
        strokeColor = strokeColor,
        background = background,
        shadow = shadow,
        offsetY = offsetY.toDouble(),
        maxWords = maxWords.coerceIn(2, 16).toUInt(),
    )

    fun toJson(): JSONObject = JSONObject()
        .put("lookName", lookName)
        .put("fontFamily", fontFamily)
        .put("fontSize", fontSize.toDouble())
        .put("fontWeight", fontWeight)
        .put("italic", italic)
        .put("color", color)
        .put("strokeWidth", strokeWidth.toDouble())
        .put("strokeColor", strokeColor)
        .put("background", background)
        .put("shadow", shadow)
        .put("offsetY", offsetY.toDouble())
        .put("maxWords", maxWords)

    companion object {
        fun defaultPrimary(): LanguageCaptionStyle = LanguageCaptionStyle(
            lookName = "Outline",
            fontFamily = "Inter",
            fontSize = 0.034f,
            fontWeight = 700,
            italic = false,
            color = "#ffffff",
            strokeWidth = 0.004f,
            strokeColor = "#000000",
            background = "",
            shadow = false,
            offsetY = 0.26f,
            maxWords = 6,
        )

        fun defaultSecondary(): LanguageCaptionStyle = LanguageCaptionStyle(
            lookName = "Yellow",
            fontFamily = "Inter",
            fontSize = 0.028f,
            fontWeight = 600,
            italic = false,
            color = "#ffd60a",
            strokeWidth = 0.0035f,
            strokeColor = "#000000",
            background = "",
            shadow = false,
            offsetY = 0.355f,
            maxWords = 6,
        )

        fun fromJson(raw: String?, fallback: LanguageCaptionStyle): LanguageCaptionStyle {
            if (raw.isNullOrBlank()) return fallback
            return runCatching {
                val j = JSONObject(raw)
                LanguageCaptionStyle(
                    lookName = j.optString("lookName", fallback.lookName),
                    fontFamily = j.optString("fontFamily", fallback.fontFamily),
                    fontSize = j.optDouble("fontSize", fallback.fontSize.toDouble()).toFloat().coerceIn(0.016f, 0.08f),
                    fontWeight = j.optInt("fontWeight", fallback.fontWeight).coerceIn(100, 900),
                    italic = j.optBoolean("italic", fallback.italic),
                    color = j.optString("color", fallback.color),
                    strokeWidth = j.optDouble("strokeWidth", fallback.strokeWidth.toDouble()).toFloat().coerceIn(0f, 0.012f),
                    strokeColor = j.optString("strokeColor", fallback.strokeColor),
                    background = j.optString("background", fallback.background),
                    shadow = j.optBoolean("shadow", fallback.shadow),
                    offsetY = j.optDouble("offsetY", fallback.offsetY.toDouble()).toFloat().coerceIn(-0.45f, 0.45f),
                    maxWords = j.optInt("maxWords", fallback.maxWords).coerceIn(2, 16),
                )
            }.getOrDefault(fallback)
        }
    }
}

/** Persistent settings for bilingual auto-captions and per-language styling. */
data class BilingualCaptionPrefs(
    val bilingualEnabled: Boolean = true,
    val sourceLang: String = "pt",
    val targetLang: String = "en",
    val whisperModelId: String = "base-q5_1",
    val primaryOnTop: Boolean = true,
)

/** SharedPreferences-backed store for bilingual preferences and per-language styles. */
object CaptionStyleStore {
    private const val PREFS_NAME = "capcraft_bilingual_captions"

    private fun prefs(context: Context) =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadPrefs(context: Context): BilingualCaptionPrefs {
        val p = prefs(context)
        return BilingualCaptionPrefs(
            bilingualEnabled = p.getBoolean("bilingualEnabled", true),
            sourceLang = p.getString("sourceLang", "pt") ?: "pt",
            targetLang = p.getString("targetLang", "en") ?: "en",
            whisperModelId = p.getString("whisperModelId", "base-q5_1") ?: "base-q5_1",
            primaryOnTop = p.getBoolean("primaryOnTop", true),
        )
    }

    fun savePrefs(context: Context, value: BilingualCaptionPrefs) {
        prefs(context).edit()
            .putBoolean("bilingualEnabled", value.bilingualEnabled)
            .putString("sourceLang", value.sourceLang)
            .putString("targetLang", value.targetLang)
            .putString("whisperModelId", value.whisperModelId)
            .putBoolean("primaryOnTop", value.primaryOnTop)
            .apply()
    }

    /** Loads the saved style for [lang] in [role] (`PRIMARY` or `SECONDARY`). */
    fun loadLanguageStyle(context: Context, lang: String, role: CaptionRole): LanguageCaptionStyle {
        val key = styleKey(lang, role)
        val fallback = if (role == CaptionRole.PRIMARY) {
            LanguageCaptionStyle.defaultPrimary()
        } else {
            LanguageCaptionStyle.defaultSecondary()
        }
        val raw = prefs(context).getString(key, null)
        return LanguageCaptionStyle.fromJson(raw, fallback)
    }

    /** Persists [style] for [lang] in [role]. */
    fun saveLanguageStyle(context: Context, lang: String, role: CaptionRole, style: LanguageCaptionStyle) {
        prefs(context).edit()
            .putString(styleKey(lang, role), style.toJson().toString())
            .apply()
    }

    private fun styleKey(lang: String, role: CaptionRole): String {
        val code = lang.trim().lowercase().ifEmpty { "auto" }
        return "style_${role.name.lowercase()}_$code"
    }

    /** Human-readable display name for common ISO 639-1 codes. */
    fun languageDisplayName(code: String): String = when (code.trim().lowercase()) {
        "auto" -> "Auto detect"
        "pt" -> "Português"
        "en" -> "English"
        "es" -> "Español"
        "fr" -> "Français"
        "it" -> "Italiano"
        "de" -> "Deutsch"
        "ja" -> "日本語"
        "zh" -> "中文"
        "ru" -> "Русский"
        "ar" -> "العربية"
        "nl" -> "Nederlands"
        "hi" -> "हिन्दी"
        "id" -> "Bahasa Indonesia"
        "vi" -> "Tiếng Việt"
        "uk" -> "Українська"
        "sv" -> "Svenska"
        "cs" -> "Čeština"
        "da" -> "Dansk"
        "fi" -> "Suomi"
        "hu" -> "Magyar"
        "ro" -> "Română"
        "tr" -> "Türkçe"
        "pl" -> "Polski"
        "th" -> "ไทย"
        "el" -> "Ελληνικά"
        "he" -> "עברית"
        "ko" -> "한국어"
        else -> code.uppercase()
    }

    /** Short uppercase badge shown on timeline clips and batch edit rows. */
    fun languageBadge(code: String): String =
        if (code.equals("auto", ignoreCase = true)) "AUTO" else code.trim().uppercase().take(3)

    /** Smart default opposite language when switching spoken language (PT <-> EN). */
    fun defaultOpposite(sourceLang: String): String =
        if (sourceLang.equals("en", ignoreCase = true)) "pt" else "en"
}
