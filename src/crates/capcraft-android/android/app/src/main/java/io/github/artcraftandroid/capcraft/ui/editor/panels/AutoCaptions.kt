package io.github.artcraftandroid.capcraft.ui.editor.panels

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.artcraftandroid.capcraft.captions.BilingualCaptionPrefs
import io.github.artcraftandroid.capcraft.captions.CaptionRole
import io.github.artcraftandroid.capcraft.captions.CaptionStyleStore
import io.github.artcraftandroid.capcraft.captions.LanguageCaptionStyle
import io.github.artcraftandroid.capcraft.core.CaptionLanguageInfo
import io.github.artcraftandroid.capcraft.core.SpeechListener
import io.github.artcraftandroid.capcraft.core.SpeechModel
import io.github.artcraftandroid.capcraft.core.TimelineView
import io.github.artcraftandroid.capcraft.core.cancelSpeech
import io.github.artcraftandroid.capcraft.core.captionLanguages
import io.github.artcraftandroid.capcraft.core.captionModels
import io.github.artcraftandroid.capcraft.core.deleteTranslationModel
import io.github.artcraftandroid.capcraft.core.downloadSpeechModel
import io.github.artcraftandroid.capcraft.core.downloadTranslationForPair
import io.github.artcraftandroid.capcraft.core.requiredTranslationBytes
import io.github.artcraftandroid.capcraft.engine.Threads
import io.github.artcraftandroid.capcraft.engine.userMessage
import io.github.artcraftandroid.capcraft.ui.Glyph
import io.github.artcraftandroid.capcraft.ui.LucideIcons
import io.github.artcraftandroid.capcraft.ui.Palette
import io.github.artcraftandroid.capcraft.ui.Type
import io.github.artcraftandroid.capcraft.ui.editor.EditorViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** A look for captions: fill, outline, plate and shadow, and a typeface. */
private class CaptionLook(
    val name: String,
    val color: String = "#ffffff",
    val stroke: String? = null,
    val plate: String? = null,
    val shadow: Boolean = false,
    val family: String? = null,
    val weight: Int = 700,
)

private val CAPTION_LOOKS = listOf(
    CaptionLook("Default"),
    CaptionLook("Outline", stroke = "#000000"),
    CaptionLook("Yellow", color = "#ffd60a", stroke = "#000000", family = "Montserrat", weight = 900),
    CaptionLook("Boxed", plate = "#000000"),
    CaptionLook("Pink", plate = "#ff2d55"),
    CaptionLook("Bold", shadow = true, family = "Anton", weight = 400),
    CaptionLook("Clean", color = "#000000", plate = "#ffffff"),
    CaptionLook("Soft", shadow = true, family = "Montserrat", weight = 700),
)

private val QUICK_FONTS = listOf(
    "Inter", "Montserrat", "Hanken Grotesk", "Space Grotesk", "Anton",
    "Bebas Neue", "Archivo Black", "DM Serif Display", "Lobster", "Pacifico",
    "Permanent Marker", "Bangers",
)

private val QUICK_COLORS = listOf(
    "#ffffff", "#ffd60a", "#00cae0", "#4cd964", "#ff6b9d", "#ff9500", "#d1d1d6", "#000000",
)

private val OUTLINE_CHOICES = listOf(
    "Off" to "",
    "Black" to "#000000",
    "White" to "#ffffff",
    "Yellow" to "#ffd60a",
)

private val PLATE_CHOICES = listOf(
    "None" to "",
    "Black" to "#000000",
    "Dim" to "#000000aa",
    "White" to "#ffffff",
    "Pink" to "#ff2d55",
)

/** Applies a [CaptionLook] onto a [LanguageCaptionStyle], preserving size and Y position. */
private fun LanguageCaptionStyle.withLook(look: CaptionLook): LanguageCaptionStyle = copy(
    lookName = look.name,
    color = look.color,
    strokeWidth = if (look.stroke != null) 0.004f else 0f,
    strokeColor = look.stroke ?: "#000000",
    background = look.plate ?: "",
    shadow = look.shadow,
    fontFamily = look.family ?: fontFamily,
    fontWeight = look.weight,
)

/** All living caption clip IDs on the timeline. */
private fun captionIds(vm: EditorViewModel): List<String> =
    runCatching { vm.session?.extra("capcraftCaptions")?.takeIf { it.isNotBlank() }?.let(::JSONArray) }.getOrNull()
        ?.let { ids -> (0 until ids.length()).map { ids.optString(it) } }
        ?.filter { vm.clipJson(it) != null }
        .orEmpty()

/** Applies [look] to [ids] in one atomic batch step; true when any were updated. */
private fun dressCaptionIds(vm: EditorViewModel, ids: List<String>, look: CaptionLook): Boolean {
    val batch = JSONArray()
    ids.forEach { id ->
        val text = vm.clipJson(id)?.optJSONObject("text") ?: return@forEach
        text.put("color", look.color)
        if (look.stroke != null) {
            text.put("strokeWidth", 0.004)
            text.put("strokeColor", look.stroke)
        } else {
            text.put("strokeWidth", 0.0)
        }
        text.put("background", look.plate ?: "")
        text.put("shadow", look.shadow)
        look.family?.let { text.put("fontFamily", it) }
        text.put("fontWeight", look.weight)
        batch.put(JSONObject().put("op", "updateClip").put("clipId", id).put("patch", JSONObject().put("text", text)))
    }
    if (batch.length() > 0) vm.edit { applyBatch(batch.toString()) }
    return batch.length() > 0
}

/**
 * Caption templates: our looks for captions, four across, one tap putting a look on every caption
 * of the chosen language (or both languages in bilingual projects).
 */
@Composable
fun CaptionTemplatesPanel(vm: EditorViewModel) {
    var chosen by remember { mutableIntStateOf(-1) }
    val tracks = remember(vm.timeline?.revision) { vm.captionTracks }
    val isBilingual = tracks?.bilingual == true
    // 0 = Primary language, 1 = Secondary language, 2 = Both
    var targetScope by remember { mutableIntStateOf(0) }
    val any = remember(vm.timeline?.revision) { captionIds(vm).isNotEmpty() }

    PanelFrame("Caption templates", vm, height = if (isBilingual) 304.dp else 260.dp) {
        if (!any) {
            Text(
                "Make captions first - with Auto captions, Enter captions or a caption file - then give them all a look here.",
                style = Type.Small,
                modifier = Modifier.padding(24.dp),
            )
            return@PanelFrame
        }
        if (isBilingual) {
            val pName = CaptionStyleStore.languageDisplayName(tracks.primaryLang)
            val sName = CaptionStyleStore.languageDisplayName(tracks.secondaryLang ?: "en")
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                listOf(pName, sName, "Both").forEachIndexed { idx, label ->
                    Box(
                        Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(8.dp))
                            .background(if (targetScope == idx) Palette.Accent else Color(0xFF3A3A3A))
                            .clickable { targetScope = idx; chosen = -1 }
                            .padding(vertical = 7.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            label,
                            style = Type.Small.copy(
                                color = if (targetScope == idx) Palette.OnAccent else Palette.Text,
                                fontWeight = FontWeight.Medium,
                            ),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }
        Column(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            CAPTION_LOOKS.chunked(4).forEachIndexed { row, looks ->
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
                    looks.forEachIndexed { i, l ->
                        val index = row * 4 + i
                        LookChip(l, index == chosen) {
                            chosen = index
                            val ids = when {
                                !isBilingual || targetScope == 2 -> captionIds(vm)
                                targetScope == 0 -> tracks.primaryIds.filter { vm.clipJson(it) != null }
                                else -> tracks.secondaryIds.filter { vm.clipJson(it) != null }
                            }
                            dressCaptionIds(vm, ids, l)
                        }
                    }
                }
            }
        }
    }
}

/**
 * Choosing which language(s) to write when exporting a bilingual project's captions to `.srt`.
 */
@Composable
fun ExportCaptionsPanel(vm: EditorViewModel) {
    val tracks = remember(vm.timeline?.revision) { vm.captionTracks }
    val saveDoc = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/x-subrip")) { uri ->
        if (uri != null) vm.saveCaptions(uri)
        vm.panel = null
    }
    val pName = tracks?.primaryLang?.let { CaptionStyleStore.languageDisplayName(it) } ?: "Primary"
    val sName = tracks?.secondaryLang?.let { CaptionStyleStore.languageDisplayName(it) } ?: "Secondary"

    PanelFrame("Export captions (.srt)", vm, height = 250.dp) {
        Column(
            Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            ExportOptionRow("Bilingual ($pName + $sName)", "Both languages stacked per subtitle cue") {
                vm.exportCaptions("bilingual") { name -> saveDoc.launch(name) }
            }
            ExportOptionRow("$pName only", "Export only the primary spoken language track") {
                vm.exportCaptions("primary") { name -> saveDoc.launch(name) }
            }
            ExportOptionRow("$sName only", "Export only the translated language track") {
                vm.exportCaptions("secondary") { name -> saveDoc.launch(name) }
            }
        }
    }
}

@Composable
private fun ExportOptionRow(title: String, subtitle: String, onClick: () -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(Color(0xFF333333))
            .clickable(onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 11.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Glyph(LucideIcons.Download, Palette.Accent, size = 18.dp)
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = Type.BodyStrong.copy(color = Palette.Text))
            Text(subtitle, style = Type.Tiny.copy(color = Palette.TextSecondary))
        }
        Glyph(LucideIcons.ChevronRight, Palette.TextSecondary, size = 18.dp)
    }
}

private fun whisperDisplayName(m: SpeechModel): String = when (m.id) {
    "base-q5_1" -> "Base Compact (Default)"
    "tiny" -> "Tiny (Fast)"
    "base" -> "Base (Multilingual)"
    "small-q5_1" -> "Small Compact (Accurate)"
    "small" -> "Small (Best)"
    "base.en" -> "Base (English only)"
    else -> m.label
}

private enum class ActivePicker { NONE, SOURCE_LANG, TARGET_LANG, WHISPER_MODEL, MANAGE_LANGUAGES }
private enum class PendingStep { NONE, DOWNLOAD_TRANSLATION, GENERATE }

/**
 * Bilingual Auto captions / Auto lyrics sheet over a dimmed preview:
 * - Same local Whisper transcription engine (`base-q5_1` bundled by default)
 * - 100% offline on-device neural translation (OPUS-MT INT8 via ONNX Runtime)
 * - Portuguese and English pre-installed as defaults, plus 25+ other languages on demand
 * - Independent per-language style and vertical positioning with live bilingual preview
 */
@Composable
fun AutoCaptionsSheet(vm: EditorViewModel, lyrics: Boolean = false) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var prefs by remember { mutableStateOf(CaptionStyleStore.loadPrefs(context)) }
    var models by remember { mutableStateOf<List<SpeechModel>>(emptyList()) }
    var languages by remember { mutableStateOf<List<CaptionLanguageInfo>>(emptyList()) }
    var missingTranslateBytes by remember { mutableStateOf(0UL) }
    var picker by remember { mutableStateOf(ActivePicker.NONE) }
    var searchQuery by remember { mutableStateOf("") }

    // 0 = primary language style tab, 1 = secondary (translated) language style tab
    var styleTab by remember { mutableIntStateOf(0) }
    var customizeOpen by remember { mutableStateOf(false) }

    var primaryStyle by remember(prefs.sourceLang) {
        mutableStateOf(CaptionStyleStore.loadLanguageStyle(context, prefs.sourceLang, CaptionRole.PRIMARY))
    }
    var secondaryStyle by remember(prefs.targetLang) {
        mutableStateOf(CaptionStyleStore.loadLanguageStyle(context, prefs.targetLang, CaptionRole.SECONDARY))
    }

    var job by remember { mutableStateOf<Pair<String, Float>?>(null) }
    var pendingStep by remember { mutableStateOf(PendingStep.NONE) }
    var refresh by remember { mutableIntStateOf(0) }

    val existing = remember(vm.timeline?.revision) { runCatching { vm.session?.captionCount()?.toInt() }.getOrNull() ?: 0 }
    var replace by remember { mutableStateOf(true) }

    fun updatePrefs(next: BilingualCaptionPrefs) {
        prefs = next
        CaptionStyleStore.savePrefs(context, next)
    }

    fun updatePrimaryStyle(next: LanguageCaptionStyle) {
        primaryStyle = next
        CaptionStyleStore.saveLanguageStyle(context, prefs.sourceLang, CaptionRole.PRIMARY, next)
    }

    fun updateSecondaryStyle(next: LanguageCaptionStyle) {
        secondaryStyle = next
        CaptionStyleStore.saveLanguageStyle(context, prefs.targetLang, CaptionRole.SECONDARY, next)
    }

    // Load Whisper models and language readiness from the Rust engine.
    LaunchedEffect(refresh) {
        val (loadedModels, loadedLangs) = withContext(Threads.thumbnails) {
            val preferredOrder = listOf("base-q5_1", "tiny", "base", "small-q5_1", "small", "base.en")
            val m = runCatching {
                captionModels()
                    .filter { it.id in preferredOrder }
                    .sortedBy { preferredOrder.indexOf(it.id) }
            }.getOrDefault(emptyList())
            val l = runCatching { captionLanguages() }.getOrDefault(emptyList())
            m to l
        }
        models = loadedModels
        languages = loadedLangs
        if (loadedModels.none { it.id == prefs.whisperModelId } && loadedModels.isNotEmpty()) {
            val fallback = loadedModels.firstOrNull { it.downloaded } ?: loadedModels.first()
            updatePrefs(prefs.copy(whisperModelId = fallback.id))
        }
    }

    // Recompute missing translation download bytes whenever language pair or refresh changes.
    LaunchedEffect(prefs.bilingualEnabled, prefs.sourceLang, prefs.targetLang, refresh) {
        missingTranslateBytes = if (!prefs.bilingualEnabled) {
            0UL
        } else {
            withContext(Threads.thumbnails) {
                val src = if (prefs.sourceLang == "auto") {
                    CaptionStyleStore.defaultOpposite(prefs.targetLang)
                } else {
                    prefs.sourceLang
                }
                runCatching { requiredTranslationBytes(src, prefs.targetLang) }.getOrDefault(0UL)
            }
        }
    }

    DisposableEffect(Unit) { onDispose { if (job != null) runCatching { cancelSpeech() } } }

    val selectedModel = models.firstOrNull { it.id == prefs.whisperModelId } ?: models.firstOrNull()
    val effectiveSourceForDownload = if (prefs.sourceLang == "auto") {
        CaptionStyleStore.defaultOpposite(prefs.targetLang)
    } else {
        prefs.sourceLang
    }

    fun buildTrackConfigs(): Pair<io.github.artcraftandroid.capcraft.core.CaptionTrackConfig, io.github.artcraftandroid.capcraft.core.CaptionTrackConfig?> {
        val pY = if (prefs.bilingualEnabled) {
            if (prefs.primaryOnTop) minOf(primaryStyle.offsetY, secondaryStyle.offsetY) else maxOf(primaryStyle.offsetY, secondaryStyle.offsetY)
        } else {
            primaryStyle.offsetY
        }
        val sY = if (prefs.primaryOnTop) maxOf(primaryStyle.offsetY, secondaryStyle.offsetY) else minOf(primaryStyle.offsetY, secondaryStyle.offsetY)
        // Guarantee a legible vertical separation if both sliders were left on the exact same Y.
        val adjustedSY = if (prefs.bilingualEnabled && kotlin.math.abs(sY - pY) < 0.04f) {
            if (prefs.primaryOnTop) (pY + 0.095f).coerceAtMost(0.45f) else (pY - 0.095f).coerceAtLeast(-0.45f)
        } else {
            sY
        }
        val pCfg = primaryStyle.copy(offsetY = pY).toTrackConfig(prefs.sourceLang)
        val sCfg = if (prefs.bilingualEnabled) {
            secondaryStyle.copy(offsetY = adjustedSY).toTrackConfig(prefs.targetLang)
        } else {
            null
        }
        return pCfg to sCfg
    }

    val listener = remember {
        object : SpeechListener {
            override fun onProgress(fraction: Float, stage: String) {
                scope.launch(Dispatchers.Main) {
                    val label = when (stage) {
                        "download" -> "Downloading"
                        "unpack" -> "Unpacking"
                        "separate" -> "Separating voice"
                        "read" -> "Reading audio"
                        "load" -> "Loading voice model"
                        "recognize", "work" -> "Recognizing speech"
                        "load_translate" -> "Loading translator"
                        "translate" -> "Translating"
                        else -> "Working"
                    }
                    job = label to fraction
                }
            }

            override fun onDone(result: TimelineView?) {
                scope.launch(Dispatchers.Main) {
                    if (result != null) {
                        job = null
                        pendingStep = PendingStep.NONE
                        vm.applyView(result)
                        vm.panel = null
                        vm.message = if (prefs.bilingualEnabled) "Bilingual captions added" else "Captions added"
                    } else {
                        job = null
                        refresh++
                    }
                }
            }

            override fun onFailed(message: String) {
                scope.launch(Dispatchers.Main) {
                    job = null
                    pendingStep = PendingStep.NONE
                    vm.message = message
                }
            }
        }
    }

    fun startCaptionJob() {
        val m = selectedModel ?: return
        val s = vm.session ?: return
        val (pCfg, sCfg) = buildTrackConfigs()
        job = "Reading audio" to 0f
        scope.launch(Threads.commands) {
            runCatching {
                s.autoCaptionsBilingual(
                    modelId = m.id,
                    sourceLang = prefs.sourceLang,
                    targetLang = if (prefs.bilingualEnabled) prefs.targetLang else null,
                    primaryStyle = pCfg,
                    secondaryStyle = sCfg,
                    replace = replace && existing > 0,
                    lyrics = lyrics,
                    listener = listener,
                )
            }.onFailure { e ->
                launch(Dispatchers.Main) {
                    job = null
                    vm.message = e.userMessage
                }
            }
        }
    }

    fun generate() {
        val m = selectedModel ?: return
        if (!m.downloaded) {
            pendingStep = if (prefs.bilingualEnabled && missingTranslateBytes > 0UL) {
                PendingStep.DOWNLOAD_TRANSLATION
            } else {
                PendingStep.GENERATE
            }
            job = "Downloading voice model" to 0f
            runCatching { downloadSpeechModel(m.id, m.family, listener) }
                .onFailure { job = null; pendingStep = PendingStep.NONE; vm.message = it.userMessage }
            return
        }
        if (prefs.bilingualEnabled && missingTranslateBytes > 0UL) {
            pendingStep = PendingStep.GENERATE
            job = "Downloading language pack" to 0f
            runCatching { downloadTranslationForPair(effectiveSourceForDownload, prefs.targetLang, listener) }
                .onFailure { job = null; pendingStep = PendingStep.NONE; vm.message = it.userMessage }
            return
        }
        startCaptionJob()
    }

    // Automatically chain downloads -> generation once each download finishes.
    LaunchedEffect(models, missingTranslateBytes, pendingStep) {
        if (job != null || pendingStep == PendingStep.NONE) return@LaunchedEffect
        val m = selectedModel ?: return@LaunchedEffect
        if (!m.downloaded) return@LaunchedEffect
        when (pendingStep) {
            PendingStep.DOWNLOAD_TRANSLATION -> {
                if (missingTranslateBytes > 0UL) {
                    pendingStep = PendingStep.GENERATE
                    job = "Downloading language pack" to 0f
                    runCatching { downloadTranslationForPair(effectiveSourceForDownload, prefs.targetLang, listener) }
                        .onFailure { job = null; pendingStep = PendingStep.NONE; vm.message = it.userMessage }
                } else {
                    pendingStep = PendingStep.NONE
                    startCaptionJob()
                }
            }
            PendingStep.GENERATE -> {
                if (!prefs.bilingualEnabled || missingTranslateBytes == 0UL) {
                    pendingStep = PendingStep.NONE
                    startCaptionJob()
                }
            }
            PendingStep.NONE -> {}
        }
    }

    if (picker == ActivePicker.MANAGE_LANGUAGES) {
        LanguageManagerSheet(
            languages = languages,
            onChanged = { refresh++ },
            onClose = { picker = ActivePicker.NONE },
            onMessage = { vm.message = it },
        )
        return
    }

    val totalDownloadBytes = (if (selectedModel != null && !selectedModel.downloaded) selectedModel.sizeBytes else 0UL) +
        (if (prefs.bilingualEnabled) missingTranslateBytes else 0UL)

    Box(Modifier.fillMaxSize()) {
        Box(
            Modifier.fillMaxSize().background(Color(0x99000000))
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) { if (job == null) vm.panel = null },
        )
        Column(
            Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .fillMaxHeight(0.86f)
                .clip(RoundedCornerShape(topStart = 14.dp, topEnd = 14.dp))
                .background(Palette.DockSelected)
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) {}
                .navigationBarsPadding()
                .padding(horizontal = 16.dp)
                .padding(bottom = 14.dp),
        ) {
            // Header
            Box(Modifier.fillMaxWidth().height(52.dp), contentAlignment = Alignment.Center) {
                Row(
                    Modifier
                        .align(Alignment.CenterStart)
                        .clip(RoundedCornerShape(14.dp))
                        .background(Color(0xFF363636))
                        .clickable(enabled = job == null) { picker = ActivePicker.MANAGE_LANGUAGES }
                        .padding(horizontal = 10.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Glyph(LucideIcons.Download, Palette.Accent, size = 14.dp)
                    Spacer(Modifier.width(5.dp))
                    Text("Languages", style = Type.Tiny.copy(color = Palette.Text, fontSize = 11.sp))
                }
                Text(
                    if (lyrics) "Auto lyrics" else "Auto captions",
                    style = Type.BodyStrong.copy(fontSize = 17.sp, color = Palette.Text),
                )
                Box(
                    Modifier.align(Alignment.CenterEnd).size(40.dp).clickable {
                        if (job != null) runCatching { cancelSpeech() }
                        vm.panel = null
                    },
                    contentAlignment = Alignment.CenterEnd,
                ) { Glyph(LucideIcons.X, Palette.Text, size = 24.dp, description = "Close") }
            }

            // Scrollable configuration body
            Column(
                Modifier.weight(1f).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                // Card 1: Bilingual mode + Language selectors + Whisper model
                Card {
                    Row(
                        Modifier.fillMaxWidth().height(50.dp).clickable(enabled = job == null) {
                            updatePrefs(prefs.copy(bilingualEnabled = !prefs.bilingualEnabled))
                            if (!prefs.bilingualEnabled) styleTab = 0
                        }.padding(horizontal = 14.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Glyph(LucideIcons.Languages, Palette.Accent, size = 20.dp)
                        Spacer(Modifier.width(12.dp))
                        Column(Modifier.weight(1f)) {
                            Text("Bilingual captions", style = Type.Body.copy(fontSize = 15.sp, color = Palette.Text))
                            Text(
                                "Original + translated subtitles on-device",
                                style = Type.Tiny.copy(color = Palette.TextSecondary),
                            )
                        }
                        Switch(prefs.bilingualEnabled)
                    }

                    Hairline()

                    // Spoken language row
                    val srcLabel = CaptionStyleStore.languageDisplayName(prefs.sourceLang)
                    SheetRow(
                        icon = LucideIcons.ScanText,
                        label = "Spoken language",
                        value = srcLabel,
                        chevron = true,
                        open = picker == ActivePicker.SOURCE_LANG,
                    ) {
                        searchQuery = ""
                        picker = if (picker == ActivePicker.SOURCE_LANG) ActivePicker.NONE else ActivePicker.SOURCE_LANG
                    }
                    if (picker == ActivePicker.SOURCE_LANG) {
                        LanguagePickerList(
                            languages = languages,
                            includeAuto = true,
                            targetOnly = false,
                            selectedCode = prefs.sourceLang,
                            query = searchQuery,
                            onQuery = { searchQuery = it },
                            onSelect = { code ->
                                val nextTarget = if (code == prefs.targetLang) {
                                    CaptionStyleStore.defaultOpposite(code)
                                } else {
                                    prefs.targetLang
                                }
                                updatePrefs(prefs.copy(sourceLang = code, targetLang = nextTarget))
                                picker = ActivePicker.NONE
                            },
                        )
                    }

                    // Target language row (with quick swap button)
                    if (prefs.bilingualEnabled) {
                        Hairline()
                        Row(
                            Modifier.fillMaxWidth().height(52.dp)
                                .clickable(enabled = job == null) {
                                    searchQuery = ""
                                    picker = if (picker == ActivePicker.TARGET_LANG) ActivePicker.NONE else ActivePicker.TARGET_LANG
                                }
                                .padding(horizontal = 14.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Glyph(LucideIcons.Languages, Palette.Text, size = 20.dp)
                            Spacer(Modifier.width(12.dp))
                            Text("Translate to", style = Type.Body.copy(fontSize = 15.sp, color = Palette.Text), modifier = Modifier.weight(1f))
                            if (prefs.sourceLang != "auto") {
                                Box(
                                    Modifier
                                        .size(30.dp)
                                        .clip(CircleShape)
                                        .background(Color(0xFF3A3A3A))
                                        .clickable(enabled = job == null) {
                                            val targetSupportsSource = languages.firstOrNull { it.code == prefs.sourceLang }?.supportsTarget != false
                                            if (targetSupportsSource) {
                                                updatePrefs(prefs.copy(sourceLang = prefs.targetLang, targetLang = prefs.sourceLang))
                                            }
                                        },
                                    contentAlignment = Alignment.Center,
                                ) {
                                    Glyph(LucideIcons.ArrowLeftRight, Palette.Accent, size = 15.dp, description = "Swap languages")
                                }
                                Spacer(Modifier.width(10.dp))
                            }
                            Text(
                                CaptionStyleStore.languageDisplayName(prefs.targetLang),
                                style = Type.Body.copy(color = Palette.TextSecondary),
                            )
                            Spacer(Modifier.width(4.dp))
                            Glyph(
                                if (picker == ActivePicker.TARGET_LANG) LucideIcons.ChevronDown else LucideIcons.ChevronRight,
                                Palette.TextSecondary,
                                size = 18.dp,
                            )
                        }
                        if (picker == ActivePicker.TARGET_LANG) {
                            LanguagePickerList(
                                languages = languages,
                                includeAuto = false,
                                targetOnly = true,
                                selectedCode = prefs.targetLang,
                                query = searchQuery,
                                onQuery = { searchQuery = it },
                                onSelect = { code ->
                                    val nextSource = if (code == prefs.sourceLang) {
                                        CaptionStyleStore.defaultOpposite(code)
                                    } else {
                                        prefs.sourceLang
                                    }
                                    updatePrefs(prefs.copy(sourceLang = nextSource, targetLang = code))
                                    picker = ActivePicker.NONE
                                },
                            )
                        }
                    }

                    Hairline()

                    // Whisper voice model row
                    SheetRow(
                        icon = LucideIcons.Mic,
                        label = "Voice model",
                        value = selectedModel?.let(::whisperDisplayName) ?: "…",
                        chevron = true,
                        open = picker == ActivePicker.WHISPER_MODEL,
                    ) {
                        picker = if (picker == ActivePicker.WHISPER_MODEL) ActivePicker.NONE else ActivePicker.WHISPER_MODEL
                    }
                    if (picker == ActivePicker.WHISPER_MODEL) {
                        models.forEach { option ->
                            Row(
                                Modifier
                                    .fillMaxWidth()
                                    .height(44.dp)
                                    .clickable {
                                        updatePrefs(prefs.copy(whisperModelId = option.id))
                                        picker = ActivePicker.NONE
                                    }
                                    .padding(start = 46.dp, end = 14.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    whisperDisplayName(option),
                                    style = Type.Body.copy(color = if (option.id == prefs.whisperModelId) Palette.Accent else Palette.Text),
                                    modifier = Modifier.weight(1f),
                                )
                                Text(
                                    if (option.downloaded) "Installed" else "${mb(option.sizeBytes)} ↓",
                                    style = Type.Small.copy(color = if (option.downloaded) Color(0xFF4CD964) else Palette.TextSecondary),
                                )
                            }
                        }
                    }
                }

                // Card 2: Live Bilingual Preview + Per-Language Style Configuration
                Card {
                    BilingualStylePreview(
                        bilingual = prefs.bilingualEnabled,
                        primaryLang = prefs.sourceLang,
                        secondaryLang = prefs.targetLang,
                        primaryStyle = primaryStyle,
                        secondaryStyle = secondaryStyle,
                        primaryOnTop = prefs.primaryOnTop,
                    )

                    Row(
                        Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        val pLabel = CaptionStyleStore.languageDisplayName(prefs.sourceLang)
                        val sLabel = CaptionStyleStore.languageDisplayName(prefs.targetLang)
                        StyleTabChip(
                            label = if (prefs.bilingualEnabled) "1. $pLabel" else "Style ($pLabel)",
                            accent = Palette.CaptionClip,
                            selected = styleTab == 0 || !prefs.bilingualEnabled,
                            modifier = Modifier.weight(1f),
                        ) { styleTab = 0 }
                        if (prefs.bilingualEnabled) {
                            StyleTabChip(
                                label = "2. $sLabel",
                                accent = Palette.CaptionSecondaryClip,
                                selected = styleTab == 1,
                                modifier = Modifier.weight(1f),
                            ) { styleTab = 1 }
                            Box(
                                Modifier
                                    .size(34.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(Color(0xFF3A3A3A))
                                    .clickable {
                                        updatePrefs(prefs.copy(primaryOnTop = !prefs.primaryOnTop))
                                        // Also swap stored Y values so the sliders stay intuitive
                                        val py = primaryStyle.offsetY
                                        val sy = secondaryStyle.offsetY
                                        updatePrimaryStyle(primaryStyle.copy(offsetY = sy))
                                        updateSecondaryStyle(secondaryStyle.copy(offsetY = py))
                                    },
                                contentAlignment = Alignment.Center,
                            ) {
                                Glyph(LucideIcons.ArrowUpDown, Palette.Text, size = 16.dp, description = "Flip top/bottom order")
                            }
                        }
                    }

                    val activeStyle = if (prefs.bilingualEnabled && styleTab == 1) secondaryStyle else primaryStyle
                    val activeLangLabel = if (prefs.bilingualEnabled && styleTab == 1) {
                        CaptionStyleStore.languageDisplayName(prefs.targetLang)
                    } else {
                        CaptionStyleStore.languageDisplayName(prefs.sourceLang)
                    }
                    val onStyleChange: (LanguageCaptionStyle) -> Unit = { updated ->
                        if (prefs.bilingualEnabled && styleTab == 1) updateSecondaryStyle(updated) else updatePrimaryStyle(updated)
                    }

                    // Look presets row
                    Row(
                        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp, vertical = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        CAPTION_LOOKS.forEach { look ->
                            LookChip(look, activeStyle.lookName == look.name) {
                                onStyleChange(activeStyle.withLook(look))
                            }
                        }
                    }

                    // Expandable fine-grained per-language settings
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .clickable { customizeOpen = !customizeOpen }
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Glyph(LucideIcons.SlidersHorizontal, Palette.Accent, size = 16.dp)
                        Spacer(Modifier.width(8.dp))
                        Text(
                            "Customize $activeLangLabel",
                            style = Type.Small.copy(color = Palette.Text, fontWeight = FontWeight.Medium),
                            modifier = Modifier.weight(1f),
                        )
                        Text(
                            "${activeStyle.fontFamily} · ${(activeStyle.fontSize * 1000).toInt()}pt",
                            style = Type.Tiny.copy(color = Palette.TextSecondary),
                        )
                        Spacer(Modifier.width(6.dp))
                        Glyph(
                            if (customizeOpen) LucideIcons.ChevronDown else LucideIcons.ChevronRight,
                            Palette.TextSecondary,
                            size = 16.dp,
                        )
                    }

                    if (customizeOpen) {
                        PerLanguageStyleControls(activeStyle, onStyleChange)
                    }
                }

                if (existing > 0) {
                    Card {
                        Row(
                            Modifier.fillMaxWidth().height(50.dp).clickable { replace = !replace }.padding(horizontal = 14.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Glyph(LucideIcons.Replace, Palette.Text, size = 20.dp)
                            Spacer(Modifier.width(12.dp))
                            Text("Replace current captions", style = Type.Body.copy(fontSize = 15.sp, color = Palette.Text), modifier = Modifier.weight(1f))
                            Switch(replace)
                        }
                    }
                }
                Spacer(Modifier.height(4.dp))
            }

            Spacer(Modifier.height(10.dp))

            // Primary Generate / Download button
            val running = job
            Box(
                Modifier
                    .fillMaxWidth()
                    .height(46.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(if (running == null) Palette.Accent else Color(0xFF3A3A3A))
                    .clickable(enabled = running == null && selectedModel != null) { generate() },
                contentAlignment = Alignment.Center,
            ) {
                if (running != null) {
                    Box(
                        Modifier
                            .align(Alignment.CenterStart)
                            .fillMaxWidth(running.second.coerceIn(0f, 1f))
                            .height(46.dp)
                            .background(Palette.Accent.copy(alpha = 0.55f)),
                    )
                }
                Text(
                    when {
                        running != null -> "${running.first} ${(running.second * 100).toInt()}%"
                        totalDownloadBytes > 0UL -> "Download and generate (${mb(totalDownloadBytes)})"
                        prefs.bilingualEnabled -> "Generate bilingual captions"
                        else -> "Generate"
                    },
                    style = Type.BodyStrong.copy(fontSize = 16.sp, color = if (running == null) Palette.OnAccent else Palette.Text),
                )
            }
            Spacer(Modifier.height(6.dp))
            Text(
                if (running != null) "Tap the cross to stop" else "100% on-device (Whisper + OPUS-MT); nothing is uploaded.",
                style = Type.Tiny.copy(color = Palette.TextSecondary),
                modifier = Modifier.align(Alignment.CenterHorizontally),
            )
        }
    }
}

@Composable
private fun BilingualStylePreview(
    bilingual: Boolean,
    primaryLang: String,
    secondaryLang: String,
    primaryStyle: LanguageCaptionStyle,
    secondaryStyle: LanguageCaptionStyle,
    primaryOnTop: Boolean,
) {
    val faces = rememberFontFaces().toMap()
    val samplePrimary = samplePhrase(primaryLang)
    val sampleSecondary = samplePhrase(secondaryLang)

    Box(
        Modifier
            .fillMaxWidth()
            .padding(start = 12.dp, end = 12.dp, top = 12.dp)
            .height(92.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(Color(0xFF141414))
            .border(1.dp, Color(0xFF383838), RoundedCornerShape(8.dp))
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)) {
            if (!bilingual) {
                PreviewLine(samplePrimary, primaryStyle, faces)
            } else if (primaryOnTop) {
                PreviewLine(samplePrimary, primaryStyle, faces)
                PreviewLine(sampleSecondary, secondaryStyle, faces)
            } else {
                PreviewLine(sampleSecondary, secondaryStyle, faces)
                PreviewLine(samplePrimary, primaryStyle, faces)
            }
        }
    }
}

@Composable
private fun PreviewLine(
    text: String,
    style: LanguageCaptionStyle,
    faces: Map<String, androidx.compose.ui.text.font.FontFamily?>,
) {
    val fill = runCatching { Color(android.graphics.Color.parseColor(style.color)) }.getOrDefault(Color.White)
    val plate = style.background.takeIf { it.isNotBlank() }?.let {
        runCatching { Color(android.graphics.Color.parseColor(it)) }.getOrNull()
    }
    val sp = (style.fontSize * 460f).coerceIn(11f, 22f).sp
    val base = Type.BodyStrong.copy(
        fontSize = sp,
        fontWeight = FontWeight(style.fontWeight.coerceIn(100, 900)),
        fontStyle = if (style.italic) FontStyle.Italic else FontStyle.Normal,
        fontFamily = faces[style.fontFamily],
        textAlign = TextAlign.Center,
        shadow = if (style.shadow) androidx.compose.ui.graphics.Shadow(Color(0xCC000000), androidx.compose.ui.geometry.Offset(2f, 3f), 6f) else null,
    )
    Box(
        Modifier
            .clip(RoundedCornerShape(4.dp))
            .background(plate ?: Color.Transparent)
            .padding(horizontal = if (plate != null) 6.dp else 2.dp, vertical = 1.dp),
    ) {
        if (style.strokeWidth > 0.0005f) {
            val strokeColor = runCatching { Color(android.graphics.Color.parseColor(style.strokeColor)) }.getOrDefault(Color.Black)
            Text(
                text,
                style = base.copy(color = strokeColor, drawStyle = Stroke(width = (style.strokeWidth * 1100f).coerceIn(2f, 8f)), shadow = null),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
        Text(text, style = base.copy(color = fill), maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

private fun samplePhrase(code: String): String = when (code.lowercase()) {
    "pt" -> "Legenda automática bilíngue"
    "en" -> "Bilingual automatic subtitles"
    "es" -> "Subtítulos automáticos bilingües"
    "fr" -> "Sous-titres automatiques bilingues"
    "it" -> "Sottotitoli automatici bilingue"
    "de" -> "Zweisprachige Untertitel"
    "ja" -> "バイリンガル自動字幕"
    "zh" -> "双语自动字幕"
    "ru" -> "Двуязычные субтитры"
    else -> "Sample caption line"
}

@Composable
private fun PerLanguageStyleControls(
    style: LanguageCaptionStyle,
    onChange: (LanguageCaptionStyle) -> Unit,
) {
    Column(
        Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, bottom = 12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Hairline()
        // Fonts
        Text("Font", style = Type.Tiny.copy(color = Palette.TextSecondary))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            QUICK_FONTS.forEach { family ->
                MiniChip(family, style.fontFamily == family) {
                    onChange(style.copy(lookName = "Custom", fontFamily = family))
                }
            }
        }
        // Text color swatches
        Text("Text color", style = Type.Tiny.copy(color = Palette.TextSecondary))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            QUICK_COLORS.forEach { hex ->
                val c = runCatching { Color(android.graphics.Color.parseColor(hex)) }.getOrDefault(Color.White)
                val selected = style.color.equals(hex, ignoreCase = true)
                Box(
                    Modifier
                        .size(28.dp)
                        .clip(CircleShape)
                        .background(c)
                        .border(if (selected) 2.5.dp else 1.dp, if (selected) Palette.Accent else Color(0xFF555555), CircleShape)
                        .clickable { onChange(style.copy(lookName = "Custom", color = hex)) },
                )
            }
        }
        // Outline + Background + Format toggles
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Outline", style = Type.Tiny.copy(color = Palette.TextSecondary), modifier = Modifier.width(52.dp))
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OUTLINE_CHOICES.forEach { (label, hex) ->
                    val on = if (hex.isEmpty()) style.strokeWidth <= 0.0001f else style.strokeWidth > 0.0001f && style.strokeColor.equals(hex, ignoreCase = true)
                    MiniChip(label, on) {
                        onChange(
                            style.copy(
                                lookName = "Custom",
                                strokeWidth = if (hex.isEmpty()) 0f else 0.004f,
                                strokeColor = hex.ifEmpty { "#000000" },
                            ),
                        )
                    }
                }
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Plate", style = Type.Tiny.copy(color = Palette.TextSecondary), modifier = Modifier.width(52.dp))
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                PLATE_CHOICES.forEach { (label, hex) ->
                    MiniChip(label, style.background.equals(hex, ignoreCase = true)) {
                        onChange(style.copy(lookName = "Custom", background = hex))
                    }
                }
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            MiniChip("Bold", style.fontWeight >= 700) {
                onChange(style.copy(lookName = "Custom", fontWeight = if (style.fontWeight >= 700) 400 else 700))
            }
            MiniChip("Italic", style.italic) {
                onChange(style.copy(lookName = "Custom", italic = !style.italic))
            }
            MiniChip("Shadow", style.shadow) {
                onChange(style.copy(lookName = "Custom", shadow = !style.shadow))
            }
        }
        // Font size slider
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("Size", style = Type.Tiny.copy(color = Palette.TextSecondary), modifier = Modifier.width(56.dp))
            CapSlider(
                value = style.fontSize,
                range = 0.018f..0.06f,
                label = { "${(it * 1000).toInt()}" },
                onChange = { onChange(style.copy(fontSize = it)) },
                onDone = {},
                modifier = Modifier.weight(1f),
            )
        }
        // Vertical Y position slider (negative = higher, positive = lower on frame)
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text("Position", style = Type.Tiny.copy(color = Palette.TextSecondary), modifier = Modifier.width(56.dp))
            CapSlider(
                value = style.offsetY,
                range = -0.38f..0.44f,
                label = { "${(it * 100).toInt()}%" },
                onChange = { onChange(style.copy(offsetY = it)) },
                onDone = {},
                modifier = Modifier.weight(1f),
            )
        }
        // Max words per cue
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("Words", style = Type.Tiny.copy(color = Palette.TextSecondary), modifier = Modifier.width(52.dp))
            listOf(4, 6, 8, 10).forEach { count ->
                MiniChip("$count", style.maxWords == count) {
                    onChange(style.copy(maxWords = count))
                }
            }
        }
    }
}

@Composable
private fun LanguagePickerList(
    languages: List<CaptionLanguageInfo>,
    includeAuto: Boolean,
    targetOnly: Boolean,
    selectedCode: String,
    query: String,
    onQuery: (String) -> Unit,
    onSelect: (String) -> Unit,
) {
    Column(Modifier.fillMaxWidth().padding(start = 14.dp, end = 14.dp, bottom = 10.dp)) {
        // Search box
        Row(
            Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(8.dp))
                .background(Color(0xFF3A3A3A))
                .padding(horizontal = 10.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Glyph(LucideIcons.Search, Palette.TextSecondary, size = 15.dp)
            Spacer(Modifier.width(8.dp))
            Box(Modifier.weight(1f)) {
                if (query.isEmpty()) Text("Search language…", style = Type.Small.copy(color = Palette.TextSecondary))
                BasicTextField(
                    value = query,
                    onValueChange = onQuery,
                    singleLine = true,
                    textStyle = Type.Small.copy(color = Palette.Text),
                    cursorBrush = SolidColor(Palette.Accent),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
        Spacer(Modifier.height(6.dp))
        val q = query.trim()
        val filtered = languages.filter { lang ->
            (!targetOnly || lang.supportsTarget) &&
                (q.isEmpty() || lang.name.contains(q, ignoreCase = true) || lang.nativeName.contains(q, ignoreCase = true) || lang.code.equals(q, ignoreCase = true))
        }
        Column(Modifier.fillMaxWidth().heightIn(max = 220.dp).verticalScroll(rememberScrollState())) {
            if (includeAuto && (q.isEmpty() || "auto".contains(q, ignoreCase = true))) {
                LanguageOptionRow(
                    title = "Auto detect",
                    subtitle = "Whisper detects spoken language automatically",
                    badge = "AUTO",
                    statusText = "Ready",
                    ready = true,
                    selected = selectedCode == "auto",
                ) { onSelect("auto") }
            }
            filtered.forEach { lang ->
                val ready = if (targetOnly) lang.readyAsTarget else lang.readyAsSource
                val bytes = if (targetOnly) lang.downloadBytesTarget else lang.downloadBytesSource
                val subtitle = buildString {
                    append(lang.name)
                    if (lang.isDefault) append(" · Default")
                }
                LanguageOptionRow(
                    title = lang.nativeName,
                    subtitle = subtitle,
                    badge = lang.code.uppercase(),
                    statusText = if (ready) "Ready" else "${mb(bytes)} ↓",
                    ready = ready,
                    selected = selectedCode.equals(lang.code, ignoreCase = true),
                ) { onSelect(lang.code) }
            }
        }
    }
}

@Composable
private fun LanguageOptionRow(
    title: String,
    subtitle: String,
    badge: String,
    statusText: String,
    ready: Boolean,
    selected: Boolean,
    onClick: () -> Unit,
) {
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(6.dp))
            .background(if (selected) Color(0xFF393939) else Color.Transparent)
            .clickable(onClick = onClick)
            .padding(horizontal = 8.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            Modifier
                .width(38.dp)
                .clip(RoundedCornerShape(4.dp))
                .background(if (selected) Palette.Accent else Color(0xFF404040))
                .padding(vertical = 2.dp),
            contentAlignment = Alignment.Center,
        ) {
            Text(badge, style = Type.Tiny.copy(color = if (selected) Palette.OnAccent else Palette.Text, fontWeight = FontWeight.Bold))
        }
        Spacer(Modifier.width(10.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = Type.Body.copy(color = if (selected) Palette.Accent else Palette.Text))
            Text(subtitle, style = Type.Tiny.copy(color = Palette.TextSecondary))
        }
        Text(
            statusText,
            style = Type.Small.copy(color = if (ready) Color(0xFF4CD964) else Palette.TextSecondary),
        )
    }
}

/**
 * Language pack manager: shows Portuguese and English as the default pre-installed languages and
 * lets the user download or remove additional on-device OPUS-MT translation models.
 */
@Composable
private fun LanguageManagerSheet(
    languages: List<CaptionLanguageInfo>,
    onChanged: () -> Unit,
    onClose: () -> Unit,
    onMessage: (String) -> Unit,
) {
    val scope = rememberCoroutineScope()
    var activeDownload by remember { mutableStateOf<Pair<String, Float>?>(null) }

    DisposableEffect(Unit) { onDispose { if (activeDownload != null) runCatching { cancelSpeech() } } }

    fun downloadLang(lang: CaptionLanguageInfo) {
        val targetModel = if (!lang.readyAsTarget && lang.fromEnModel.isNotEmpty()) lang.fromEnModel else lang.toEnModel
        if (targetModel.isEmpty()) return
        activeDownload = lang.code to 0f
        val listener = object : SpeechListener {
            override fun onProgress(fraction: Float, stage: String) {
                scope.launch(Dispatchers.Main) { activeDownload = lang.code to fraction }
            }
            override fun onDone(result: TimelineView?) {
                scope.launch(Dispatchers.Main) {
                    activeDownload = null
                    onChanged()
                    onMessage("${lang.nativeName} ready offline")
                }
            }
            override fun onFailed(message: String) {
                scope.launch(Dispatchers.Main) {
                    activeDownload = null
                    onMessage(message)
                }
            }
        }
        runCatching {
            if (lang.supportsTarget) {
                downloadTranslationForPair(lang.code, "en", object : SpeechListener {
                    override fun onProgress(fraction: Float, stage: String) {
                        scope.launch(Dispatchers.Main) { activeDownload = lang.code to (fraction * 0.5f) }
                    }
                    override fun onDone(result: TimelineView?) {
                        runCatching {
                            downloadTranslationForPair("en", lang.code, object : SpeechListener {
                                override fun onProgress(fraction: Float, stage: String) {
                                    scope.launch(Dispatchers.Main) { activeDownload = lang.code to (0.5f + fraction * 0.5f) }
                                }
                                override fun onDone(result: TimelineView?) = listener.onDone(result)
                                override fun onFailed(message: String) = listener.onFailed(message)
                            })
                        }.onFailure { listener.onFailed(it.userMessage) }
                    }
                    override fun onFailed(message: String) = listener.onFailed(message)
                })
            } else {
                downloadTranslationForPair(lang.code, "en", listener)
            }
        }.onFailure {
            activeDownload = null
            onMessage(it.userMessage)
        }
    }

    fun removeLang(lang: CaptionLanguageInfo) {
        scope.launch(Threads.commands) {
            val shared = setOf("en-romance", "romance-en", "en-mul", "mul-en")
            val removed = runCatching {
                if (lang.toEnModel.isNotEmpty() && lang.toEnModel !in shared) deleteTranslationModel(lang.toEnModel)
                if (lang.fromEnModel.isNotEmpty() && lang.fromEnModel !in shared) deleteTranslationModel(lang.fromEnModel)
            }
            withContext(Dispatchers.Main) {
                removed.onSuccess {
                    onChanged()
                    onMessage("Removed ${lang.nativeName} pack")
                }.onFailure { onMessage(it.userMessage) }
            }
        }
    }

    Box(Modifier.fillMaxSize()) {
        Box(
            Modifier.fillMaxSize().background(Color(0x99000000))
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) { if (activeDownload == null) onClose() },
        )
        Column(
            Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .fillMaxHeight(0.8f)
                .clip(RoundedCornerShape(topStart = 14.dp, topEnd = 14.dp))
                .background(Palette.DockSelected)
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) {}
                .navigationBarsPadding()
                .padding(horizontal = 16.dp)
                .padding(bottom = 14.dp),
        ) {
            Box(Modifier.fillMaxWidth().height(52.dp), contentAlignment = Alignment.Center) {
                Text("Offline translation languages", style = Type.BodyStrong.copy(fontSize = 16.sp, color = Palette.Text))
                Box(
                    Modifier.align(Alignment.CenterEnd).size(40.dp).clickable {
                        if (activeDownload != null) runCatching { cancelSpeech() }
                        onClose()
                    },
                    contentAlignment = Alignment.CenterEnd,
                ) { Glyph(LucideIcons.X, Palette.Text, size = 22.dp, description = "Close") }
            }
            Text(
                "Portuguese and English are installed by default. Romance languages (ES, FR, IT, RO) share the default pack; extra languages download on demand.",
                style = Type.Tiny.copy(color = Palette.TextSecondary),
                modifier = Modifier.padding(bottom = 10.dp),
            )
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                languages.forEach { lang ->
                    val fullyReady = lang.readyAsSource && (!lang.supportsTarget || lang.readyAsTarget)
                    val neededBytes = lang.downloadBytesSource + (if (lang.supportsTarget && lang.fromEnModel != lang.toEnModel) lang.downloadBytesTarget else 0UL)
                    val dlProgress = activeDownload?.takeIf { it.first == lang.code }?.second
                    val sharedPack = lang.toEnModel in setOf("", "romance-en", "mul-en") && lang.fromEnModel in setOf("", "en-romance", "en-mul")
                    Row(
                        Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(Color(0xFF2E2E2E))
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(Modifier.weight(1f)) {
                            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text(lang.nativeName, style = Type.BodyStrong.copy(color = Palette.Text))
                                if (lang.isDefault) {
                                    Box(
                                        Modifier.clip(RoundedCornerShape(4.dp)).background(Palette.Accent.copy(alpha = 0.2f))
                                            .padding(horizontal = 5.dp, vertical = 1.dp),
                                    ) { Text("DEFAULT", style = Type.Tiny.copy(color = Palette.Accent, fontSize = 9.sp)) }
                                }
                            }
                            Text(
                                "${lang.name} (${lang.code.uppercase()})" + if (!lang.supportsTarget) " · source only" else "",
                                style = Type.Tiny.copy(color = Palette.TextSecondary),
                            )
                        }
                        when {
                            dlProgress != null -> Text("${(dlProgress * 100).toInt()}%", style = Type.Small.copy(color = Palette.Accent))
                            fullyReady && !lang.isDefault && !sharedPack -> {
                                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Text("Installed", style = Type.Small.copy(color = Color(0xFF4CD964)))
                                    Box(
                                        Modifier.size(30.dp).clip(CircleShape).background(Color(0xFF3E3E3E))
                                            .clickable(enabled = activeDownload == null) { removeLang(lang) },
                                        contentAlignment = Alignment.Center,
                                    ) { Glyph(LucideIcons.Trash2, Palette.Danger, size = 14.dp, description = "Delete") }
                                }
                            }
                            fullyReady -> Text("Installed", style = Type.Small.copy(color = Color(0xFF4CD964)))
                            else -> {
                                Box(
                                    Modifier
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(Color(0xFF3E3E3E))
                                        .clickable(enabled = activeDownload == null) { downloadLang(lang) }
                                        .padding(horizontal = 10.dp, vertical = 6.dp),
                                ) {
                                    Text(
                                        "Get ${mb(neededBytes)}",
                                        style = Type.Small.copy(color = Palette.Accent),
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StyleTabChip(label: String, accent: Color, selected: Boolean, modifier: Modifier = Modifier, onClick: () -> Unit) {
    Row(
        modifier
            .clip(RoundedCornerShape(8.dp))
            .background(if (selected) Color(0xFF3F3F3F) else Color(0xFF252525))
            .then(if (selected) Modifier.border(1.5.dp, accent, RoundedCornerShape(8.dp)) else Modifier)
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        Box(Modifier.size(7.dp).clip(CircleShape).background(accent))
        Spacer(Modifier.width(6.dp))
        Text(
            label,
            style = Type.Small.copy(color = if (selected) Palette.Text else Palette.TextSecondary, fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun MiniChip(label: String, selected: Boolean, onClick: () -> Unit) {
    Box(
        Modifier
            .clip(RoundedCornerShape(14.dp))
            .background(if (selected) Palette.Accent else Color(0xFF3A3A3A))
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 5.dp),
    ) {
        Text(
            label,
            style = Type.Tiny.copy(
                color = if (selected) Palette.OnAccent else Palette.Text,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                fontSize = 11.sp,
            ),
        )
    }
}

@Composable
private fun Hairline() {
    Box(Modifier.fillMaxWidth().padding(horizontal = 14.dp).height(0.5.dp).background(Color(0xFF3D3D3D)))
}

/** A rounded card on the sheet. */
@Composable
private fun Card(content: @Composable () -> Unit) {
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(Color(0xFF2E2E2E))) { content() }
}

/** One setting on the sheet: an icon, its name, and what it is set to, with a chevron when it opens. */
@Composable
private fun SheetRow(icon: androidx.compose.ui.graphics.vector.ImageVector, label: String, value: String, chevron: Boolean, open: Boolean = false, onClick: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().height(52.dp).clickable(enabled = chevron, onClick = onClick).padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Glyph(icon, Palette.Text, size = 20.dp)
        Spacer(Modifier.width(12.dp))
        Text(label, style = Type.Body.copy(fontSize = 15.sp, color = Palette.Text), modifier = Modifier.weight(1f))
        Text(value, style = Type.Body.copy(color = Palette.TextSecondary), maxLines = 1, overflow = TextOverflow.Ellipsis)
        if (chevron) {
            Spacer(Modifier.width(4.dp))
            Glyph(if (open) LucideIcons.ChevronDown else LucideIcons.ChevronRight, Palette.TextSecondary, size = 18.dp)
        }
    }
}

/** A caption look's tile: sample words drawn in it, ringed when chosen. */
@Composable
private fun LookChip(l: CaptionLook, selected: Boolean, onClick: () -> Unit) {
    val faces = rememberFontFaces().toMap()
    Box(
        Modifier.size(72.dp).clip(RoundedCornerShape(8.dp)).background(Color(0xFF3A3A3A))
            .then(if (selected) Modifier.border(2.dp, Color.White, RoundedCornerShape(8.dp)) else Modifier)
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        if (l.name == "Default") {
            Text("Default", style = Type.Small.copy(color = Palette.Text))
            return@Box
        }
        val colour = runCatching { Color(android.graphics.Color.parseColor(l.color)) }.getOrDefault(Color.White)
        Box(
            Modifier.clip(RoundedCornerShape(3.dp)).background(l.plate?.let { runCatching { Color(android.graphics.Color.parseColor(it)) }.getOrNull() } ?: Color.Transparent)
                .padding(horizontal = 4.dp, vertical = 1.dp),
        ) {
            val base = Type.BodyStrong.copy(
                fontSize = 14.sp,
                fontWeight = FontWeight(l.weight),
                fontFamily = l.family?.let { faces[it] },
                shadow = if (l.shadow) androidx.compose.ui.graphics.Shadow(Color(0xCC000000), androidx.compose.ui.geometry.Offset(2f, 3f), 6f) else null,
            )
            if (l.stroke != null) {
                Text("Hi there", style = base.copy(color = Color(android.graphics.Color.parseColor(l.stroke)), drawStyle = Stroke(width = 5f), shadow = null))
            }
            Text("Hi there", style = base.copy(color = colour))
        }
    }
}

/** A small on/off switch drawn as the editor's others are. */
@Composable
private fun Switch(on: Boolean) {
    Box(
        Modifier.size(40.dp, 24.dp).clip(RoundedCornerShape(12.dp)).background(if (on) Palette.Accent else Color(0xFF555555)).padding(3.dp),
        contentAlignment = if (on) Alignment.CenterEnd else Alignment.CenterStart,
    ) { Box(Modifier.size(18.dp).clip(CircleShape).background(Color.White)) }
}

private fun mb(bytes: ULong): String = "%.0f MB".format(bytes.toLong() / 1_048_576.0)
