package io.github.artcraftandroid.capcraft.ui.editor.panels

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import io.github.artcraftandroid.capcraft.captions.CaptionStyleStore
import io.github.artcraftandroid.capcraft.core.SpeechListener
import io.github.artcraftandroid.capcraft.core.TimelineView
import io.github.artcraftandroid.capcraft.core.cancelSpeech
import io.github.artcraftandroid.capcraft.engine.Threads
import io.github.artcraftandroid.capcraft.engine.clock
import io.github.artcraftandroid.capcraft.engine.userMessage
import io.github.artcraftandroid.capcraft.ui.Glyph
import io.github.artcraftandroid.capcraft.ui.LucideIcons
import io.github.artcraftandroid.capcraft.ui.Palette
import io.github.artcraftandroid.capcraft.ui.Type
import io.github.artcraftandroid.capcraft.ui.editor.EditorViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONObject

private data class BatchEntry(
    val primaryId: String,
    val secondaryId: String?,
    val startUs: Long,
)

/**
 * Edit captions, as the reference's sheet: every caption in one list by its start, the one picked
 * lit, each with a play mark and its time, its words corrected in place (on the timeline as they
 * are typed, one undo step for the whole sitting). In bilingual projects, shows both languages
 * paired under each timestamp with one-tap re-translation.
 */
@Composable
fun BatchEditPanel(vm: EditorViewModel) {
    val clip = vm.selectedClip ?: run { vm.panel = null; return }
    val row = vm.rowOf(clip.id) ?: run { vm.panel = null; return }
    val keyboard = LocalSoftwareKeyboardController.current
    val scope = rememberCoroutineScope()
    val tracks = remember(vm.timeline?.revision) { vm.captionTracks }
    val isBilingual = tracks?.bilingual == true && clip.id in vm.captions

    // the lines as the sheet opened, so the list does not reorder while typing
    val entries = remember(row.trackId, isBilingual) {
        val all = vm.timeline?.rows.orEmpty().flatMap { it.clips }.associateBy { it.id }
        if (isBilingual && tracks.pairs.isNotEmpty()) {
            tracks.pairs.mapNotNull { (pid, sid) ->
                val pClip = all[pid]
                val sClip = all[sid]
                when {
                    pClip != null -> BatchEntry(pid, if (sClip != null) sid else null, pClip.startUs)
                    sClip != null -> BatchEntry(sid, null, sClip.startUs)
                    else -> null
                }
            }.sortedBy { it.startUs }
        } else {
            val captions = vm.captions
            val flat = vm.timeline?.rows.orEmpty().flatMap { it.clips }
            (if (clip.id in captions) flat.filter { it.id in captions } else row.clips.filter { it.kind == "text" })
                .sortedBy { it.startUs }
                .map { BatchEntry(it.id, null, it.startUs) }
        }
    }
    val alive = entries.filter { vm.clip(it.primaryId) != null }
    var picking by remember { mutableStateOf(false) }
    var picked by remember { mutableStateOf(setOf<String>()) }
    var translating by remember { mutableStateOf<String?>(null) }

    DisposableEffect(Unit) {
        onDispose { if (translating != null) runCatching { cancelSpeech() } }
    }

    fun retranslate(primaryIds: List<String>) {
        val s = vm.session ?: return
        vm.endGesture()
        translating = "Translating…"
        val listener = object : SpeechListener {
            override fun onProgress(fraction: Float, stage: String) {
                scope.launch(Dispatchers.Main) {
                    translating = if (stage == "load_translate") "Loading translator…" else "Translating ${(fraction * 100).toInt()}%"
                }
            }
            override fun onDone(result: TimelineView?) {
                scope.launch(Dispatchers.Main) {
                    translating = null
                    if (result != null) {
                        vm.applyView(result)
                        vm.message = "Translation updated"
                    }
                }
            }
            override fun onFailed(message: String) {
                scope.launch(Dispatchers.Main) {
                    translating = null
                    vm.message = message
                }
            }
        }
        scope.launch(Threads.commands) {
            runCatching { s.retranslateCaptions(primaryIds, listener) }
                .onFailure { e -> launch(Dispatchers.Main) { translating = null; vm.message = e.userMessage } }
        }
    }

    fun done() {
        vm.endGesture()
        keyboard?.hide()
        vm.panel = null
    }

    val primaryBadge = tracks?.primaryLang?.let { CaptionStyleStore.languageBadge(it) }
    val secondaryBadge = tracks?.secondaryLang?.let { CaptionStyleStore.languageBadge(it) }

    Column(
        Modifier
            .fillMaxWidth()
            .fillMaxHeight(0.64f)
            .background(Palette.Panel)
            .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) {}
            .navigationBarsPadding()
            .imePadding(),
    ) {
        Box(Modifier.fillMaxWidth().height(50.dp).padding(horizontal = 12.dp)) {
            Text(
                when {
                    translating != null -> translating!!
                    isBilingual && primaryBadge != null && secondaryBadge != null -> "Edit captions ($primaryBadge / $secondaryBadge)"
                    clip.id in vm.captions -> "Edit captions"
                    else -> "Batch edit"
                },
                style = Type.BodyStrong.copy(fontSize = 16.sp, color = Palette.DockText),
                modifier = Modifier.align(Alignment.Center),
            )
            Box(Modifier.size(44.dp).align(Alignment.CenterEnd).clickable(onClick = ::done), contentAlignment = Alignment.Center) {
                Glyph(LucideIcons.Check, Palette.Text, size = 26.dp, description = "Done")
            }
        }
        Box(Modifier.fillMaxWidth().height(1.dp).background(Color(0xFF2E2E2E)))
        LazyColumn(Modifier.fillMaxWidth().weight(1f)) {
            items(alive, key = { it.primaryId }) { entry ->
                val isCurrent = entry.primaryId == vm.selected || (entry.secondaryId != null && entry.secondaryId == vm.selected)
                if (isBilingual && entry.secondaryId != null && vm.clip(entry.secondaryId) != null) {
                    BilingualCaptionLine(
                        vm = vm,
                        primaryId = entry.primaryId,
                        secondaryId = entry.secondaryId,
                        primaryBadge = primaryBadge ?: "L1",
                        secondaryBadge = secondaryBadge ?: "L2",
                        start = entry.startUs,
                        current = isCurrent,
                        tick = if (picking) entry.primaryId in picked else null,
                        busy = translating != null,
                        onTick = { picked = if (entry.primaryId in picked) picked - entry.primaryId else picked + entry.primaryId },
                        onRetranslate = { retranslate(listOf(entry.primaryId)) },
                    )
                } else {
                    CaptionLine(
                        vm = vm,
                        id = entry.primaryId,
                        start = entry.startUs,
                        current = isCurrent,
                        tick = if (picking) entry.primaryId in picked else null,
                        onTick = { picked = if (entry.primaryId in picked) picked - entry.primaryId else picked + entry.primaryId },
                    )
                }
            }
        }
        Box(Modifier.fillMaxWidth().height(1.dp).background(Color(0xFF2E2E2E)))
        Row(Modifier.fillMaxWidth().height(64.dp), horizontalArrangement = Arrangement.SpaceEvenly, verticalAlignment = Alignment.CenterVertically) {
            if (picking) {
                BarItem(LucideIcons.X, "Cancel") { picking = false; picked = emptySet() }
                BarItem(LucideIcons.Trash, if (picked.isEmpty()) "Delete" else "Delete (${picked.size})", enabled = picked.isNotEmpty()) {
                    val gone = buildList {
                        picked.forEach { pid ->
                            add(pid)
                            alive.firstOrNull { it.primaryId == pid }?.secondaryId?.let(::add)
                        }
                    }
                    vm.edit { delete(gone) }
                    picking = false
                    picked = emptySet()
                    if (clip.id in gone) vm.panel = null
                }
            } else {
                BarItem(LucideIcons.SquareCheckBig, "Select", enabled = translating == null) { picking = true }
                if (isBilingual) {
                    BarItem(LucideIcons.RotateCw, "Re-translate all", enabled = translating == null) {
                        retranslate(emptyList())
                    }
                }
            }
        }
    }
}

/** A dock-style item of the sheet's bottom bar: an icon over its name. */
@Composable
private fun BarItem(icon: androidx.compose.ui.graphics.vector.ImageVector, label: String, enabled: Boolean = true, onClick: () -> Unit) {
    val tint = if (enabled) Palette.DockText else Palette.Disabled
    Column(Modifier.clickable(enabled = enabled, onClick = onClick).padding(horizontal = 18.dp, vertical = 6.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Glyph(icon, tint, size = 22.dp)
        Spacer(Modifier.height(4.dp))
        Text(label, style = Type.DockLabel.copy(color = tint))
    }
}

@Composable
private fun BilingualCaptionLine(
    vm: EditorViewModel,
    primaryId: String,
    secondaryId: String,
    primaryBadge: String,
    secondaryBadge: String,
    start: Long,
    current: Boolean,
    tick: Boolean?,
    busy: Boolean,
    onTick: () -> Unit,
    onRetranslate: () -> Unit,
) {
    val pRevision = vm.clip(primaryId)?.json
    val sRevision = vm.clip(secondaryId)?.json
    val pStyle = remember(primaryId, pRevision) { vm.clipJson(primaryId)?.optJSONObject("text") ?: JSONObject() }
    val sStyle = remember(secondaryId, sRevision) { vm.clipJson(secondaryId)?.optJSONObject("text") ?: JSONObject() }
    var pWords by remember(primaryId, pRevision) { mutableStateOf(pStyle.optString("content")) }
    var sWords by remember(secondaryId, sRevision) { mutableStateOf(sStyle.optString("content")) }

    Column(
        Modifier
            .fillMaxWidth()
            .background(if (current) Color(0xFF333333) else Palette.Panel)
            .clickable { if (tick != null) onTick() else { vm.selected = primaryId; vm.scrub(start) } }
            .padding(horizontal = 14.dp, vertical = 8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (tick != null) {
                Box(
                    Modifier.size(20.dp).clip(CircleShape)
                        .then(if (tick) Modifier.background(Palette.Accent) else Modifier.border(1.5.dp, Palette.TextSecondary, CircleShape)),
                    contentAlignment = Alignment.Center,
                ) { if (tick) Glyph(LucideIcons.Check, Color.Black, size = 13.dp) }
                Spacer(Modifier.width(10.dp))
            } else {
                Box(
                    Modifier.size(28.dp).clickable {
                        vm.selected = primaryId
                        vm.scrub(start)
                        vm.start()
                    },
                    contentAlignment = Alignment.Center,
                ) { Glyph(LucideIcons.Play, if (current) Palette.Text else Palette.TextSecondary, size = 14.dp, description = "Play") }
            }
            Text(clock(start), style = Type.Small.copy(color = if (current) Palette.Text else Palette.TextSecondary), modifier = Modifier.width(48.dp))
            LangPill(primaryBadge, Palette.CaptionClip)
            Spacer(Modifier.width(8.dp))
            BasicTextField(
                value = pWords,
                onValueChange = {
                    pWords = it
                    vm.patch(primaryId, JSONObject().put("text", JSONObject(pStyle.toString()).put("content", it)), gesture = "batch-edit")
                },
                enabled = tick == null && !busy,
                textStyle = Type.Body.copy(color = if (current) Palette.Text else Palette.TextSecondary, fontSize = 15.sp),
                cursorBrush = SolidColor(Palette.Accent),
                modifier = Modifier.weight(1f).padding(vertical = 4.dp),
            )
            if (tick == null) {
                Box(
                    Modifier.size(30.dp).clickable(enabled = !busy, onClick = onRetranslate),
                    contentAlignment = Alignment.Center,
                ) {
                    Glyph(LucideIcons.RotateCw, if (busy) Palette.Disabled else Palette.Accent, size = 15.dp, description = "Re-translate")
                }
            }
        }
        Spacer(Modifier.height(4.dp))
        Row(Modifier.padding(start = 76.dp), verticalAlignment = Alignment.CenterVertically) {
            LangPill(secondaryBadge, Palette.CaptionSecondaryClip)
            Spacer(Modifier.width(8.dp))
            BasicTextField(
                value = sWords,
                onValueChange = {
                    sWords = it
                    vm.patch(secondaryId, JSONObject().put("text", JSONObject(sStyle.toString()).put("content", it)), gesture = "batch-edit")
                },
                enabled = tick == null && !busy,
                textStyle = Type.Body.copy(color = if (current) Color(0xFFFFE57F) else Palette.TextSecondary, fontSize = 14.sp),
                cursorBrush = SolidColor(Palette.Accent),
                modifier = Modifier.weight(1f).padding(vertical = 3.dp),
            )
        }
    }
    Box(Modifier.fillMaxWidth().height(0.5.dp).background(Color(0xFF282828)))
}

@Composable
private fun LangPill(text: String, bg: Color) {
    Box(
        Modifier.clip(RoundedCornerShape(4.dp)).background(bg.copy(alpha = 0.25f))
            .border(1.dp, bg.copy(alpha = 0.65f), RoundedCornerShape(4.dp))
            .padding(horizontal = 5.dp, vertical = 1.dp),
    ) {
        Text(text, style = Type.Tiny.copy(color = Palette.Text, fontSize = 10.sp))
    }
}

@Composable
private fun CaptionLine(vm: EditorViewModel, id: String, start: Long, current: Boolean, tick: Boolean?, onTick: () -> Unit) {
    val style = remember(id) { vm.clipJson(id)?.optJSONObject("text") ?: JSONObject() }
    var words by remember(id) { mutableStateOf(style.optString("content")) }
    Row(
        Modifier
            .fillMaxWidth()
            .background(if (current) Color(0xFF333333) else Palette.Panel)
            .clickable { if (tick != null) onTick() else { vm.selected = id; vm.scrub(start) } }
            .padding(horizontal = 14.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (tick != null) {
            Box(
                Modifier.size(20.dp).clip(CircleShape)
                    .then(if (tick) Modifier.background(Palette.Accent) else Modifier.border(1.5.dp, Palette.TextSecondary, CircleShape)),
                contentAlignment = Alignment.Center,
            ) { if (tick) Glyph(LucideIcons.Check, Color.Black, size = 13.dp) }
            Spacer(Modifier.width(10.dp))
        } else {
            // plays from this line
            Box(
                Modifier.size(28.dp).clickable {
                    vm.selected = id
                    vm.scrub(start)
                    vm.start()
                },
                contentAlignment = Alignment.Center,
            ) { Glyph(LucideIcons.Play, if (current) Palette.Text else Palette.TextSecondary, size = 14.dp, description = "Play") }
        }
        Text(clock(start), style = Type.Small.copy(color = if (current) Palette.Text else Palette.TextSecondary), modifier = Modifier.width(48.dp))
        BasicTextField(
            value = words,
            onValueChange = {
                words = it
                // one undo step for the whole sitting of corrections
                vm.patch(id, JSONObject().put("text", JSONObject(style.toString()).put("content", it)), gesture = "batch-edit")
            },
            enabled = tick == null,
            textStyle = Type.Body.copy(color = if (current) Palette.Text else Palette.TextSecondary, fontSize = 15.sp),
            cursorBrush = SolidColor(Palette.Accent),
            modifier = Modifier.weight(1f).padding(vertical = 10.dp),
        )
    }
}
