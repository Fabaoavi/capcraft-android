package io.github.artcraftandroid.capcraft.captions

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream

/**
 * Copies any default speech and translation models packaged inside APK `assets/bundled-models/`
 * into the engine's private data folder (`<filesDir>/engine/`) once on first launch.
 *
 * When the APK is built with `-Pcapcraft.bundleModels=true`, this pre-installs:
 * - `whisper-models/ggml-base-q5_1.bin` (multilingual ASR: PT, EN and 90+ languages)
 * - `translation-models/en-romance/` (English -> PT/ES/FR/IT/RO)
 * - `translation-models/romance-en/` (PT/ES/FR/IT/RO -> English)
 *
 * Writes via a `.part` temporary file and renames atomically so an interrupted copy is never
 * mistaken for an installed model. Reads `bundled-models/manifest.tsv` when present so exact
 * uncompressed byte sizes are verified even when assets are compressed inside the APK.
 */
object BundledModels {
    private const val TAG = "CapCraft.BundledModels"
    private const val ASSET_ROOT = "bundled-models"
    private const val MANIFEST = "manifest.tsv"

    fun installIfPresent(context: Context) {
        val assets = context.assets
        val top = runCatching { assets.list(ASSET_ROOT) }.getOrNull()
        if (top.isNullOrEmpty()) return
        val engineDir = File(context.filesDir, "engine")
        val expectedSizes = readManifest(assets)
        val started = System.currentTimeMillis()
        var copied = 0
        for (entry in top) {
            if (entry == MANIFEST) continue
            copied += copyRecursive(assets, "$ASSET_ROOT/$entry", entry, File(engineDir, entry), expectedSizes)
        }
        if (copied > 0) {
            Log.i(TAG, "Installed $copied bundled model file(s) in ${System.currentTimeMillis() - started} ms")
        }
    }

    private fun readManifest(assets: android.content.res.AssetManager): Map<String, Long> =
        runCatching {
            assets.open("$ASSET_ROOT/$MANIFEST").bufferedReader().useLines { lines ->
                lines.mapNotNull { line ->
                    val parts = line.split('\t')
                    val size = parts.getOrNull(1)?.toLongOrNull() ?: return@mapNotNull null
                    parts[0].trim() to size
                }.toMap()
            }
        }.getOrDefault(emptyMap())

    private fun copyRecursive(
        assets: android.content.res.AssetManager,
        assetPath: String,
        relPath: String,
        target: File,
        expectedSizes: Map<String, Long>,
    ): Int {
        val children = runCatching { assets.list(assetPath) }.getOrNull()
        if (!children.isNullOrEmpty()) {
            target.mkdirs()
            var count = 0
            for (child in children) {
                count += copyRecursive(assets, "$assetPath/$child", "$relPath/$child", File(target, child), expectedSizes)
            }
            return count
        }
        val expectedLength = expectedSizes[relPath]
            ?: runCatching { assets.openFd(assetPath).use { it.length } }.getOrNull()
        if (target.isFile && target.length() > 0L) {
            if (expectedLength == null || target.length() == expectedLength) {
                return 0
            }
        }
        target.parentFile?.mkdirs()
        val part = File(target.parentFile, "${target.name}.part")
        return runCatching {
            assets.open(assetPath).use { input ->
                FileOutputStream(part).use { output ->
                    val buffer = ByteArray(256 * 1024)
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                    }
                    output.flush()
                }
            }
            if (target.exists()) target.delete()
            if (!part.renameTo(target)) {
                part.copyTo(target, overwrite = true)
                part.delete()
            }
            1
        }.onFailure { err ->
            part.delete()
            Log.w(TAG, "Failed extracting bundled asset $assetPath", err)
        }.getOrDefault(0)
    }
}
