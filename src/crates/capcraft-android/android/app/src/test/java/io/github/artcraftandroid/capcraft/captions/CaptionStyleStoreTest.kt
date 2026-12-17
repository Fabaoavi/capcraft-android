package io.github.artcraftandroid.capcraft.captions

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptionStyleStoreTest {
    @Test
    fun parsesBilingualCaptionTracksMetadata() {
        val json = """
            {
              "bilingual": true,
              "primary": { "lang": "pt", "trackId": "t2", "clipIds": ["c1", "c2"], "offsetY": 0.26 },
              "secondary": { "lang": "en", "trackId": "t3", "clipIds": ["c3", "c4"], "offsetY": 0.36 },
              "pairs": [
                { "primaryId": "c1", "secondaryId": "c3" },
                { "primaryId": "c2", "secondaryId": "c4" }
              ]
            }
        """.trimIndent()
        val tracks = CaptionTracksInfo.parse(json)
        assertNotNull(tracks)
        tracks!!
        assertTrue(tracks.bilingual)
        assertEquals("pt", tracks.primaryLang)
        assertEquals("en", tracks.secondaryLang)
        assertEquals(CaptionRole.PRIMARY, tracks.roleOf("c1"))
        assertEquals(CaptionRole.SECONDARY, tracks.roleOf("c4"))
        assertNull(tracks.roleOf("c99"))
        assertEquals("pt", tracks.langOf("c2"))
        assertEquals("en", tracks.langOf("c3"))
        assertEquals(2, tracks.pairs.size)
    }

    @Test
    fun languageStyleRoundTripsThroughJson() {
        val original = LanguageCaptionStyle(
            lookName = "Custom",
            fontFamily = "Montserrat",
            fontSize = 0.031f,
            fontWeight = 800,
            italic = true,
            color = "#ffd60a",
            strokeWidth = 0.004f,
            strokeColor = "#000000",
            background = "#000000aa",
            shadow = true,
            offsetY = 0.34f,
            maxWords = 8,
        )
        val restored = LanguageCaptionStyle.fromJson(original.toJson().toString(), LanguageCaptionStyle.defaultPrimary())
        assertEquals(original, restored)
    }

    @Test
    fun smartOppositeSwapsPortugueseAndEnglish() {
        assertEquals("en", CaptionStyleStore.defaultOpposite("pt"))
        assertEquals("pt", CaptionStyleStore.defaultOpposite("en"))
        assertEquals("en", CaptionStyleStore.defaultOpposite("es"))
        assertEquals("PT", CaptionStyleStore.languageBadge("pt"))
        assertEquals("Português", CaptionStyleStore.languageDisplayName("pt"))
        assertFalse(CaptionTracksInfo.parse("") != null)
    }
}
