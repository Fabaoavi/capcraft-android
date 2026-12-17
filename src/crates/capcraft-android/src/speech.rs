// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer and Concat contributors
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! Speech on the phone, all of it local: captions from what is said in the
//! clips (whisper.cpp) and voices reading titles aloud (Kokoro and Pocket
//! through sherpa-onnx). The models are downloaded on first use, checked
//! against their digests, and kept in the engine's folder.

use std::sync::{Arc, OnceLock};

use concat_project::Command;
use concat_project::model::{ClipKind, TextStyle};
use concat_speech::transcribe::TranscribeRequest;
use concat_speech::tts::SpeakRequest;
use concat_speech::{DownloadProgress, JobStage, Speech, Transcriber, Translator};

use crate::lanes::RowKind;
use crate::session::MobileSession;
use crate::{MobileError, context};

fn transcriber() -> &'static Transcriber {
    static ONE: OnceLock<Transcriber> = OnceLock::new();
    ONE.get_or_init(Transcriber::new)
}

fn translator() -> &'static Translator {
    static ONE: OnceLock<Translator> = OnceLock::new();
    ONE.get_or_init(Translator::new)
}

fn speech() -> &'static Speech {
    static ONE: OnceLock<Speech> = OnceLock::new();
    ONE.get_or_init(Speech::new)
}

/// What a long speech job reports.
#[uniffi::export(with_foreign)]
pub trait SpeechListener: Send + Sync {
    /// How far along it is, 0 to 1, and what it is doing ("download",
    /// "unpack", "read", "load", "work").
    fn on_progress(&self, fraction: f32, stage: String);
    /// It finished: `result` is the view after the edit, or empty for a
    /// download.
    fn on_done(&self, result: Option<crate::session::TimelineView>);
    /// It failed or was cancelled.
    fn on_failed(&self, message: String);
}

/// One line of the transcript: what was said, from when to when on the
/// timeline.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TranscriptLine {
    /// Where it starts, microseconds into the timeline.
    pub start_us: i64,
    /// Where it ends.
    pub end_us: i64,
    /// The words.
    pub text: String,
}

/// What a transcript job reports.
#[uniffi::export(with_foreign)]
pub trait TranscriptListener: Send + Sync {
    /// How far along it is, 0 to 1, and what it is doing.
    fn on_progress(&self, fraction: f32, stage: String);
    /// It finished with these lines, in time order.
    fn on_done(&self, lines: Vec<TranscriptLine>);
    /// It failed or was cancelled.
    fn on_failed(&self, message: String);
}

/// What is heard on the timeline: each audible clip's window of its file,
/// with where the clip starts and its speed, to be heard with `model_id` and
/// optional spoken `language` (`None` or `"auto"` to auto-detect).
fn heard(
    session: &MobileSession,
    model_id: &str,
    language: Option<&str>,
) -> Result<Vec<(f64, f64, TranscribeRequest)>, MobileError> {
    let lang = language
        .map(str::trim)
        .filter(|code| !code.is_empty() && !code.eq_ignore_ascii_case("auto"))
        .map(str::to_owned);
    session.with_session(|session| {
        let project = session.project();
        Ok(project
            .active()
            .clips
            .iter()
            .filter(|clip| {
                clip.muted != Some(true)
                    && match clip.kind {
                        ClipKind::Audio => true,
                        ClipKind::Video => project
                            .media
                            .iter()
                            .any(|item| item.id == clip.media_id && item.has_audio),
                        _ => false,
                    }
            })
            .filter_map(|clip| {
                let media = project.media.iter().find(|item| item.id == clip.media_id)?;
                Some((
                    clip.start,
                    clip.speed,
                    TranscribeRequest {
                        path: media.path.clone(),
                        audio_stream: clip.audio_stream,
                        source_start: clip.source_start,
                        window: clip.duration * clip.speed,
                        model_id: model_id.to_owned(),
                        language: lang.clone(),
                    },
                ))
            })
            .collect())
    })
}

/// A downloadable model.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SpeechModel {
    /// The id the engine knows it by.
    pub id: String,
    /// The engine's name for it.
    pub label: String,
    /// "whisper", "kokoro" or "pocket".
    pub family: String,
    /// About how big the download is.
    pub size_bytes: u64,
    /// Whether it is on the phone.
    pub downloaded: bool,
}

/// A voice a model reads with.
#[derive(Debug, Clone, uniffi::Record)]
pub struct Voice {
    /// The engine's number for it.
    pub id: i32,
    /// Its name.
    pub name: String,
    /// "kokoro" or "pocket" (the model family it needs).
    pub family: String,
}

fn family_name(family: &concat_speech::tts::Family) -> String {
    serde_json::to_value(family)
        .ok()
        .and_then(|value| value.as_str().map(str::to_lowercase))
        .unwrap_or_default()
}

/// A supported caption language and its on-device translation readiness.
#[derive(Debug, Clone, uniffi::Record)]
pub struct CaptionLanguageInfo {
    /// ISO 639-1 code (e.g. `"pt"`, `"en"`, `"es"`).
    pub code: String,
    /// English display name.
    pub name: String,
    /// Native display name (e.g. `"Português"`).
    pub native_name: String,
    /// True for the default pre-installed languages (Portuguese and English).
    pub is_default: bool,
    /// Translation model id from this language to English (empty for `"en"`).
    pub to_en_model: String,
    /// Translation model id from English to this language (empty for `"en"` or unsupported).
    pub from_en_model: String,
    /// Whether translating FROM this language is ready offline.
    pub ready_as_source: bool,
    /// Whether translating TO this language is ready offline.
    pub ready_as_target: bool,
    /// Whether this language can be chosen as a translation target.
    pub supports_target: bool,
    /// Bytes still needed to download for using this language as source.
    pub download_bytes_source: u64,
    /// Bytes still needed to download for using this language as target.
    pub download_bytes_target: u64,
}

/// Visual and layout settings for one language's caption track.
#[derive(Debug, Clone, uniffi::Record)]
pub struct CaptionTrackConfig {
    /// ISO 639-1 language code (`"pt"`, `"en"`, etc.).
    pub lang: String,
    /// Font family name (e.g. `"Inter"`, `"Montserrat"`).
    pub font_family: String,
    /// Cap height as a fraction of frame height (e.g. `0.034`).
    pub font_size: f64,
    /// CSS weight `100..=900`.
    pub font_weight: f64,
    /// Italic flag.
    pub italic: bool,
    /// Text fill colour (`"#ffffff"`).
    pub color: String,
    /// Stroke thickness as a fraction of frame height (`0.0` for none).
    pub stroke_width: f64,
    /// Stroke colour (`"#000000"`).
    pub stroke_color: String,
    /// Plate background colour (`"#000000"` or `""` for none).
    pub background: String,
    /// Drop shadow toggle.
    pub shadow: bool,
    /// Vertical offset on the frame (e.g. `0.26` upper line, `0.36` lower line).
    pub offset_y: f64,
    /// Maximum words per caption cue (default `6`).
    pub max_words: u32,
}

/// Every supported caption language, with Portuguese and English first.
#[uniffi::export]
pub fn caption_languages() -> Result<Vec<CaptionLanguageInfo>, MobileError> {
    let statuses = Translator::languages_status(&context()?.dirs)?;
    Ok(statuses
        .into_iter()
        .map(|s| CaptionLanguageInfo {
            code: s.code,
            name: s.name,
            native_name: s.native_name,
            is_default: s.is_default,
            to_en_model: s.to_en_model,
            from_en_model: s.from_en_model,
            ready_as_source: s.ready_as_source,
            ready_as_target: s.ready_as_target,
            supports_target: s.supports_target,
            download_bytes_source: s.download_bytes_source,
            download_bytes_target: s.download_bytes_target,
        })
        .collect())
}

/// The downloadable on-device translation models (OPUS-MT INT8 ONNX).
#[uniffi::export]
pub fn translation_models() -> Result<Vec<SpeechModel>, MobileError> {
    let statuses = Translator::status(&context()?.dirs)?;
    Ok(statuses
        .into_iter()
        .map(|model| SpeechModel {
            id: model.id,
            label: model.label,
            family: "translate".to_owned(),
            size_bytes: model.size_bytes,
            downloaded: model.downloaded,
        })
        .collect())
}

/// Bytes that still need to be downloaded to translate `source_lang` -> `target_lang`.
#[uniffi::export]
pub fn required_translation_bytes(
    source_lang: String,
    target_lang: String,
) -> Result<u64, MobileError> {
    Ok(Translator::required_download_bytes(
        &context()?.dirs,
        &source_lang,
        &target_lang,
    )?)
}

/// Downloads whatever on-device translation model(s) are missing for
/// `source_lang` -> `target_lang` on a background thread.
#[uniffi::export]
pub fn download_translation_for_pair(
    source_lang: String,
    target_lang: String,
    listener: Arc<dyn SpeechListener>,
) -> Result<(), MobileError> {
    let dirs = context()?.dirs.clone();
    std::thread::Builder::new()
        .name("capcraft-translate-dl".to_owned())
        .spawn(move || {
            let report = |progress: DownloadProgress| report_download(&listener, progress);
            match translator().download_for_pair(&dirs, &source_lang, &target_lang, report) {
                Ok(()) => listener.on_done(None),
                Err(message) => listener.on_failed(message),
            }
        })
        .map_err(|error| MobileError::Failed(format!("could not start the download: {error}")))?;
    Ok(())
}

/// Deletes a downloaded on-device translation model to free storage.
#[uniffi::export]
pub fn delete_translation_model(id: String) -> Result<(), MobileError> {
    Ok(translator().delete_model(&context()?.dirs, &id)?)
}

/// Deletes a downloaded Whisper caption model to free storage.
#[uniffi::export]
pub fn delete_caption_model(id: String) -> Result<(), MobileError> {
    Ok(transcriber().delete_model(&context()?.dirs, &id)?)
}

/// The caption models.
#[uniffi::export]
pub fn caption_models() -> Result<Vec<SpeechModel>, MobileError> {
    let status = Transcriber::status(&context()?.dirs)?;
    Ok(status
        .models
        .into_iter()
        .map(|model| SpeechModel {
            id: model.id,
            label: model.label,
            family: "whisper".to_owned(),
            size_bytes: model.size_bytes,
            downloaded: model.downloaded,
        })
        .collect())
}

/// The voice models.
#[uniffi::export]
pub fn voice_models() -> Result<Vec<SpeechModel>, MobileError> {
    let status = Speech::status(&context()?.dirs)?;
    Ok(status
        .models
        .into_iter()
        .filter(|model| family_name(&model.family) != "chatterbox")
        .map(|model| SpeechModel {
            id: model.id,
            label: model.label,
            family: family_name(&model.family),
            size_bytes: model.size_bytes,
            downloaded: model.downloaded,
        })
        .collect())
}

/// The voices.
#[uniffi::export]
pub fn voices() -> Result<Vec<Voice>, MobileError> {
    let status = Speech::status(&context()?.dirs)?;
    Ok(status
        .voices
        .into_iter()
        .filter(|voice| family_name(&voice.family) != "chatterbox")
        .map(|voice| Voice {
            id: voice.id,
            name: voice.name,
            family: family_name(&voice.family),
        })
        .collect())
}

fn report_download(listener: &Arc<dyn SpeechListener>, progress: DownloadProgress) {
    let fraction = if progress.total > 0 {
        (progress.received as f32 / progress.total as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let stage = if progress.unpacking {
        "unpack"
    } else {
        "download"
    };
    listener.on_progress(fraction, stage.to_owned());
}

/// Downloads a caption model (whisper) or a voice model, on a thread of its
/// own.
#[uniffi::export]
pub fn download_speech_model(
    id: String,
    family: String,
    listener: Arc<dyn SpeechListener>,
) -> Result<(), MobileError> {
    let dirs = context()?.dirs.clone();
    std::thread::Builder::new()
        .name("capcraft-download".to_owned())
        .spawn(move || {
            let report = |progress: DownloadProgress| report_download(&listener, progress);
            let result = if family == "whisper" {
                transcriber().download_model(&dirs, &id, report)
            } else if family == "translate" {
                translator().download_model(&dirs, &id, report)
            } else {
                speech().download_model(&dirs, &id, report)
            };
            match result {
                Ok(()) => listener.on_done(None),
                Err(message) => listener.on_failed(message),
            }
        })
        .map_err(|error| MobileError::Failed(format!("could not start the download: {error}")))?;
    Ok(())
}

/// Stops any download, transcription, translation or speech job in progress.
#[uniffi::export]
pub fn cancel_speech() {
    transcriber().cancel_download();
    transcriber().cancel();
    translator().cancel_download();
    translator().cancel();
    speech().cancel_download();
    speech().cancel();
}

fn stage_of(stage: JobStage) -> (f32, String) {
    match stage {
        JobStage::Reading => (0.0, "read".to_owned()),
        JobStage::Loading => (0.0, "load".to_owned()),
        JobStage::Working { done, .. } => (done, "work".to_owned()),
    }
}

/// The most words one caption shows: phrases short enough to read at a
/// glance, as phone editors' captions are.
const WORDS_PER_CAPTION: usize = 6;

/// Splits `text` into `count` balanced chunks, supporting both whitespace-delimited
/// languages and spaceless scripts (CJK / Thai).
fn split_into_chunks(text: &str, count: usize) -> Vec<String> {
    let count = count.max(1);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return vec![String::new(); count];
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() > 1 {
        let actual = count.min(words.len());
        let mut pieces = Vec::with_capacity(actual);
        let mut cursor = 0usize;
        for i in 0..actual {
            let remaining_words = words.len() - cursor;
            let remaining_slots = actual - i;
            let take = remaining_words.div_ceil(remaining_slots);
            pieces.push(words[cursor..cursor + take].join(" "));
            cursor += take;
        }
        return pieces;
    }
    // Single token or spaceless script (Japanese, Chinese, Thai): split by characters.
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= 1 || count == 1 {
        return vec![trimmed.to_owned()];
    }
    let actual = count.min(chars.len());
    let mut pieces = Vec::with_capacity(actual);
    let mut cursor = 0usize;
    for i in 0..actual {
        let remaining_chars = chars.len() - cursor;
        let remaining_slots = actual - i;
        let take = remaining_chars.div_ceil(remaining_slots);
        pieces.push(chars[cursor..cursor + take].iter().collect());
        cursor += take;
    }
    pieces
}

/// Estimates the natural chunk count for `text` given `max_words` per caption.
fn desired_chunk_count(text: &str, max_words: usize) -> usize {
    let max_words = max_words.clamp(2, 20);
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() > 1 {
        words.len().div_ceil(max_words).max(1)
    } else {
        // Spaceless script fallback: ~3 CJK chars roughly equal one word.
        let max_chars = max_words * 3;
        text.chars().count().div_ceil(max_chars).max(1)
    }
}

/// Splits one phrase into captions of up to `max_words` words each.
fn chunks_with_limit(from: f64, to: f64, text: &str, max_words: usize) -> Vec<(f64, f64, String)> {
    let count = desired_chunk_count(text, max_words);
    let pieces = split_into_chunks(text, count);
    if pieces.len() <= 1 {
        return vec![(from, to, pieces.into_iter().next().unwrap_or_default())];
    }
    let weights: Vec<usize> = pieces
        .iter()
        .map(|piece| piece.chars().count().max(1))
        .collect();
    let total: usize = weights.iter().sum::<usize>().max(1);
    let mut at = from;
    pieces
        .into_iter()
        .zip(weights)
        .map(|(piece, weight)| {
            let length = (to - from) * weight as f64 / total as f64;
            let caption = (at, at + length, piece);
            at += length;
            caption
        })
        .collect()
}

/// One timed caption cue: `(start_seconds, end_seconds, text)`.
pub(crate) type Cue = (f64, f64, String);

/// Splits one original phrase and its full-sentence translation into aligned
/// `(primary_cues, secondary_cues)` with identical timestamps per pair.
pub(crate) fn align_bilingual_chunks(
    from: f64,
    to: f64,
    primary_text: &str,
    secondary_text: &str,
    max_words_primary: usize,
    max_words_secondary: usize,
) -> (Vec<Cue>, Vec<Cue>) {
    let p_want = desired_chunk_count(primary_text, max_words_primary);
    let s_want = desired_chunk_count(secondary_text, max_words_secondary);
    let p_max = primary_text.split_whitespace().count().max(1);
    let s_max = secondary_text.split_whitespace().count().max(1);
    let p_cap = if p_max > 1 {
        p_max
    } else {
        primary_text.chars().count().max(1)
    };
    let s_cap = if s_max > 1 {
        s_max
    } else {
        secondary_text.chars().count().max(1)
    };
    let count = p_want.max(s_want).min(p_cap).min(s_cap).max(1);
    let p_pieces = split_into_chunks(primary_text, count);
    let s_pieces = split_into_chunks(secondary_text, count);
    let pairs = p_pieces.len().min(s_pieces.len()).max(1);

    let weights: Vec<usize> = p_pieces
        .iter()
        .take(pairs)
        .map(|piece| piece.chars().count().max(1))
        .collect();
    let total: usize = weights.iter().sum::<usize>().max(1);
    let mut at = from;
    let mut out_p = Vec::with_capacity(pairs);
    let mut out_s = Vec::with_capacity(pairs);
    for idx in 0..pairs {
        let length = (to - from) * weights[idx] as f64 / total as f64;
        let end = if idx + 1 == pairs { to } else { at + length };
        out_p.push((at, end, p_pieces[idx].clone()));
        out_s.push((at, end, s_pieces[idx].clone()));
        at = end;
    }
    (out_p, out_s)
}

/// A recognised phrase cut into captions of a few words each, the time
/// shared out by how many letters each holds.
fn chunks(from: f64, to: f64, text: &str) -> Vec<(f64, f64, String)> {
    chunks_with_limit(from, to, text, WORDS_PER_CAPTION)
}

/// Converts a [`CaptionTrackConfig`] into a [`TextStyle`] for `text`.
fn style_from_config(text: &str, cfg: &CaptionTrackConfig) -> TextStyle {
    TextStyle {
        content: text.to_owned(),
        font_family: if cfg.font_family.trim().is_empty() {
            "Inter".to_owned()
        } else {
            cfg.font_family.clone()
        },
        font_size: cfg.font_size.clamp(0.012, 0.2),
        font_weight: cfg.font_weight.clamp(100.0, 900.0),
        italic: cfg.italic,
        color: if cfg.color.trim().is_empty() {
            "#ffffff".to_owned()
        } else {
            cfg.color.clone()
        },
        stroke_width: cfg.stroke_width.max(0.0),
        stroke_color: if cfg.stroke_color.trim().is_empty() {
            "#000000".to_owned()
        } else {
            cfg.stroke_color.clone()
        },
        background: cfg.background.clone(),
        shadow: cfg.shadow,
        max_width: 0.86,
        ..TextStyle::default()
    }
}

/// The look of a caption: white words with a dark outline, low on the frame.
fn caption_style(text: &str) -> TextStyle {
    TextStyle {
        content: text.to_owned(),
        font_family: "Inter".to_owned(),
        font_size: 0.034,
        font_weight: 700.0,
        stroke_width: 0.004,
        stroke_color: "#000000".to_owned(),
        shadow: false,
        max_width: 0.8,
        ..TextStyle::default()
    }
}

#[uniffi::export]
impl MobileSession {
    /// Captions from what is said in every audible clip, with `model_id`,
    /// placed as titles on a text row of their own: one per phrase, at the
    /// time it is said. Runs on a thread of its own; one undo step.
    pub fn auto_captions(
        self: Arc<Self>,
        model_id: String,
        replace: bool,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        self.caption(model_id, replace, false, listener)
    }

    /// Lyrics: [`MobileSession::auto_captions`] of what is sung, each
    /// sound's file first cleaned to its voice (as Isolate voice does, and
    /// kept for it) so the music under the singing does not drown it.
    pub fn auto_lyrics(
        self: Arc<Self>,
        model_id: String,
        replace: bool,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        self.caption(model_id, replace, true, listener)
    }

    /// Bilingual (or monolingual with explicit language and per-language style)
    /// automatic captions from what is said or sung on the timeline.
    ///
    /// When `target_lang` is `Some` and differs from the spoken (or detected)
    /// language, translates full Whisper segments on-device through OPUS-MT
    /// ONNX and places both languages on two synchronized text tracks in a
    /// single atomic undo step, each styled with its own [`CaptionTrackConfig`].
    #[allow(clippy::too_many_arguments)]
    pub fn auto_captions_bilingual(
        self: Arc<Self>,
        model_id: String,
        source_lang: String,
        target_lang: Option<String>,
        primary_style: CaptionTrackConfig,
        secondary_style: Option<CaptionTrackConfig>,
        replace: bool,
        lyrics: bool,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        let dirs = context()?.dirs.clone();
        let mut windows = heard(&self, &model_id, Some(&source_lang))?;
        if windows.is_empty() {
            return Err(MobileError::Failed(
                "There is no sound on the timeline to caption.".to_owned(),
            ));
        }
        let project = self.with_session(|session| Ok(session.path().to_owned()))?;
        std::thread::Builder::new()
            .name("capcraft-captions".to_owned())
            .spawn(move || {
                let want_bilingual = target_lang
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|t| !t.is_empty());
                let (sep_w, rec_w, tr_w) = match (lyrics, want_bilingual) {
                    (true, true) => (0.30_f32, 0.45_f32, 0.25_f32),
                    (true, false) => (0.45_f32, 0.55_f32, 0.0_f32),
                    (false, true) => (0.0_f32, 0.65_f32, 0.35_f32),
                    (false, false) => (0.0_f32, 1.0_f32, 0.0_f32),
                };

                if lyrics {
                    let count = windows.len() as f32;
                    for (index, (_, _, request)) in windows.iter_mut().enumerate() {
                        let base = index as f32;
                        let clean = crate::voice::cleaned(
                            std::path::Path::new(&project),
                            &request.path,
                            &|fraction, stage| {
                                listener.on_progress(
                                    (base + fraction) / count * sep_w,
                                    if stage == "work" {
                                        "separate".to_owned()
                                    } else {
                                        stage.to_owned()
                                    },
                                );
                                true
                            },
                        );
                        match clean {
                            Ok(path) => request.path = path.to_string_lossy().into_owned(),
                            Err(message) => {
                                listener.on_failed(message);
                                return;
                            }
                        }
                    }
                }

                // Stage 1: Whisper transcription keeping full segments so the
                // translator has sentence-level context before chunking.
                let count = windows.len() as f32;
                let mut raw_segments: Vec<(f64, f64, String)> = Vec::new();
                let mut detected_lang: Option<String> = None;
                for (index, (start, speed, request)) in windows.iter().enumerate() {
                    let listener_for_progress = Arc::clone(&listener);
                    let base = index as f32;
                    let result =
                        transcriber().transcribe_with_language(&dirs, request, move |stage| {
                            let (done, name) = stage_of(stage);
                            let fraction = sep_w + ((base + done) / count) * rec_w;
                            let ui_stage = if name == "work" {
                                "recognize".to_owned()
                            } else {
                                name
                            };
                            listener_for_progress.on_progress(fraction, ui_stage);
                        });
                    match result {
                        Ok(output) => {
                            if detected_lang.is_none() && !output.language.is_empty() {
                                detected_lang = Some(output.language);
                            }
                            for segment in output.segments {
                                let text = segment.text.trim().to_owned();
                                if text.is_empty() {
                                    continue;
                                }
                                let from = start + segment.start / speed.max(1e-6);
                                let to = start + segment.end / speed.max(1e-6);
                                if to - from > 0.05 {
                                    raw_segments.push((from, to, text));
                                }
                            }
                        }
                        Err(message) => {
                            listener.on_failed(message);
                            return;
                        }
                    }
                }
                if raw_segments.is_empty() {
                    listener.on_failed("No speech was found.".to_owned());
                    return;
                }
                raw_segments.sort_by(|a, b| a.0.total_cmp(&b.0));

                let actual_source = {
                    let norm = concat_speech::translate::normalize_lang(&source_lang);
                    if norm.is_empty() || norm == "auto" {
                        detected_lang
                            .as_deref()
                            .map(concat_speech::translate::normalize_lang)
                            .unwrap_or_else(|| "pt".to_owned())
                    } else {
                        norm
                    }
                };

                // Resolve target language (with smart PT <-> EN swap when auto
                // detected language collides with the default target).
                let resolved_target = target_lang.and_then(|raw| {
                    let norm = concat_speech::translate::normalize_lang(&raw);
                    if norm.is_empty() {
                        return None;
                    }
                    if norm == "auto" {
                        return Some(if actual_source == "pt" {
                            "en".to_owned()
                        } else {
                            "pt".to_owned()
                        });
                    }
                    if norm == actual_source {
                        if source_lang.eq_ignore_ascii_case("auto") {
                            return Some(if actual_source == "pt" {
                                "en".to_owned()
                            } else {
                                "pt".to_owned()
                            });
                        }
                        return None;
                    }
                    Some(norm)
                });

                let mut primary_cfg = primary_style;
                primary_cfg.lang = actual_source.clone();

                let mut primary_cues: Vec<(f64, f64, String)> = Vec::new();
                let mut secondary_cues: Vec<(f64, f64, String)> = Vec::new();
                let mut final_secondary_cfg: Option<CaptionTrackConfig> = None;

                if let Some(tgt_lang) = resolved_target {
                    let sentences: Vec<String> =
                        raw_segments.iter().map(|(_, _, t)| t.clone()).collect();
                    let listener_for_progress = Arc::clone(&listener);
                    let translated = translator().translate_batch(
                        &dirs,
                        &actual_source,
                        &tgt_lang,
                        &sentences,
                        move |stage| {
                            let (done, name) = stage_of(stage);
                            let fraction = sep_w + rec_w + done * tr_w;
                            let ui_stage = if name == "load" {
                                "load_translate".to_owned()
                            } else {
                                "translate".to_owned()
                            };
                            listener_for_progress.on_progress(fraction, ui_stage);
                        },
                    );
                    let translated_sentences = match translated {
                        Ok(lines) => lines,
                        Err(message) => {
                            listener.on_failed(message);
                            return;
                        }
                    };
                    let mut sec_cfg = secondary_style.unwrap_or_else(|| CaptionTrackConfig {
                        lang: tgt_lang.clone(),
                        font_family: primary_cfg.font_family.clone(),
                        font_size: (primary_cfg.font_size * 0.85).max(0.022),
                        font_weight: 600.0,
                        italic: false,
                        color: "#ffd60a".to_owned(),
                        stroke_width: 0.004,
                        stroke_color: "#000000".to_owned(),
                        background: String::new(),
                        shadow: false,
                        offset_y: (primary_cfg.offset_y + 0.09).min(0.45),
                        max_words: primary_cfg.max_words,
                    });
                    sec_cfg.lang = tgt_lang;
                    let max_p = primary_cfg.max_words.max(2) as usize;
                    let max_s = sec_cfg.max_words.max(2) as usize;
                    for ((from, to, orig), trans) in
                        raw_segments.into_iter().zip(translated_sentences)
                    {
                        let trans_text = if trans.trim().is_empty() {
                            orig.clone()
                        } else {
                            trans
                        };
                        let (p_chunks, s_chunks) =
                            align_bilingual_chunks(from, to, &orig, &trans_text, max_p, max_s);
                        primary_cues.extend(p_chunks);
                        secondary_cues.extend(s_chunks);
                    }
                    // Prevent overlaps identically across both tracks so pairs stay locked.
                    for i in 1..primary_cues.len() {
                        if primary_cues[i].0 < primary_cues[i - 1].1 {
                            primary_cues[i - 1].1 = primary_cues[i].0;
                            if i - 1 < secondary_cues.len() {
                                secondary_cues[i - 1].1 = primary_cues[i].0;
                            }
                        }
                    }
                    final_secondary_cfg = Some(sec_cfg);
                } else {
                    let max_p = primary_cfg.max_words.max(2) as usize;
                    for (from, to, text) in raw_segments {
                        primary_cues.extend(chunks_with_limit(from, to, &text, max_p));
                    }
                    for i in 1..primary_cues.len() {
                        if primary_cues[i].0 < primary_cues[i - 1].1 {
                            primary_cues[i - 1].1 = primary_cues[i].0;
                        }
                    }
                }

                let placed = self.place_bilingual_captions(
                    &primary_cues,
                    &primary_cfg,
                    final_secondary_cfg
                        .as_ref()
                        .map(|cfg| (secondary_cues.as_slice(), cfg)),
                    replace,
                );
                match placed {
                    Ok(view) => listener.on_done(Some(view)),
                    Err(error) => listener.on_failed(error.to_string()),
                }
            })
            .map_err(|error| MobileError::Failed(format!("could not start: {error}")))?;
        Ok(())
    }

    /// Re-translates edited primary caption clips (or every primary caption
    /// when `clip_ids` is empty) into their paired secondary clips using the
    /// project's stored bilingual language pair.
    pub fn retranslate_captions(
        self: Arc<Self>,
        clip_ids: Vec<String>,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        let dirs = context()?.dirs.clone();
        let (source_lang, target_lang, pairs) = self.with_session(|session| {
            let timeline = session.project().active();
            let meta = caption_tracks_meta(timeline).ok_or_else(|| {
                MobileError::Failed(
                    "This project has no bilingual captions to re-translate.".to_owned(),
                )
            })?;
            let sec = meta.secondary.as_ref().ok_or_else(|| {
                MobileError::Failed("This project has no second caption language.".to_owned())
            })?;
            let filter_set: std::collections::HashSet<&str> =
                clip_ids.iter().map(String::as_str).collect();
            let mut work = Vec::new();
            for pair in &meta.pairs {
                if !filter_set.is_empty() && !filter_set.contains(pair.primary_id.as_str()) {
                    continue;
                }
                let Some(p_clip) = timeline.clips.iter().find(|c| c.id == pair.primary_id) else {
                    continue;
                };
                let Some(s_clip) = timeline.clips.iter().find(|c| c.id == pair.secondary_id) else {
                    continue;
                };
                let text = p_clip
                    .text
                    .as_ref()
                    .map(|t| t.content.clone())
                    .unwrap_or_default();
                let s_style = s_clip.text.clone().unwrap_or_else(|| caption_style(""));
                work.push((pair.secondary_id.clone(), text, s_style));
            }
            if work.is_empty() {
                return Err(MobileError::Failed(
                    "No matching caption pairs were found to re-translate.".to_owned(),
                ));
            }
            Ok((meta.primary.lang.clone(), sec.lang.clone(), work))
        })?;

        std::thread::Builder::new()
            .name("capcraft-retranslate".to_owned())
            .spawn(move || {
                let inputs: Vec<String> = pairs.iter().map(|(_, t, _)| t.clone()).collect();
                let listener_for_progress = Arc::clone(&listener);
                let translated = translator().translate_batch(
                    &dirs,
                    &source_lang,
                    &target_lang,
                    &inputs,
                    move |stage| {
                        let (done, name) = stage_of(stage);
                        listener_for_progress.on_progress(
                            done,
                            if name == "load" {
                                "load_translate".to_owned()
                            } else {
                                "translate".to_owned()
                            },
                        );
                    },
                );
                let outputs = match translated {
                    Ok(lines) => lines,
                    Err(message) => {
                        listener.on_failed(message);
                        return;
                    }
                };
                let batch: Vec<serde_json::Value> = pairs
                    .into_iter()
                    .zip(outputs)
                    .map(|((sec_id, _, mut style), new_text)| {
                        style.content = new_text;
                        serde_json::json!({
                            "op": "updateClip",
                            "clipId": sec_id,
                            "patch": { "text": style }
                        })
                    })
                    .collect();
                match self.apply_batch(serde_json::Value::Array(batch).to_string()) {
                    Ok(view) => listener.on_done(Some(view)),
                    Err(error) => listener.on_failed(error.to_string()),
                }
            })
            .map_err(|error| MobileError::Failed(format!("could not start: {error}")))?;
        Ok(())
    }
}

impl MobileSession {
    /// The captions of every audible clip, the voice cleaned out of each
    /// file first when `lyrics` asks; see [`MobileSession::auto_captions`].
    fn caption(
        self: Arc<Self>,
        model_id: String,
        replace: bool,
        lyrics: bool,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        let dirs = context()?.dirs.clone();
        let mut windows = heard(&self, &model_id, None)?;
        if windows.is_empty() {
            return Err(MobileError::Failed(
                "There is no sound on the timeline to caption.".to_owned(),
            ));
        }
        let project = self.with_session(|session| Ok(session.path().to_owned()))?;
        std::thread::Builder::new()
            .name("capcraft-captions".to_owned())
            .spawn(move || {
                if lyrics {
                    let count = windows.len() as f32;
                    for (index, (_, _, request)) in windows.iter_mut().enumerate() {
                        let base = index as f32;
                        let clean = crate::voice::cleaned(
                            std::path::Path::new(&project),
                            &request.path,
                            &|fraction, stage| {
                                listener
                                    .on_progress((base + fraction) / count * 0.5, stage.to_owned());
                                true
                            },
                        );
                        match clean {
                            Ok(path) => request.path = path.to_string_lossy().into_owned(),
                            Err(message) => {
                                listener.on_failed(message);
                                return;
                            }
                        }
                    }
                }
                let count = windows.len() as f32;
                let mut captions: Vec<(f64, f64, String)> = Vec::new();
                for (index, (start, speed, request)) in windows.iter().enumerate() {
                    let listener_for_progress = Arc::clone(&listener);
                    let base = index as f32;
                    let result = transcriber().transcribe(&dirs, request, move |stage| {
                        let (done, name) = stage_of(stage);
                        let fraction = (base + done) / count;
                        listener_for_progress.on_progress(
                            if lyrics {
                                0.5 + fraction * 0.5
                            } else {
                                fraction
                            },
                            name,
                        );
                    });
                    match result {
                        Ok(segments) => {
                            for segment in segments {
                                let text = segment.text.trim().to_owned();
                                if text.is_empty() {
                                    continue;
                                }
                                let from = start + segment.start / speed.max(1e-6);
                                let to = start + segment.end / speed.max(1e-6);
                                if to - from > 0.05 {
                                    captions.extend(chunks(from, to, &text));
                                }
                            }
                        }
                        Err(message) => {
                            listener.on_failed(message);
                            return;
                        }
                    }
                }
                if captions.is_empty() {
                    listener.on_failed("No speech was found.".to_owned());
                    return;
                }
                captions.sort_by(|a, b| a.0.total_cmp(&b.0));
                // Phrases that overlap are trimmed to follow each other.
                for i in 1..captions.len() {
                    if captions[i].0 < captions[i - 1].1 {
                        captions[i - 1].1 = captions[i].0;
                    }
                }
                match self.place_captions(&captions, replace) {
                    Ok(view) => listener.on_done(Some(view)),
                    Err(error) => listener.on_failed(error.to_string()),
                }
            })
            .map_err(|error| MobileError::Failed(format!("could not start: {error}")))?;
        Ok(())
    }
}

#[uniffi::export]
impl MobileSession {
    /// What is said on the timeline, line by line with the time of each,
    /// heard with `model_id`, for the transcript to edit by: nothing is
    /// placed. Runs on a thread of its own.
    pub fn transcript(
        self: Arc<Self>,
        model_id: String,
        listener: Arc<dyn TranscriptListener>,
    ) -> Result<(), MobileError> {
        let dirs = context()?.dirs.clone();
        let windows = heard(&self, &model_id, None)?;
        if windows.is_empty() {
            return Err(MobileError::Failed(
                "There is no sound on the timeline to transcribe.".to_owned(),
            ));
        }
        std::thread::Builder::new()
            .name("capcraft-transcript".to_owned())
            .spawn(move || {
                let count = windows.len() as f32;
                let mut lines: Vec<TranscriptLine> = Vec::new();
                for (index, (start, speed, request)) in windows.iter().enumerate() {
                    let progress = Arc::clone(&listener);
                    let base = index as f32;
                    let result = transcriber().transcribe(&dirs, request, move |stage| {
                        let (done, name) = stage_of(stage);
                        progress.on_progress((base + done) / count, name);
                    });
                    match result {
                        Ok(segments) => {
                            for segment in segments {
                                let text = segment.text.trim().to_owned();
                                let from = start + segment.start / speed.max(1e-6);
                                let to = start + segment.end / speed.max(1e-6);
                                if !text.is_empty() && to - from > 0.05 {
                                    lines.push(TranscriptLine {
                                        start_us: crate::micros(from),
                                        end_us: crate::micros(to),
                                        text,
                                    });
                                }
                            }
                        }
                        Err(message) => {
                            listener.on_failed(message);
                            return;
                        }
                    }
                }
                lines.sort_by_key(|line| line.start_us);
                listener.on_done(lines);
            })
            .map_err(|error| MobileError::Failed(format!("could not start: {error}")))?;
        Ok(())
    }

    /// Reads a title's words aloud with `model_id` and `voice`, and puts
    /// the reading on an audio row where the title starts. Runs on a thread
    /// of its own.
    pub fn text_to_speech(
        self: Arc<Self>,
        clip_id: String,
        model_id: String,
        voice: i32,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        let (text, start) = self.with_session(|session| {
            let clip = session
                .project()
                .active()
                .clips
                .iter()
                .find(|clip| clip.id == clip_id)
                .ok_or_else(|| MobileError::Failed("That title is gone.".to_owned()))?;
            let text = clip
                .text
                .as_ref()
                .map(|style| style.content.clone())
                .unwrap_or_default();
            Ok((text, clip.start))
        })?;
        if text.trim().is_empty() {
            return Err(MobileError::Failed(
                "The title has no words to read.".to_owned(),
            ));
        }
        speak_onto(self, text, start, model_id, voice, listener)
    }

    /// Reads `text` aloud with `model_id` and `voice`, and puts the reading
    /// on an audio row at `at_us`: words typed for the purpose, with no
    /// title to read them from. Runs on a thread of its own.
    pub fn speak_text(
        self: Arc<Self>,
        text: String,
        at_us: i64,
        model_id: String,
        voice: i32,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        if text.trim().is_empty() {
            return Err(MobileError::Failed(
                "There are no words to read.".to_owned(),
            ));
        }
        speak_onto(self, text, crate::seconds(at_us), model_id, voice, listener)
    }
}

/// Reads `text` aloud on a thread of its own and puts the reading on an
/// audio row at `start` seconds, telling `listener` how it goes.
fn speak_onto(
    session: Arc<MobileSession>,
    text: String,
    start: f64,
    model_id: String,
    voice: i32,
    listener: Arc<dyn SpeechListener>,
) -> Result<(), MobileError> {
    let dirs = context()?.dirs.clone();
    let project = session.with_session(|s| Ok(s.path().to_owned()))?;
    std::thread::Builder::new()
        .name("capcraft-speech".to_owned())
        .spawn(move || {
            let request = SpeakRequest {
                model_id,
                voice,
                reference: None,
                text,
                speed: 1.0,
                pauses: None,
                steps: None,
                project,
            };
            let listener_for_progress = Arc::clone(&listener);
            let result = speech().speak(&dirs, &request, move |stage| {
                let (done, name) = stage_of(stage);
                listener_for_progress.on_progress(done, name);
            });
            let spoken = match result {
                Ok(spoken) => spoken,
                Err(message) => {
                    listener.on_failed(message);
                    return;
                }
            };
            let placed = session
                .import(spoken.path)
                .and_then(|media| session.add_audio(media.id, crate::micros(start)));
            match placed {
                Ok(view) => listener.on_done(Some(view)),
                Err(error) => listener.on_failed(error.to_string()),
            }
        })
        .map_err(|error| MobileError::Failed(format!("could not start: {error}")))?;
    Ok(())
}

/// Structured metadata stored under `timeline.extra[CAPTION_TRACKS]` so the
/// editor, batch editor and SRT exporter know which captions belong to each
/// language and how primary/secondary clips are paired.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CaptionTracksMeta {
    pub bilingual: bool,
    pub primary: CaptionTrackGroup,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary: Option<CaptionTrackGroup>,
    #[serde(default)]
    pub pairs: Vec<CaptionPairMeta>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CaptionTrackGroup {
    pub lang: String,
    pub track_id: String,
    pub clip_ids: Vec<String>,
    pub offset_y: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CaptionPairMeta {
    pub primary_id: String,
    pub secondary_id: String,
}

/// Where the timeline keeps per-language bilingual caption track metadata.
pub const CAPTION_TRACKS: &str = "capcraftCaptionTracks";

/// Reads [`CAPTION_TRACKS`] from `timeline`, if present and valid.
pub(crate) fn caption_tracks_meta(
    timeline: &concat_project::model::Timeline,
) -> Option<CaptionTracksMeta> {
    let value = timeline.extra.get(CAPTION_TRACKS)?;
    serde_json::from_value(value.clone()).ok()
}

impl MobileSession {
    /// Places one or two styled caption tracks in a single undo step and
    /// records both `capcraftCaptions` and `capcraftCaptionTracks`.
    pub(crate) fn place_bilingual_captions(
        &self,
        primary_cues: &[Cue],
        primary_cfg: &CaptionTrackConfig,
        secondary: Option<(&[Cue], &CaptionTrackConfig)>,
        replace: bool,
    ) -> Result<crate::session::TimelineView, MobileError> {
        let first = primary_cues.first().map_or(0.0, |c| c.0);
        let last = primary_cues.last().map_or(0.0, |c| c.1);
        let (known, before) = self.with_session(|session| {
            let timeline = session.project().active();
            Ok((
                caption_ids(timeline),
                timeline
                    .clips
                    .iter()
                    .filter(|clip| clip.kind == ClipKind::Text)
                    .map(|clip| clip.id.clone())
                    .collect::<std::collections::HashSet<_>>(),
            ))
        })?;
        let to_remove = if replace { known.clone() } else { Vec::new() };
        let two_lanes = secondary.is_some();

        let make = |primary_track: String, secondary_track: Option<String>| -> Vec<Command> {
            let mut commands = Vec::new();
            commands.extend(
                primary_cues
                    .iter()
                    .map(|(from, to, text)| Command::AddTextClip {
                        track_id: Some(primary_track.clone()),
                        above: false,
                        start: *from,
                        style: Some(style_from_config(text, primary_cfg)),
                        duration: Some((to - from).max(0.1)),
                        offset_y: Some(primary_cfg.offset_y),
                    }),
            );
            if let (Some((sec_cues, sec_cfg)), Some(sec_track)) = (secondary, secondary_track) {
                commands.extend(
                    sec_cues
                        .iter()
                        .map(|(from, to, text)| Command::AddTextClip {
                            track_id: Some(sec_track.clone()),
                            above: false,
                            start: *from,
                            style: Some(style_from_config(text, sec_cfg)),
                            duration: Some((to - from).max(0.1)),
                            offset_y: Some(sec_cfg.offset_y),
                        }),
                );
            }
            commands
        };

        let primary_lang = primary_cfg.lang.clone();
        let primary_offset_y = primary_cfg.offset_y;
        let sec_info = secondary.map(|(_, cfg)| (cfg.lang.clone(), cfg.offset_y));

        let then = |after: &concat_project::model::Timeline,
                    primary_track: &str,
                    secondary_track: Option<&str>|
         -> Vec<Command> {
            let mut new_primary: Vec<(f64, String)> = after
                .clips
                .iter()
                .filter(|clip| {
                    clip.kind == ClipKind::Text
                        && clip.track_id == primary_track
                        && !before.contains(&clip.id)
                })
                .map(|clip| (clip.start, clip.id.clone()))
                .collect();
            new_primary.sort_by(|a, b| a.0.total_cmp(&b.0));
            let primary_ids: Vec<String> = new_primary.into_iter().map(|(_, id)| id).collect();

            let secondary_ids: Vec<String> = if let Some(sec_track) = secondary_track {
                let mut new_sec: Vec<(f64, String)> = after
                    .clips
                    .iter()
                    .filter(|clip| {
                        clip.kind == ClipKind::Text
                            && clip.track_id == sec_track
                            && !before.contains(&clip.id)
                    })
                    .map(|clip| (clip.start, clip.id.clone()))
                    .collect();
                new_sec.sort_by(|a, b| a.0.total_cmp(&b.0));
                new_sec.into_iter().map(|(_, id)| id).collect()
            } else {
                Vec::new()
            };

            let mut all_ids = if replace { Vec::new() } else { known.clone() };
            all_ids.extend(primary_ids.iter().cloned());
            all_ids.extend(secondary_ids.iter().cloned());

            let pairs: Vec<CaptionPairMeta> = primary_ids
                .iter()
                .zip(secondary_ids.iter())
                .map(|(p, s)| CaptionPairMeta {
                    primary_id: p.clone(),
                    secondary_id: s.clone(),
                })
                .collect();

            let meta = CaptionTracksMeta {
                bilingual: secondary_track.is_some() && !secondary_ids.is_empty(),
                primary: CaptionTrackGroup {
                    lang: primary_lang.clone(),
                    track_id: primary_track.to_owned(),
                    clip_ids: primary_ids,
                    offset_y: primary_offset_y,
                },
                secondary: match (secondary_track, &sec_info) {
                    (Some(sec_track), Some((sec_lang, sec_y))) if !secondary_ids.is_empty() => {
                        Some(CaptionTrackGroup {
                            lang: sec_lang.clone(),
                            track_id: sec_track.to_owned(),
                            clip_ids: secondary_ids,
                            offset_y: *sec_y,
                        })
                    }
                    _ => None,
                },
                pairs,
            };

            vec![
                Command::SetTimelineExtra {
                    key: CAPTIONS.to_owned(),
                    value: Some(serde_json::json!(all_ids)),
                },
                Command::SetTimelineExtra {
                    key: CAPTION_TRACKS.to_owned(),
                    value: serde_json::to_value(&meta).ok(),
                },
            ]
        };

        self.place_caption_tracks(
            to_remove,
            first,
            (last - first).max(0.1),
            two_lanes,
            make,
            then,
        )
    }

    /// The captions as titles on one text row (a free one, or a new one),
    /// as one undo step; with `replace`, the captions made before are taken
    /// off in the same step. The titles made are kept on the timeline as
    /// its captions ([`CAPTIONS`]).
    pub(crate) fn place_captions(
        &self,
        captions: &[(f64, f64, String)],
        replace: bool,
    ) -> Result<crate::session::TimelineView, MobileError> {
        let first = captions.first().map_or(0.0, |c| c.0);
        let last = captions.last().map_or(0.0, |c| c.1);
        let (known, before) = self.with_session(|session| {
            let timeline = session.project().active();
            Ok((
                caption_ids(timeline),
                timeline
                    .clips
                    .iter()
                    .filter(|clip| clip.kind == ClipKind::Text)
                    .map(|clip| clip.id.clone())
                    .collect::<std::collections::HashSet<_>>(),
            ))
        })?;
        let make = |track_id: String| -> Vec<Command> {
            let mut commands = Vec::new();
            if replace && !known.is_empty() {
                commands.push(Command::RemoveClips {
                    clip_ids: known.clone(),
                    ripple: false,
                });
            }
            commands.extend(
                captions
                    .iter()
                    .map(|(from, to, text)| Command::AddTextClip {
                        track_id: Some(track_id.clone()),
                        above: false,
                        start: *from,
                        style: Some(caption_style(text)),
                        duration: Some((to - from).max(0.1)),
                        offset_y: Some(0.32),
                    }),
            );
            commands
        };
        let then = |after: &concat_project::model::Timeline| -> Vec<Command> {
            let mut list = if replace { Vec::new() } else { known.clone() };
            list.extend(
                after
                    .clips
                    .iter()
                    .filter(|clip| clip.kind == ClipKind::Text && !before.contains(&clip.id))
                    .map(|clip| clip.id.clone()),
            );
            let mut cmds = vec![Command::SetTimelineExtra {
                key: CAPTIONS.to_owned(),
                value: Some(serde_json::json!(list)),
            }];
            if replace {
                cmds.push(Command::SetTimelineExtra {
                    key: CAPTION_TRACKS.to_owned(),
                    value: None,
                });
            }
            cmds
        };
        self.place_many(RowKind::Text, first, last - first, make, then)
    }
}

#[uniffi::export]
impl MobileSession {
    /// How many of the timeline's captions are still on it.
    pub fn caption_count(&self) -> u32 {
        self.with_session(|session| Ok(caption_ids(session.project().active()).len() as u32))
            .unwrap_or(0)
    }
}

/// Where the timeline keeps the ids of the titles that are its captions.
pub const CAPTIONS: &str = "capcraftCaptions";

/// The captions still on `timeline`, by id.
pub(crate) fn caption_ids(timeline: &concat_project::model::Timeline) -> Vec<String> {
    let Some(serde_json::Value::Array(ids)) = timeline.extra.get(CAPTIONS) else {
        return Vec::new();
    };
    ids.iter()
        .filter_map(|id| id.as_str())
        .filter(|id| timeline.clips.iter().any(|clip| clip.id == *id))
        .map(str::to_owned)
        .collect()
}

/// The lines of typed `text`, a caption each; blank lines are dropped.
fn caption_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

/// How long a typed caption of `line` stays up when nothing reads it: half
/// a second a word, between one and six seconds.
fn reading_time(line: &str) -> f64 {
    (0.5 * line.split_whitespace().count() as f64).clamp(1.0, 6.0)
}

/// The breath between one read caption and the next, in seconds.
const BETWEEN_LINES: f64 = 0.15;

#[uniffi::export]
impl MobileSession {
    /// Typed captions, as the reference's Enter captions makes them: each
    /// line of `text` a caption, one after another from `at_us`, each up for
    /// as long as it takes to read, on one text row in one undo step and kept
    /// as the timeline's captions.
    pub fn enter_captions(
        &self,
        text: String,
        at_us: i64,
    ) -> Result<crate::session::TimelineView, MobileError> {
        let lines = caption_lines(&text);
        if lines.is_empty() {
            return Err(MobileError::Failed(
                "There are no words to caption.".to_owned(),
            ));
        }
        let mut at = crate::seconds(at_us).max(0.0);
        let captions: Vec<(f64, f64, String)> = lines
            .into_iter()
            .map(|line| {
                let from = at;
                at += reading_time(&line);
                (from, at, line)
            })
            .collect();
        self.place_captions(&captions, false)
    }

    /// Typed captions read aloud: each line of `text` spoken with `model_id`
    /// and `voice`, its caption up for as long as the reading, and the
    /// readings on an audio row under them. Runs on a thread of its own.
    pub fn enter_captions_spoken(
        self: Arc<Self>,
        text: String,
        at_us: i64,
        model_id: String,
        voice: i32,
        listener: Arc<dyn SpeechListener>,
    ) -> Result<(), MobileError> {
        let lines = caption_lines(&text);
        if lines.is_empty() {
            return Err(MobileError::Failed(
                "There are no words to caption.".to_owned(),
            ));
        }
        let dirs = context()?.dirs.clone();
        let project = self.with_session(|session| Ok(session.path().to_owned()))?;
        let start = crate::seconds(at_us).max(0.0);
        std::thread::Builder::new()
            .name("capcraft-captions".to_owned())
            .spawn(move || {
                let count = lines.len() as f32;
                let mut readings = Vec::new();
                for (index, line) in lines.iter().enumerate() {
                    let request = SpeakRequest {
                        model_id: model_id.clone(),
                        voice,
                        reference: None,
                        text: line.clone(),
                        speed: 1.0,
                        pauses: None,
                        steps: None,
                        project: project.clone(),
                    };
                    let progress = Arc::clone(&listener);
                    let base = index as f32;
                    match speech().speak(&dirs, &request, move |stage| {
                        let (done, name) = stage_of(stage);
                        progress.on_progress((base + done) / count, name);
                    }) {
                        Ok(spoken) => readings.push(spoken),
                        Err(message) => {
                            listener.on_failed(message);
                            return;
                        }
                    }
                }
                // back to back, each caption as long as its reading
                let mut at = start;
                let mut captions = Vec::new();
                let mut sounds = Vec::new();
                for (line, spoken) in lines.into_iter().zip(readings) {
                    let length = spoken.duration.max(0.5);
                    captions.push((at, at + length, line));
                    sounds.push((at, length, spoken.path));
                    at += length + BETWEEN_LINES;
                }
                let placed = self
                    .place_captions(&captions, false)
                    .and_then(|_| self.place_readings(&sounds));
                match placed {
                    Ok(view) => listener.on_done(Some(view)),
                    Err(error) => listener.on_failed(error.to_string()),
                }
            })
            .map_err(|error| MobileError::Failed(format!("could not start: {error}")))?;
        Ok(())
    }
}

impl MobileSession {
    /// Readings of typed captions, `(start, length, file)` each, brought in
    /// and put on one audio row at their times as one undo step.
    fn place_readings(
        &self,
        sounds: &[(f64, f64, String)],
    ) -> Result<crate::session::TimelineView, MobileError> {
        let mut placed = Vec::new();
        for (at, _, path) in sounds {
            placed.push((*at, self.import(path.clone())?.id));
        }
        let first = sounds.first().map_or(0.0, |sound| sound.0);
        let last = sounds.last().map_or(0.0, |sound| sound.0 + sound.1);
        self.place_many(
            RowKind::Audio,
            first,
            last - first,
            |track| {
                placed
                    .iter()
                    .map(|(at, media_id)| Command::AddClip {
                        media_id: media_id.clone(),
                        track_id: track.clone(),
                        start: *at,
                        ripple: false,
                    })
                    .collect()
            },
            |_| Vec::new(),
        )
    }
}
