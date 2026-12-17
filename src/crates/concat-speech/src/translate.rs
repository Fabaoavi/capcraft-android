// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! On-device neural machine translation through ONNX Runtime (`ort`) and
//! OPUS-MT / MarianMT INT8 models (Helsinki-NLP).
//!
//! Runs completely offline with zero external services: Portuguese and English
//! (covered by `en-romance` and `romance-en`, which also include Spanish,
//! French, Italian and Romanian) are the default pre-installed models, while
//! additional language pairs are downloaded on demand with SHA-256 verification
//! through [`concat_host::models`]. Non-English pairs automatically pivot
//! through English.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use concat_host::{AppDirs, SingleFlight};
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use serde::Serialize;

use crate::translate_models::{KNOWN_MODELS, KnownModel};
use crate::{DownloadProgress, JobStage};

/// One supported caption language and the OPUS-MT models that connect it to
/// English (our pivot language for arbitrary pairs).
#[derive(Clone, Copy, Debug)]
pub struct SupportedLanguage {
    /// ISO 639-1 code (lowercase), e.g. `"pt"`, `"en"`, `"es"`.
    pub code: &'static str,
    /// English display name.
    pub name: &'static str,
    /// Native display name, e.g. `"Português"`.
    pub native_name: &'static str,
    /// Whether this language is one of the default pre-installed languages.
    pub is_default: bool,
    /// Model id translating this language -> English (`""` for English itself).
    pub to_en_model: &'static str,
    /// Model id translating English -> this language (`""` when unsupported or English).
    pub from_en_model: &'static str,
    /// Optional target token prefix required by multilingual target models
    /// (e.g. `">>pt_br<< "` for `en-romance`, `">>cmn_Hans<< "` for `en-zh`).
    pub target_prefix: &'static str,
}

/// Supported languages, with Portuguese and English pinned first as defaults.
pub const SUPPORTED_LANGUAGES: &[SupportedLanguage] = &[
    SupportedLanguage {
        code: "pt",
        name: "Portuguese",
        native_name: "Português",
        is_default: true,
        to_en_model: "romance-en",
        from_en_model: "en-romance",
        target_prefix: ">>pt_br<< ",
    },
    SupportedLanguage {
        code: "en",
        name: "English",
        native_name: "English",
        is_default: true,
        to_en_model: "",
        from_en_model: "",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "es",
        name: "Spanish",
        native_name: "Español",
        is_default: false,
        to_en_model: "romance-en",
        from_en_model: "en-romance",
        target_prefix: ">>es<< ",
    },
    SupportedLanguage {
        code: "fr",
        name: "French",
        native_name: "Français",
        is_default: false,
        to_en_model: "romance-en",
        from_en_model: "en-romance",
        target_prefix: ">>fr<< ",
    },
    SupportedLanguage {
        code: "it",
        name: "Italian",
        native_name: "Italiano",
        is_default: false,
        to_en_model: "romance-en",
        from_en_model: "en-romance",
        target_prefix: ">>it<< ",
    },
    SupportedLanguage {
        code: "de",
        name: "German",
        native_name: "Deutsch",
        is_default: false,
        to_en_model: "de-en",
        from_en_model: "en-de",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "ja",
        name: "Japanese",
        native_name: "日本語",
        is_default: false,
        to_en_model: "ja-en",
        from_en_model: "en-ja",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "zh",
        name: "Chinese",
        native_name: "中文",
        is_default: false,
        to_en_model: "zh-en",
        from_en_model: "en-zh",
        target_prefix: ">>cmn_Hans<< ",
    },
    SupportedLanguage {
        code: "ru",
        name: "Russian",
        native_name: "Русский",
        is_default: false,
        to_en_model: "ru-en",
        from_en_model: "en-ru",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "ar",
        name: "Arabic",
        native_name: "العربية",
        is_default: false,
        to_en_model: "ar-en",
        from_en_model: "en-ar",
        target_prefix: ">>ara<< ",
    },
    SupportedLanguage {
        code: "nl",
        name: "Dutch",
        native_name: "Nederlands",
        is_default: false,
        to_en_model: "nl-en",
        from_en_model: "en-nl",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "hi",
        name: "Hindi",
        native_name: "हिन्दी",
        is_default: false,
        to_en_model: "hi-en",
        from_en_model: "en-hi",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "id",
        name: "Indonesian",
        native_name: "Bahasa Indonesia",
        is_default: false,
        to_en_model: "id-en",
        from_en_model: "en-id",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "vi",
        name: "Vietnamese",
        native_name: "Tiếng Việt",
        is_default: false,
        to_en_model: "vi-en",
        from_en_model: "en-vi",
        target_prefix: ">>vie<< ",
    },
    SupportedLanguage {
        code: "uk",
        name: "Ukrainian",
        native_name: "Українська",
        is_default: false,
        to_en_model: "uk-en",
        from_en_model: "en-uk",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "sv",
        name: "Swedish",
        native_name: "Svenska",
        is_default: false,
        to_en_model: "sv-en",
        from_en_model: "en-sv",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "cs",
        name: "Czech",
        native_name: "Čeština",
        is_default: false,
        to_en_model: "cs-en",
        from_en_model: "en-cs",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "da",
        name: "Danish",
        native_name: "Dansk",
        is_default: false,
        to_en_model: "da-en",
        from_en_model: "en-da",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "fi",
        name: "Finnish",
        native_name: "Suomi",
        is_default: false,
        to_en_model: "fi-en",
        from_en_model: "en-fi",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "hu",
        name: "Hungarian",
        native_name: "Magyar",
        is_default: false,
        to_en_model: "hu-en",
        from_en_model: "en-hu",
        target_prefix: "",
    },
    SupportedLanguage {
        code: "ro",
        name: "Romanian",
        native_name: "Română",
        is_default: false,
        to_en_model: "romance-en",
        from_en_model: "en-romance",
        target_prefix: ">>ro<< ",
    },
    SupportedLanguage {
        code: "tr",
        name: "Turkish",
        native_name: "Türkçe",
        is_default: false,
        to_en_model: "tr-en",
        from_en_model: "en-mul",
        target_prefix: ">>tur<< ",
    },
    SupportedLanguage {
        code: "pl",
        name: "Polish",
        native_name: "Polski",
        is_default: false,
        to_en_model: "pl-en",
        from_en_model: "en-mul",
        target_prefix: ">>pol<< ",
    },
    SupportedLanguage {
        code: "th",
        name: "Thai",
        native_name: "ไทย",
        is_default: false,
        to_en_model: "mul-en",
        from_en_model: "en-mul",
        target_prefix: ">>tha<< ",
    },
    SupportedLanguage {
        code: "el",
        name: "Greek",
        native_name: "Ελληνικά",
        is_default: false,
        to_en_model: "mul-en",
        from_en_model: "en-mul",
        target_prefix: ">>ell<< ",
    },
    SupportedLanguage {
        code: "he",
        name: "Hebrew",
        native_name: "עברית",
        is_default: false,
        to_en_model: "mul-en",
        from_en_model: "en-mul",
        target_prefix: ">>heb<< ",
    },
    SupportedLanguage {
        code: "ko",
        name: "Korean",
        native_name: "한국어",
        is_default: false,
        to_en_model: "ko-en",
        from_en_model: "",
        target_prefix: "",
    },
];

/// Normalizes a BCP-47 / Whisper language code to our lowercase 2-letter key
/// (e.g. `"pt-BR"` -> `"pt"`, `"zh-CN"` -> `"zh"`).
pub fn normalize_lang(code: &str) -> String {
    let trimmed = code.trim().to_lowercase();
    let base = trimmed.split(['-', '_']).next().unwrap_or(&trimmed);
    match base {
        "por" => "pt".to_owned(),
        "eng" => "en".to_owned(),
        "spa" => "es".to_owned(),
        "fra" | "fre" => "fr".to_owned(),
        "ita" => "it".to_owned(),
        "deu" | "ger" => "de".to_owned(),
        "jpn" => "ja".to_owned(),
        "zho" | "chi" | "cmn" => "zh".to_owned(),
        "rus" => "ru".to_owned(),
        "ara" => "ar".to_owned(),
        "kor" => "ko".to_owned(),
        "iw" => "he".to_owned(),
        other => other.to_owned(),
    }
}

/// Finds a supported language by code (case-insensitive, BCP-47 normalized).
pub fn language_info(code: &str) -> Option<&'static SupportedLanguage> {
    let norm = normalize_lang(code);
    SUPPORTED_LANGUAGES.iter().find(|lang| lang.code == norm)
}

fn known_model(id: &str) -> Option<&'static KnownModel> {
    KNOWN_MODELS.iter().find(|model| model.id == id)
}

/// Where translation models live: `<app data>/translation-models/`.
pub fn models_dir(dirs: &AppDirs) -> Result<PathBuf, String> {
    let dir = dirs.data.join("translation-models");
    std::fs::create_dir_all(&dir)
        .map_err(|error| format!("could not create {}: {error}", dir.display()))?;
    Ok(dir)
}

fn model_dir(dirs: &AppDirs, id: &str) -> Result<PathBuf, String> {
    known_model(id).ok_or_else(|| format!("unknown translation model {id:?}"))?;
    Ok(models_dir(dirs)?.join(id))
}

/// Whether all four files of `model` are present and non-empty under `dir`.
fn is_model_installed(dir: &Path, model: &KnownModel) -> bool {
    model.files.iter().all(|file| {
        std::fs::metadata(dir.join(file.local)).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
    })
}

/// One step of a translation route: a model id and optional target prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteStep {
    /// Model id from `KNOWN_MODELS`.
    pub model_id: &'static str,
    /// Optional prefix prepended to each input sentence (e.g. `">>pt_br<< "`).
    pub prefix: &'static str,
}

/// Plans the 0, 1, or 2 OPUS-MT steps needed to translate `source` -> `target`.
///
/// Non-English pairs pivot through English (`source -> en -> target`). If an
/// unrecognized Whisper language is detected as source, falls back to `mul-en`.
pub fn route_steps(source: &str, target: &str) -> Result<Vec<RouteStep>, String> {
    let src = normalize_lang(source);
    let tgt = normalize_lang(target);
    if src == tgt {
        return Ok(Vec::new());
    }
    let mut steps = Vec::new();
    if src != "en" {
        let to_en = language_info(&src)
            .map(|l| l.to_en_model)
            .filter(|id| !id.is_empty())
            .unwrap_or("mul-en");
        steps.push(RouteStep {
            model_id: to_en,
            prefix: "",
        });
    }
    if tgt != "en" {
        let info = language_info(&tgt)
            .ok_or_else(|| format!("translation to language {tgt:?} is not supported"))?;
        if info.from_en_model.is_empty() {
            return Err(format!(
                "translation to {} ({}) is not available on-device yet",
                info.name, info.code
            ));
        }
        steps.push(RouteStep {
            model_id: info.from_en_model,
            prefix: info.target_prefix,
        });
    }
    Ok(steps)
}

/// Download status of one translation model bundle.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct TranslationModelStatus {
    /// Model id, e.g. `"en-romance"`.
    pub id: String,
    /// Human-readable label.
    pub label: String,
    /// Total bundle size in bytes.
    pub size_bytes: u64,
    /// Whether every file in the bundle is on disk.
    pub downloaded: bool,
    /// Whether this model belongs to the default PT/EN bundle.
    pub bundled_default: bool,
}

/// Download readiness of one caption language.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct LanguageStatus {
    /// ISO 639-1 code.
    pub code: String,
    /// English display name.
    pub name: String,
    /// Native display name.
    pub native_name: String,
    /// True for Portuguese and English.
    pub is_default: bool,
    /// Model id translating from this language to English (empty for `"en"`).
    pub to_en_model: String,
    /// Model id translating from English to this language (empty when unsupported or `"en"`).
    pub from_en_model: String,
    /// Whether translating FROM this language is ready offline.
    pub ready_as_source: bool,
    /// Whether translating TO this language is supported AND ready offline.
    pub ready_as_target: bool,
    /// Whether this language can be chosen as translation target.
    pub supports_target: bool,
    /// Bytes still needed to translate FROM this language.
    pub download_bytes_source: u64,
    /// Bytes still needed to translate TO this language.
    pub download_bytes_target: u64,
}

struct LoadedModel {
    id: String,
    spec: &'static KnownModel,
    tokenizer: tokenizers::Tokenizer,
    encoder: Session,
    decoder: Session,
}

/// On-device neural translator: single-flight jobs & downloads, caching the
/// most recently loaded model between runs.
pub struct Translator {
    gate: Arc<SingleFlight>,
    downloads: Arc<SingleFlight>,
    model: Mutex<Option<LoadedModel>>,
}

impl Default for Translator {
    fn default() -> Self {
        Self::new()
    }
}

impl Translator {
    /// Creates an idle translator; models are loaded lazily on first use.
    pub fn new() -> Self {
        Self {
            gate: Arc::new(SingleFlight::new()),
            downloads: Arc::new(SingleFlight::new()),
            model: Mutex::new(None),
        }
    }

    /// Status of every known translation model bundle.
    pub fn status(dirs: &AppDirs) -> Result<Vec<TranslationModelStatus>, String> {
        let root = models_dir(dirs)?;
        Ok(KNOWN_MODELS
            .iter()
            .map(|model| TranslationModelStatus {
                id: model.id.to_owned(),
                label: model.label.to_owned(),
                size_bytes: model.total_bytes(),
                downloaded: is_model_installed(&root.join(model.id), model),
                bundled_default: model.bundled_default,
            })
            .collect())
    }

    /// Status of every supported caption language (PT and EN first).
    pub fn languages_status(dirs: &AppDirs) -> Result<Vec<LanguageStatus>, String> {
        let root = models_dir(dirs)?;
        let installed = |id: &str| -> bool {
            id.is_empty()
                || known_model(id).is_some_and(|m| is_model_installed(&root.join(m.id), m))
        };
        let missing_bytes = |id: &str| -> u64 {
            if id.is_empty() {
                return 0;
            }
            let Some(m) = known_model(id) else {
                return 0;
            };
            if is_model_installed(&root.join(m.id), m) {
                0
            } else {
                m.total_bytes()
            }
        };
        Ok(SUPPORTED_LANGUAGES
            .iter()
            .map(|lang| {
                let supports_target = lang.code == "en" || !lang.from_en_model.is_empty();
                LanguageStatus {
                    code: lang.code.to_owned(),
                    name: lang.name.to_owned(),
                    native_name: lang.native_name.to_owned(),
                    is_default: lang.is_default,
                    to_en_model: lang.to_en_model.to_owned(),
                    from_en_model: lang.from_en_model.to_owned(),
                    ready_as_source: installed(lang.to_en_model),
                    ready_as_target: supports_target && installed(lang.from_en_model),
                    supports_target,
                    download_bytes_source: missing_bytes(lang.to_en_model),
                    download_bytes_target: if supports_target {
                        missing_bytes(lang.from_en_model)
                    } else {
                        0
                    },
                }
            })
            .collect())
    }

    /// Missing model ids required to translate `source` -> `target`.
    pub fn missing_models_for_pair(
        dirs: &AppDirs,
        source: &str,
        target: &str,
    ) -> Result<Vec<&'static str>, String> {
        let root = models_dir(dirs)?;
        let steps = route_steps(source, target)?;
        let mut missing = Vec::new();
        for step in steps {
            if let Some(spec) = known_model(step.model_id)
                && !is_model_installed(&root.join(spec.id), spec)
                && !missing.contains(&spec.id)
            {
                missing.push(spec.id);
            }
        }
        Ok(missing)
    }

    /// Total bytes still to download for translating `source` -> `target`.
    pub fn required_download_bytes(
        dirs: &AppDirs,
        source: &str,
        target: &str,
    ) -> Result<u64, String> {
        let missing = Self::missing_models_for_pair(dirs, source, target)?;
        Ok(missing
            .into_iter()
            .filter_map(known_model)
            .map(KnownModel::total_bytes)
            .sum())
    }

    /// Downloads one translation model bundle by `id`, checking SHA-256 on
    /// every file. Blocks for the whole download: run on a background thread.
    pub fn download_model(
        &self,
        dirs: &AppDirs,
        id: &str,
        mut progress: impl FnMut(DownloadProgress),
    ) -> Result<(), String> {
        let job = self.downloads.begin("translation model download")?;
        Self::download_models_inner(dirs, &[id], job.cancel_flag(), &mut progress)
    }

    /// Downloads every missing model needed to translate `source` -> `target`.
    pub fn download_for_pair(
        &self,
        dirs: &AppDirs,
        source: &str,
        target: &str,
        mut progress: impl FnMut(DownloadProgress),
    ) -> Result<(), String> {
        let job = self.downloads.begin("translation model download")?;
        let missing = Self::missing_models_for_pair(dirs, source, target)?;
        if missing.is_empty() {
            progress(DownloadProgress {
                id: format!("{source}->{target}"),
                received: 1,
                total: 1,
                unpacking: false,
                done: true,
            });
            return Ok(());
        }
        Self::download_models_inner(dirs, &missing, job.cancel_flag(), &mut progress)
    }

    fn download_models_inner(
        dirs: &AppDirs,
        ids: &[&str],
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<(), String> {
        concat_vision::runtime::ready()?;
        let specs: Vec<&'static KnownModel> = ids
            .iter()
            .map(|id| known_model(id).ok_or_else(|| format!("unknown translation model {id:?}")))
            .collect::<Result<_, _>>()?;
        let total: u64 = specs.iter().map(|spec| spec.total_bytes()).sum();
        let label_id = ids.join("+");
        let mut before: u64 = 0;

        for spec in specs {
            let dir = model_dir(dirs, spec.id)?;
            for file in &spec.files {
                let target = dir.join(file.local);
                if std::fs::metadata(&target).is_ok_and(|meta| meta.is_file() && meta.len() > 0) {
                    before += file.bytes;
                    continue;
                }
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent).map_err(|error| {
                        format!("could not create {}: {error}", parent.display())
                    })?;
                }
                let partial =
                    target.with_extension(match target.extension().and_then(|e| e.to_str()) {
                        Some(ext) => format!("{ext}.part"),
                        None => "part".to_owned(),
                    });
                let so_far = before;
                let mirror = spec.mirror_name(file);
                let upstream = spec.upstream_url(file);
                crate::fetch_model(
                    &mirror,
                    &upstream,
                    &partial,
                    &label_id,
                    file.bytes,
                    file.sha256,
                    cancel,
                    &mut |report: DownloadProgress| {
                        progress(DownloadProgress {
                            id: label_id.clone(),
                            received: so_far + report.received.min(file.bytes),
                            total,
                            unpacking: false,
                            done: false,
                        });
                    },
                )?;
                std::fs::rename(&partial, &target)
                    .map_err(|error| format!("could not finish {}: {error}", target.display()))?;
                before += file.bytes;
                if cancel.load(Ordering::Relaxed) {
                    return Err("download cancelled".to_owned());
                }
            }
        }
        progress(DownloadProgress {
            id: label_id,
            received: total,
            total,
            unpacking: false,
            done: true,
        });
        Ok(())
    }

    /// Removes a downloaded translation model from disk unless it is busy.
    pub fn delete_model(&self, dirs: &AppDirs, id: &str) -> Result<(), String> {
        let dir = model_dir(dirs, id)?;
        let mut loaded = self
            .model
            .try_lock()
            .map_err(|_| "a translation is running - wait for it or cancel it first".to_owned())?;
        if loaded.as_ref().is_some_and(|model| model.id == id) {
            *loaded = None;
        }
        if dir.exists() {
            std::fs::remove_dir_all(&dir)
                .map_err(|error| format!("could not remove {}: {error}", dir.display()))?;
        }
        Ok(())
    }

    /// Translates a batch of sentences from `source_lang` to `target_lang`.
    /// Blocks for the whole run: call on a background thread.
    pub fn translate_batch(
        &self,
        dirs: &AppDirs,
        source_lang: &str,
        target_lang: &str,
        texts: &[String],
        mut progress: impl FnMut(JobStage),
    ) -> Result<Vec<String>, String> {
        let job = self.gate.begin("translation")?;
        let cancel = job.cancel_flag();
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let steps = route_steps(source_lang, target_lang)?;
        if steps.is_empty() {
            return Ok(texts.to_vec());
        }

        // Verify all required models exist before loading anything.
        let root = models_dir(dirs)?;
        for step in &steps {
            let spec = known_model(step.model_id)
                .ok_or_else(|| format!("unknown translation model {:?}", step.model_id))?;
            if !is_model_installed(&root.join(spec.id), spec) {
                return Err(format!(
                    "translation model {} is not downloaded yet",
                    spec.label
                ));
            }
        }

        let mut current = texts.to_vec();
        let total_hops = steps.len() as f32;
        for (hop_idx, step) in steps.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("translation cancelled".to_owned());
            }
            let spec = known_model(step.model_id)
                .ok_or_else(|| format!("unknown translation model {:?}", step.model_id))?;
            let dir = root.join(spec.id);

            let mut loaded = self
                .model
                .lock()
                .map_err(|_| "translator state poisoned".to_owned())?;
            if loaded.as_ref().map(|m| m.id.as_str()) != Some(spec.id) {
                progress(JobStage::Loading);
                let opened = load_model(&dir, spec)?;
                *loaded = Some(opened);
            }
            let engine = loaded.as_mut().expect("model loaded above");

            let count = current.len().max(1) as f32;
            let mut next_texts = Vec::with_capacity(current.len());
            for (idx, line) in current.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Err("translation cancelled".to_owned());
                }
                let base = (hop_idx as f32 + idx as f32 / count) / total_hops;
                let end = (hop_idx as f32 + (idx as f32 + 1.0) / count) / total_hops;
                progress(JobStage::Working {
                    done: base,
                    next: end.min(1.0),
                });
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    next_texts.push(String::new());
                    continue;
                }
                let translated = translate_one(engine, trimmed, step.prefix, cancel)?;
                next_texts.push(translated);
            }
            current = next_texts;
        }
        progress(JobStage::Working {
            done: 1.0,
            next: 1.0,
        });
        Ok(current)
    }

    /// Cancels an active translation job.
    pub fn cancel(&self) {
        self.gate.cancel();
    }

    /// Cancels an active model download.
    pub fn cancel_download(&self) {
        self.downloads.cancel();
    }

    /// Whether a translation job is running.
    pub fn is_busy(&self) -> bool {
        self.gate.is_busy()
    }
}

fn open_session(path: &Path) -> Result<Session, String> {
    concat_vision::runtime::ready()?;
    let threads = std::thread::available_parallelism()
        .map(|count| count.get().saturating_sub(2).clamp(1, 4))
        .unwrap_or(2);
    Session::builder()
        .map_err(|error| format!("onnx runtime: {error}"))?
        .with_intra_threads(threads)
        .map_err(|error| format!("onnx runtime: {error}"))?
        .commit_from_file(path)
        .map_err(|error| format!("{}: {error}", path.display()))
}

/// Loads a Xenova `tokenizer.json`, patching the Transformers.js quirk where
/// `"normalizer": {"type": "Precompiled", "precompiled_charsmap": null}` causes
/// `tokenizers` 0.23 to panic instead of treating an empty charsmap as a no-op.
fn load_tokenizer(path: &Path) -> Result<tokenizers::Tokenizer, String> {
    let raw = std::fs::read(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let mut json: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|error| format!("invalid tokenizer JSON {}: {error}", path.display()))?;
    if let Some(norm) = json.get("normalizer").and_then(|v| v.as_object())
        && norm.get("type").and_then(|v| v.as_str()) == Some("Precompiled")
        && norm
            .get("precompiled_charsmap")
            .is_none_or(|v| v.is_null() || v.as_str() == Some(""))
    {
        json["normalizer"] = serde_json::Value::Null;
    }
    let patched = serde_json::to_vec(&json)
        .map_err(|error| format!("could not serialize tokenizer JSON: {error}"))?;
    tokenizers::Tokenizer::from_bytes(&patched)
        .map_err(|error| format!("translation tokenizer {}: {error}", path.display()))
}

fn load_model(dir: &Path, spec: &'static KnownModel) -> Result<LoadedModel, String> {
    let started = std::time::Instant::now();
    let tokenizer = load_tokenizer(&dir.join("tokenizer.json"))?;
    let encoder = open_session(&dir.join("onnx/encoder.onnx"))?;
    let decoder = open_session(&dir.join("onnx/decoder_merged.onnx"))?;
    log::info!(
        "translate: loaded {} in {:.2}s",
        spec.id,
        started.elapsed().as_secs_f32()
    );
    Ok(LoadedModel {
        id: spec.id.to_owned(),
        spec,
        tokenizer,
        encoder,
        decoder,
    })
}

fn tensor_i64(dims: Vec<usize>, data: Vec<i64>) -> Result<ort::value::Value, String> {
    Tensor::from_array((dims, data))
        .map(|tensor| tensor.into_dyn())
        .map_err(|error| format!("translate input: {error}"))
}

fn tensor_f32(dims: Vec<usize>, data: Vec<f32>) -> Result<ort::value::Value, String> {
    Tensor::from_array((dims, data))
        .map(|tensor| tensor.into_dyn())
        .map_err(|error| format!("translate input: {error}"))
}

fn tensor_bool(value: bool) -> Result<ort::value::Value, String> {
    Tensor::from_array(([1usize], vec![value]))
        .map(|tensor| tensor.into_dyn())
        .map_err(|error| format!("translate input: {error}"))
}

/// Translates one non-empty sentence using the loaded MarianMT encoder +
/// merged KV-cache decoder.
fn translate_one(
    engine: &mut LoadedModel,
    text: &str,
    prefix: &str,
    cancel: &AtomicBool,
) -> Result<String, String> {
    let encoding = engine
        .tokenizer
        .encode(text, true)
        .map_err(|error| format!("translate tokenize: {error}"))?;
    let mut input_ids: Vec<i64> = Vec::with_capacity(encoding.len() + 1);
    let prefix_tok = prefix.trim();
    if !prefix_tok.is_empty() {
        if let Some(id) = engine.tokenizer.token_to_id(prefix_tok) {
            input_ids.push(i64::from(id));
        } else {
            log::warn!("translate: prefix token {prefix_tok:?} not found in vocab");
        }
    }
    input_ids.extend(encoding.get_ids().iter().map(|&id| i64::from(id)));
    if input_ids.is_empty() {
        return Ok(String::new());
    }
    // Truncate extremely long segments cleanly at Marian's 512-token limit.
    if input_ids.len() > 512 {
        input_ids.truncate(511);
        input_ids.push(engine.spec.eos_token_id);
    }
    let src_len = input_ids.len();
    let attention_mask = vec![1i64; src_len];

    // 1. Run encoder once for the whole sentence.
    let mut enc_outputs = engine
        .encoder
        .run(vec![
            (
                Cow::Borrowed("input_ids"),
                SessionInputValue::from(tensor_i64(vec![1, src_len], input_ids)?),
            ),
            (
                Cow::Borrowed("attention_mask"),
                SessionInputValue::from(tensor_i64(vec![1, src_len], attention_mask.clone())?),
            ),
        ])
        .map_err(|error| format!("translate encoder: {error}"))?;
    let encoder_hidden = enc_outputs
        .remove("last_hidden_state")
        .ok_or_else(|| "translate encoder missing last_hidden_state".to_owned())?;

    // 2. Autoregressive greedy decoding with merged KV cache.
    let layers = engine.spec.decoder_layers;
    let heads = engine.spec.decoder_heads;
    let head_dim = engine.spec.head_dim;
    let start_id = engine.spec.decoder_start_token_id;
    let eos_id = engine.spec.eos_token_id;

    let max_new_tokens = (src_len * 3 + 16).clamp(24, 200);
    let mut dec_cache: Vec<Option<ort::value::Value>> = (0..layers * 2).map(|_| None).collect();
    let mut enc_cache: Vec<Option<ort::value::Value>> = (0..layers * 2).map(|_| None).collect();
    let mut generated: Vec<u32> = Vec::with_capacity(src_len + 16);
    let mut next_input_id = start_id;
    let encoder_mask_val = tensor_i64(vec![1, src_len], attention_mask)?;

    for step in 0..max_new_tokens {
        if cancel.load(Ordering::Relaxed) {
            return Err("translation cancelled".to_owned());
        }
        let use_cache = step > 0;
        let mut inputs: Vec<(Cow<'static, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(4 + layers * 4);
        inputs.push((
            Cow::Borrowed("input_ids"),
            SessionInputValue::from(tensor_i64(vec![1, 1], vec![next_input_id])?),
        ));
        inputs.push((
            Cow::Borrowed("encoder_attention_mask"),
            SessionInputValue::from(encoder_mask_val.view()),
        ));
        inputs.push((
            Cow::Borrowed("encoder_hidden_states"),
            SessionInputValue::from(encoder_hidden.view()),
        ));
        inputs.push((
            Cow::Borrowed("use_cache_branch"),
            SessionInputValue::from(tensor_bool(use_cache)?),
        ));

        for layer in 0..layers {
            for (slot, kind) in ["key", "value"].iter().enumerate() {
                let dec_val = match dec_cache[layer * 2 + slot].take() {
                    Some(v) => SessionInputValue::from(v),
                    None => SessionInputValue::from(tensor_f32(
                        vec![1, heads, 0, head_dim],
                        Vec::new(),
                    )?),
                };
                inputs.push((
                    Cow::Owned(format!("past_key_values.{layer}.decoder.{kind}")),
                    dec_val,
                ));
                let enc_val = match &enc_cache[layer * 2 + slot] {
                    Some(v) => SessionInputValue::from(v.view()),
                    None => SessionInputValue::from(tensor_f32(
                        vec![1, heads, 0, head_dim],
                        Vec::new(),
                    )?),
                };
                inputs.push((
                    Cow::Owned(format!("past_key_values.{layer}.encoder.{kind}")),
                    enc_val,
                ));
            }
        }

        let mut outputs = engine
            .decoder
            .run(inputs)
            .map_err(|error| format!("translate decoder step {step}: {error}"))?;

        let next_token = {
            let logits_val = outputs
                .get("logits")
                .ok_or_else(|| "translate decoder missing logits".to_owned())?;
            let (shape, logits) = logits_val
                .try_extract_tensor::<f32>()
                .map_err(|error| format!("translate logits: {error}"))?;
            let vocab = *shape.last().unwrap_or(&0) as usize;
            if vocab == 0 || logits.len() < vocab {
                return Err("translate decoder returned empty logits".to_owned());
            }
            let slice = &logits[logits.len() - vocab..];
            argmax_token(slice, start_id)
        };

        // Always advance decoder self-attention KV cache; capture encoder
        // cross-attention KV cache once on step 0 and reuse it verbatim.
        for layer in 0..layers {
            for (slot, kind) in ["key", "value"].iter().enumerate() {
                let dec_name = format!("present.{layer}.decoder.{kind}");
                dec_cache[layer * 2 + slot] = Some(
                    outputs
                        .remove(dec_name.as_str())
                        .ok_or_else(|| format!("translate decoder missing {dec_name}"))?,
                );
                if step == 0 {
                    let enc_name = format!("present.{layer}.encoder.{kind}");
                    enc_cache[layer * 2 + slot] = Some(
                        outputs
                            .remove(enc_name.as_str())
                            .ok_or_else(|| format!("translate decoder missing {enc_name}"))?,
                    );
                }
            }
        }

        if next_token == eos_id {
            break;
        }
        generated.push(next_token as u32);
        if has_runaway_repetition(&generated) {
            break;
        }
        next_input_id = next_token;
    }

    let decoded = engine
        .tokenizer
        .decode(&generated, true)
        .map_err(|error| format!("translate decode: {error}"))?;
    Ok(clean_translation(&decoded))
}

fn argmax_token(logits: &[f32], suppress_id: i64) -> i64 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if idx as i64 == suppress_id || !val.is_finite() {
            continue;
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as i64
}

/// Stops degenerate loops where a decoder repeats the same short span 3 times.
fn has_runaway_repetition(tokens: &[u32]) -> bool {
    let len = tokens.len();
    for span in 1..=4 {
        if len >= span * 3 {
            let a = &tokens[len - span..];
            let b = &tokens[len - span * 2..len - span];
            let c = &tokens[len - span * 3..len - span * 2];
            if a == b && b == c {
                return true;
            }
        }
    }
    false
}

/// Cleans SentencePiece artifacts and extra whitespace after decoding.
fn clean_translation(raw: &str) -> String {
    raw.replace('▁', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_handles_direct_pivot_and_identity_pairs() {
        assert!(route_steps("pt", "pt").expect("same").is_empty());
        assert!(route_steps("pt-BR", "pt").expect("normalized").is_empty());

        let pt_en = route_steps("pt", "en").expect("pt->en");
        assert_eq!(pt_en.len(), 1);
        assert_eq!(pt_en[0].model_id, "romance-en");
        assert_eq!(pt_en[0].prefix, "");

        let en_pt = route_steps("en", "pt").expect("en->pt");
        assert_eq!(en_pt.len(), 1);
        assert_eq!(en_pt[0].model_id, "en-romance");
        assert_eq!(en_pt[0].prefix, ">>pt_br<< ");

        let ja_pt = route_steps("ja", "pt").expect("ja->pt pivot");
        assert_eq!(ja_pt.len(), 2);
        assert_eq!(ja_pt[0].model_id, "ja-en");
        assert_eq!(ja_pt[1].model_id, "en-romance");
        assert_eq!(ja_pt[1].prefix, ">>pt_br<< ");

        let pt_es = route_steps("pt", "es").expect("pt->es pivot");
        assert_eq!(pt_es.len(), 2);
        assert_eq!(pt_es[0].model_id, "romance-en");
        assert_eq!(pt_es[1].model_id, "en-romance");
        assert_eq!(pt_es[1].prefix, ">>es<< ");
    }

    #[test]
    fn defaults_are_portuguese_and_english_first() {
        assert_eq!(SUPPORTED_LANGUAGES[0].code, "pt");
        assert!(SUPPORTED_LANGUAGES[0].is_default);
        assert_eq!(SUPPORTED_LANGUAGES[1].code, "en");
        assert!(SUPPORTED_LANGUAGES[1].is_default);
        assert!(SUPPORTED_LANGUAGES[2..].iter().all(|l| !l.is_default));
    }

    #[test]
    fn every_language_model_reference_exists_in_manifest() {
        for lang in SUPPORTED_LANGUAGES {
            if !lang.to_en_model.is_empty() {
                assert!(
                    known_model(lang.to_en_model).is_some(),
                    "missing to_en_model {} for {}",
                    lang.to_en_model,
                    lang.code
                );
            }
            if !lang.from_en_model.is_empty() {
                assert!(
                    known_model(lang.from_en_model).is_some(),
                    "missing from_en_model {} for {}",
                    lang.from_en_model,
                    lang.code
                );
            }
        }
    }

    #[test]
    fn runaway_repetition_detector_catches_loops() {
        assert!(!has_runaway_repetition(&[10, 20, 30, 10, 20]));
        assert!(has_runaway_repetition(&[5, 10, 10, 10]));
        assert!(has_runaway_repetition(&[1, 2, 3, 2, 3, 2, 3]));
    }

    /// Real end-to-end ONNX translation verification downloading `en-romance`
    /// and `romance-en` into a temp folder and translating PT <-> EN sentences.
    /// Run explicitly with:
    /// `cargo test -p concat-speech -- --ignored --nocapture translates_pt_and_en_end_to_end`
    #[test]
    #[ignore = "downloads ~226 MB of ONNX models to verify real translation"]
    fn translates_pt_and_en_end_to_end() {
        let scratch = std::env::temp_dir().join("capcraft-translate-e2e");
        let dirs = AppDirs::under(&scratch);
        let translator = Translator::new();
        translator
            .download_for_pair(&dirs, "en", "pt", |_| {})
            .expect("en-romance downloaded");
        translator
            .download_for_pair(&dirs, "pt", "en", |_| {})
            .expect("romance-en downloaded");

        let en_inputs = vec![
            "Hello everyone, welcome back to the channel!".to_owned(),
            "Today we are going to edit a video on our phone.".to_owned(),
        ];
        let pt_outputs = translator
            .translate_batch(&dirs, "en", "pt", &en_inputs, |_| {})
            .expect("en->pt translated");
        for (src, tgt) in en_inputs.iter().zip(&pt_outputs) {
            eprintln!("EN -> PT: {src:?} => {tgt:?}");
            assert!(!tgt.is_empty());
        }

        let pt_inputs = vec![
            "Olá pessoal, hoje vamos testar as legendas automáticas bilíngues.".to_owned(),
            "Isso funciona completamente offline no celular.".to_owned(),
        ];
        let en_outputs = translator
            .translate_batch(&dirs, "pt", "en", &pt_inputs, |_| {})
            .expect("pt->en translated");
        for (src, tgt) in pt_inputs.iter().zip(&en_outputs) {
            eprintln!("PT -> EN: {src:?} => {tgt:?}");
            assert!(!tgt.is_empty());
        }
    }
}
