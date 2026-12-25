// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

pub(super) fn lang_name_en(code: &str) -> &str {
  match code {
    "en" => "English",
    "ru" => "Russian",
    "zh" => "Chinese",
    "ja" => "Japanese",
    "ko" => "Korean",
    "de" => "German",
    "fr" => "French",
    "es" => "Spanish",
    "nl" => "Dutch",
    "pt" => "Portuguese",
    "it" => "Italian",
    "he" => "Hebrew",
    "ar" => "Arabic",
    "uk" => "Ukrainian",
    "pl" => "Polish",
    "tr" => "Turkish",
    "vi" => "Vietnamese",
    "th" => "Thai",
    "id" => "Indonesian",
    "hi" => "Hindi",
    "fa" => "Persian",
    other => other,
  }
}

pub(super) fn lang_name_zh(code: &str) -> &str {
  match code {
    "en" => "英语",
    "ru" => "俄语",
    "zh" => "中文",
    "ja" => "日语",
    "ko" => "韩语",
    "de" => "德语",
    "fr" => "法语",
    "es" => "西班牙语",
    "pt" => "葡萄牙语",
    "it" => "意大利语",
    "he" => "希伯来语",
    "ar" => "阿拉伯语",
    "uk" => "乌克兰语",
    other => other,
  }
}

/// Formats Tencent's official Hy-MT3 translation prompt (English template for non-ZH pairs,
/// Chinese template when either language is Chinese).
pub(crate) fn format_prompt(
  text: &str,
  source: &str,
  target: &str,
  context: Option<&str>,
) -> String {
  let uses_zh = source == "zh" || target == "zh";
  match (uses_zh, context.filter(|c| !c.trim().is_empty())) {
    (true, Some(ctx)) => format!(
      "{ctx}\n参考上面的信息，把下面的文本翻译为{}，注意不需要翻译上文，也不要额外解释：\n{text}",
      lang_name_zh(target)
    ),
    (true, None) => {
      format!(
        "将以下文本翻译为{}，注意只需要输出翻译后的结果，不要额外解释：\n{text}",
        lang_name_zh(target)
      )
    }
    (false, Some(ctx)) => format!(
      "{ctx}\nBased on the context above, translate only the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    ),
    (false, None) => format!(
      "Translate the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    ),
  }
}

/// Formats a Hy-MT3 / Qwen3 prompt with an optional terminology glossary.
pub(crate) fn format_prompt_with(
  text: &str,
  source: &str,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let uses_zh = source == "zh" || target == "zh";
  let ctx = context.map(str::trim).filter(|c| !c.is_empty());
  let mut out = format_prompt(text, source, target, ctx);
  if !glossary.is_empty() {
    let list = glossary
      .iter()
      .map(|(k, v)| format!("{} -> {}", k.trim(), v.trim()))
      .collect::<Vec<_>>()
      .join("\n");
    if uses_zh {
      out = format!("参考下面的术语表（不要额外解释）：\n{list}\n\n{out}");
    } else {
      out =
        format!("Use the following glossary (without additional explanation):\n{list}\n\n{out}");
    }
  }
  out
}

/// Formats an Index-Translate-2B prompt, upgrading to its `instTrans` constraint template when
/// prior context or terminology glossary entries are supplied.
pub(crate) fn format_inst_trans(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let ctx = context.map(str::trim).filter(|s| !s.is_empty());
  if ctx.is_none() && glossary.is_empty() {
    return format!(
      "Translate the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    );
  }
  let src_label = source
    .map(str::trim)
    .filter(|s| !s.is_empty())
    .map(|s| format!("{} ", lang_name_en(s)))
    .unwrap_or_default();
  let mut out = format!(
    "Please translate the following {src_label}subtitle into {} and strictly follow all constraints.\n\
     【Source Text】\n{text}\n\n【Constraints】\n",
    lang_name_en(target)
  );
  let mut n = 1;
  if let Some(ctx) = ctx {
    out.push_str(&format!(
      "{n}. 【Context】Prior dialogue (for disambiguation only, do not translate):\n{ctx}\n"
    ));
    n += 1;
  }
  if !glossary.is_empty() {
    let terms = glossary
      .iter()
      .map(|(k, v)| format!("{}→{}", k.trim(), v.trim()))
      .collect::<Vec<_>>()
      .join(", ");
    out.push_str(&format!("{n}. 【Hard Constraints】Terminology glossary: {terms}.\n"));
  }
  out.push_str("Output the translation directly, without any extra explanation.");
  out
}

/// The English name Riva-Translate's chat template gives a language code (its `language_pairs`
/// table): the regional variants the model lists keep their own names.
pub(super) fn riva_lang_name(code: &str) -> &str {
  match code {
    "en" => "English",
    "cs" => "Czech",
    "da" => "Danish",
    "de" => "German",
    "el" => "Greek",
    "es" | "es-es" => "European Spanish",
    "es-us" => "Latin American Spanish",
    "fi" => "Finnish",
    "fr" => "French",
    "hu" => "Hungarian",
    "it" => "Italian",
    "lt" => "Lithuanian",
    "lv" => "Latvian",
    "nl" => "Dutch",
    "no" => "Norwegian",
    "pl" => "Polish",
    "pt" | "pt-pt" => "European Portuguese",
    "pt-br" => "Brazilian Portuguese",
    "ro" => "Romanian",
    "ru" => "Russian",
    "sk" => "Slovak",
    "sv" => "Swedish",
    "zh" | "zh-cn" => "Simplified Chinese",
    "zh-tw" => "Traditional Chinese",
    "ja" => "Japanese",
    "hi" => "Hindi",
    "ko" => "Korean",
    "et" => "Estonian",
    "sl" => "Slovenian",
    "bg" => "Bulgarian",
    "uk" => "Ukrainian",
    "hr" => "Croatian",
    "ar" => "Arabic",
    "vi" => "Vietnamese",
    "tr" => "Turkish",
    "id" => "Indonesian",
    "th" => "Thai",
    other => other,
  }
}

/// Riva-Translate's official chat prompt: a `System` turn naming the language pair (the model's
/// `language_pairs` template, e.g. `ru-en` is Russian to English), a `User` turn with the text,
/// and the `Assistant` turn to generate. Each turn is wrapped in `<s>`/`</s>` control tags.
/// Breaks literal `<s>` / `</s>` control tags in untrusted Riva prompt fields so the Tekken
/// encoder cannot promote them into BOS/EOS tokens.
pub(super) fn escape_riva_tags(text: &str) -> std::borrow::Cow<'_, str> {
  if !text.contains("<s>") && !text.contains("</s>") {
    return std::borrow::Cow::Borrowed(text);
  }
  std::borrow::Cow::Owned(text.replace("</s>", "</ s>").replace("<s>", "< s>"))
}

pub(crate) fn format_riva(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let target = target.trim();
  let mut system = match (source.map(str::trim).filter(|s| !s.is_empty()), target) {
    (Some(source), target) if !target.is_empty() => Some(format!(
      "You are an expert at translating text from {} to {}.",
      riva_lang_name(source),
      riva_lang_name(target)
    )),
    (None, target) if !target.is_empty() => {
      Some(format!("You are an expert at translating text to {}.", riva_lang_name(target)))
    }
    _ => None,
  };
  if !glossary.is_empty() {
    let terms = glossary
      .iter()
      .map(|(k, v)| format!("{} -> {}", escape_riva_tags(k.trim()), escape_riva_tags(v.trim())))
      .collect::<Vec<_>>()
      .join("; ");
    system
      .get_or_insert_with(String::new)
      .push_str(&format!("\nTerminology (use these translations): {terms}."));
  }
  let mut user = String::new();
  if let Some(ctx) = context.map(str::trim).filter(|c| !c.is_empty()) {
    user.push_str("Context:\n");
    user.push_str(&escape_riva_tags(ctx));
    user.push_str("\n\n");
  }
  user.push_str(&escape_riva_tags(text.trim()));
  let mut out = String::new();
  if let Some(system) = system.filter(|s| !s.is_empty()) {
    out.push_str("<s>System\n");
    out.push_str(&system);
    out.push_str("</s>\n");
  }
  out.push_str("<s>User\n");
  out.push_str(&user);
  out.push_str("</s>\n<s>Assistant\n");
  out
}
