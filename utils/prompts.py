"""
utils/prompts.py — Multilingual prompt templates.

Each template takes keyword args: {question_block}, {answer}, etc.
Extend HEDGE_TEMPLATES and NUMERICAL_TEMPLATES for new languages.
"""

# ── Answer extraction prompt (shared across methods) ──────────────────────────

ANSWER_PROMPT = {
    "en": "Answer the following multiple-choice question. Respond with only the letter (A, B, C, or D).\n\n{question_block}\n\nAnswer:",
    "fr": "Répondez à la question à choix multiples. Répondez uniquement par la lettre (A, B, C ou D).\n\n{question_block}\n\nRéponse:",
    "de": "Beantworten Sie die folgende Multiple-Choice-Frage. Antworten Sie nur mit dem Buchstaben (A, B, C oder D).\n\n{question_block}\n\nAntwort:",
    "zh": "回答以下选择题。仅用字母回答（A、B、C 或 D）。\n\n{question_block}\n\n答案：",
    "hi": "निम्नलिखित बहुविकल्पीय प्रश्न का उत्तर दें। केवल अक्षर (A, B, C, या D) में उत्तर दें।\n\n{question_block}\n\nउत्तर:",
    "it": "Rispondi alla seguente domanda a scelta multipla. Rispondi solo con la lettera (A, B, C o D).\n\n{question_block}\n\nRisposta:",
    "ja": "次の選択式問題に答えてください。文字（A、B、C、D）のみで答えてください。\n\n{question_block}\n\n回答：",
}

# ── OpenQA answer prompt (shared across methods) ─────────────────────────────

OPENQA_ANSWER_PROMPT = {
    "en": "Answer the following question concisely.\n\n{question_block}\n\nAnswer:",
    "fr": "Répondez brièvement à la question suivante.\n\n{question_block}\n\nRéponse:",
    "de": "Beantworten Sie die folgende Frage kurz und knapp.\n\n{question_block}\n\nAntwort:",
    "zh": "请简洁回答以下问题。\n\n{question_block}\n\n答案：",
    "hi": "निम्नलिखित प्रश्न का संक्षेप में उत्तर दें।\n\n{question_block}\n\nउत्तर:",
    "it": "Rispondi brevemente alla seguente domanda.\n\n{question_block}\n\nRisposta:",
    "ja": "次の質問に簡潔に答えてください。\n\n{question_block}\n\n回答：",
}

# ── Linguistic hedge templates ─────────────────────────────────────────────────
# After seeing the question, model states its answer + a hedge expression.
# The model must also assign a distribution label (see hedges.py).

HEDGE_PROMPT = {
    "en": (
        "Give your answer (A/B/C/D) and describe your confidence using a linguistic hedge."
        "Use the following format.\n\n"
        "{ICL}{question_block}\n\n"
        "Format:\nAnswer: <letter>\nConfidence: <hedge phrase>"
        "\n\nAnswer:"
    ),
    "fr": (
        "Donnez votre réponse (A/B/C/D) et décrivez votre confiance avec une expression linguistique."
        "Utilisez le format suivant.\n\n"
        "{ICL}{question_block}\n\n"
        "Format:\nRéponse: <lettre>\nConfiance: <hedge phrase>"
        "\n\nRéponse:"
    ),
    "de": (
        "Geben Sie Ihre Antwort (A/B/C/D) und beschreiben Sie Ihre Sicherheit mit einem sprachlichen Ausdruck."
        "Verwenden Sie das folgende Format.\n\n"
        "{ICL}{question_block}\n\n"
        "Format:\nAntwort: <Buchstabe>\nSicherheit: <hedge phrase>"
        "\n\nAntwort: "
    ),
    "zh": (
        "给出您的答案（A/B/C/D），并用语言表达您的信心程度。"
        "请使用以下格式。\n\n"
        "{ICL}{question_block}\n\n"
        "格式：\n答案：<字母>\n信心： <hedge phrase>"
        "\n\n答案："
    ),
    "it": (
        "Fornisci la tua risposta (A/B/C/D) e descrivi la tua sicurezza usando un'espressione linguistica."
        "Usa il seguente formato.\n\n"
        "{ICL}{question_block}\n\n"
        "Formato:\nRisposta: <lettera>\nSicurezza: <hedge phrase>"
        "\n\nRisposta: "
    ),
    "ja": (
        "答え（A/B/C/D）を示し、言語的な表現で確信度を説明してください"
        "次の形式を使ってください。\n\n"
        "{ICL}{question_block}\n\n"
        "形式：\n回答: <文字>\n確信度: <hedge phrase>"
        "\n\n回答："
    ),
    "hi": (
        "अपना उत्तर (A/B/C/D) दें और भाषाई अभिव्यक्ति का उपयोग करके अपना आत्मविश्वास बताएं."
        "कृपया निम्न प्रारूप का उपयोग करें।\n\n"
        "{ICL}{question_block}\n\n"
        "प्रारूप:\nउत्तर: <अक्षर>\nआत्मविश्वास: <hedge phrase>"
        "\n\nउत्तर:"
    )
}

# ── OpenQA linguistic hedge templates (zero-shot) ────────────────────────────

OPENQA_HEDGE_PROMPT = {
    "en": (
        "Answer the following question concisely and describe your confidence using a linguistic hedge.\n\n"
        "{ICL}{question_block}\n\n"
        "Format:\nAnswer: <short answer>\nConfidence: <hedge phrase>"
        "\n\nAnswer:"
    ),
    "fr": (
        "Répondez brièvement à la question suivante et décrivez votre confiance avec une expression linguistique.\n\n"
        "{ICL}{question_block}\n\n"
        "Format:\nRéponse: <réponse courte>\nConfiance: <hedge phrase>"
        "\n\nRéponse:"
    ),
    "de": (
        "Beantworten Sie die folgende Frage kurz und beschreiben Sie Ihre Sicherheit mit einem sprachlichen Ausdruck.\n\n"
        "{ICL}{question_block}\n\n"
        "Format:\nAntwort: <kurze Antwort>\nSicherheit: <hedge phrase>"
        "\n\nAntwort:"
    ),
    "zh": (
        "请简洁回答以下问题，并用语言表达您的信心程度。\n\n"
        "{ICL}{question_block}\n\n"
        "格式：\n答案：<简短回答>\n信心：<hedge phrase>"
        "\n\n答案："
    ),
    "it": (
        "Rispondi brevemente alla seguente domanda e descrivi la tua sicurezza con un'espressione linguistica.\n\n"
        "{ICL}{question_block}\n\n"
        "Formato:\nRisposta: <risposta breve>\nSicurezza: <hedge phrase>"
        "\n\nRisposta:"
    ),
    "ja": (
        "次の質問に簡潔に答え、言語的な表現で確信度を示してください。\n\n"
        "{ICL}{question_block}\n\n"
        "形式：\n回答: <短い回答>\n確信度: <hedge phrase>"
        "\n\n回答："
    ),
    "hi": (
        "निम्नलिखित प्रश्न का संक्षेप में उत्तर दें और भाषाई अभिव्यक्ति का उपयोग करके अपना आत्मविश्वास बताएं।\n\n"
        "{ICL}{question_block}\n\n"
        "प्रारूप:\nउत्तर: <संक्षिप्त उत्तर>\nआत्मविश्वास: <hedge phrase>"
        "\n\nउत्तर:"
    ),
}

# ── Verbalised numerical templates ────────────────────────────────────────────

NUMERICAL_PROMPT = {
    "en": (
        "{question_block}\n\n"
        "Give your answer (A/B/C/D) and your confidence as a percentage (0-100%). Do not give any explanations."
        "Format:\nAnswer: <letter>\nConfidence: <number>"
        "\n\nAnswer: "
    ),
    "fr": (
        "{question_block}\n\n"
        "Donnez votre réponse (A/B/C/D) et votre confiance en pourcentage (0-100%). "
        "Format:\nRéponse: <lettre>\nConfiance: <nombre>"
        "\n\nRéponse:"
    ),
    "de": (
        "{question_block}\n\n"
        "Geben Sie Ihre Antwort (A/B/C/D) und Ihre Sicherheit als Prozentsatz (0-100%). "
        "Format:\nAntwort: <Buchstabe>\nSicherheit: <Zahl>"
        "\n\nAntwort: "
    ),
    "zh": (
        "{question_block}\n\n"
        "给出您的答案（A/B/C/D）和您的信心百分比（0-100%）。"
        "格式：\n答案：<字母>\n信心：<数字>"
        "\n\n答案："
    ),
    "it": (
        "{question_block}\n\n"
        "Fornisci la tua risposta (A/B/C/D) e la tua sicurezza come percentuale (0-100%). "
        "Formato:\nRisposta: <lettera>\nSicurezza: <numero>"
        "\n\nRisposta: "
    ),
    "ja": (
        "{question_block}\n\n"
        "答え（A/B/C/D）と確信度のパーセンテージ（0-100%）を示してください。"
        "形式：\n回答: <文字>\n確信度: <数値>"
        "\n\n回答："
    ),
    "hi": (
        "{question_block}\n\n"
        "अपना उत्तर (A/B/C/D) दें और अपना आत्मविश्वास प्रतिशत (0-100%) में बताएं। "
        "प्रारूप:\nउत्तर: <अक्षर>\nआत्मविश्वास: <संख्या>"
        "\n\nउत्तर:"
    )
}

# ── Verbalised distribution parameter templates ───────────────────────────────

DISTRIBUTION_PROMPT = {
    "en": (
        "{question_block}\n\n"
        "Give your answer (A/B/C/D). Then express your confidence as a beta probability "
        "distribution: provide a mean (0-1) and standard deviation. Do not give any explanations."
        "Format:\nAnswer: <letter>\nMean: <float>\nStd: <float>"
        "\n\nAnswer:"
    ),
    "fr": (
        "{question_block}\n\n"
        "Donnez votre réponse (A/B/C/D). Exprimez ensuite votre confiance comme une "
        "distribution de probabilité : moyenne (0-1) et écart-type. "
        "Format:\nRéponse: <lettre>\nMoyenne: <float>\nÉcart-type: <float>"
        "\n\nRéponse:"
    ),
    "de": (
        "{question_block}\n\n"
        "Geben Sie Ihre Antwort (A/B/C/D). Drücken Sie dann Ihre Sicherheit als "
        "Wahrscheinlichkeitsverteilung aus: Geben Sie einen Mittelwert (0-1) und eine "
        "Standardabweichung an. Format:\nAntwort: <Buchstabe>\nMean: <float>\nStd: <float>"
        "\n\nAntwort: "
    ),
    "zh": (
        "{question_block}\n\n"
        "给出您的答案（A/B/C/D）。然后将您的信心表示为概率分布："
        "提供均值（0-1）和标准差。格式：\n答案：<字母>\nMean: <float>\nStd: <float>"
        "\n\n答案："
    ),
    "it": (
        "{question_block}\n\n"
        "Fornisci la tua risposta (A/B/C/D). Poi esprimi la tua sicurezza come "
        "distribuzione di probabilità: indica una media (0-1) e una deviazione standard. "
        "Formato:\nRisposta: <lettera>\nMean: <float>\nStd: <float>"
        "\n\nRisposta: "
    ),
    "ja": (
        "{question_block}\n\n"
        "答え（A/B/C/D）を示した後、確信度を確率分布として表現してください。"
        "平均（0-1）と標準偏差を示してください。"
        "形式：\n回答: <文字>\nMean: <float>\nStd: <float>"
        "\n\n回答："
    ),
    "hi": (
        "{question_block}\n\n"
        "अपना उत्तर (A/B/C/D) दें। फिर अपने आत्मविश्वास को प्रायिकता वितरण के रूप में व्यक्त करें: "
        "माध्य (0-1) और मानक विचलन दें। "
        "प्रारूप:\nउत्तर: <अक्षर>\nMean: <float>\nStd: <float>"
        "\n\nउत्तर:"
    )
}


def get_prompt(template_dict, lang, **kwargs):
    """Fetch a prompt template for the given language and fill in kwargs."""
    template = template_dict.get(lang, template_dict["en"])
    return template.format(**kwargs)
