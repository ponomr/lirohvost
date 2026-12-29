#!/usr/bin/env python3
"""Сверяет черновик с корпусом автора и показывает, где текст выходит за его привычки.

Анализатор измеряет корпус, этот скрипт теми же мерками измеряет написанный текст.
Замечания — подсказки, а не приговор: их читает модель и решает по тексту.

Использование:
    python3 check_draft.py draft.txt --corpus corpus.txt
    python3 check_draft.py draft.txt --profile voice-profile.json [--channel "Блог"]
    cat draft.txt | python3 check_draft.py - --corpus corpus.txt

Зависимостей нет (только stdlib). Лежит рядом с analyze_corpus.py и берёт счёт из него.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_corpus as corpus  # noqa: E402

MIN_CHANNEL_SAMPLES = 5      # меньше — длину и концовки берём по всему корпусу
MIN_WORDS_FOR_RATES = 80     # на коротком тексте частота знаков ничего не значит
MIN_SENTENCES_FOR_RHYTHM = 6
RATE_FACTOR = 2              # знак вдвое чаще, чем у автора
SENTENCE_LENGTH_TOLERANCE = 0.35


def load_profile(path, channel):
    """Свои образцы из voice-profile.json: (все, образцы канала)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    own, in_channel = [], []
    for item in data.get("corpus", []):
        if isinstance(item, str):  # профиль version 1: строки без канала
            own.append(item)
            continue
        if item.get("kind", "own") != "own":
            continue
        own.append(item["text"])
        if channel and item.get("channel") == channel:
            in_channel.append(item["text"])
    return own, in_channel


def length_range(samples):
    """Диапазон длины образцов: без крайних 10% с каждой стороны, если образцов хватает."""
    lengths = sorted(map(len, samples))
    cut = len(lengths) // 10
    kept = lengths[cut:len(lengths) - cut] if cut else lengths
    return kept[0], kept[-1]


def check(draft, own, in_channel):
    notes = []
    shape = in_channel if len(in_channel) >= MIN_CHANNEL_SAMPLES else own
    total = len(own)
    joined = "\n".join(own)
    draft_lower, corpus_lower = draft.lower(), joined.lower()
    draft_words = len(corpus.WORD_RE.findall(draft))

    low, high = length_range(shape)
    if len(shape) >= MIN_CHANNEL_SAMPLES and not low * 0.8 <= len(draft) <= high * 1.2:
        notes.append(f"Длина: {len(draft)} символов, у автора обычно {low}–{high}.")

    draft_sents, corpus_sents = corpus.sentence_lengths([draft]), corpus.sentence_lengths(shape)
    if len(draft_sents) >= MIN_SENTENCES_FOR_RHYTHM and corpus_sents:
        mine, his = sum(draft_sents) / len(draft_sents), sum(corpus_sents) / len(corpus_sents)
        if abs(mine - his) > his * SENTENCE_LENGTH_TOLERANCE:
            notes.append(f"Ритм: в среднем {mine:.1f} слов в предложении, у автора {his:.1f}.")
        for label, test in (("коротких (≤5 слов)", lambda n: n <= 5), ("длинных (≥20 слов)", lambda n: n >= 20)):
            share = 100 * sum(map(test, corpus_sents)) / len(corpus_sents)
            if share >= 15 and not any(map(test, draft_sents)):
                notes.append(f"Ритм: нет {label} предложений, у автора их {share:.0f}%.")

    candidates = corpus.FILLER_CANDIDATES_RU + corpus.FILLER_CANDIDATES_EN
    in_corpus = corpus.phrase_counts(corpus_lower, candidates)
    for word, n in corpus.phrase_counts(draft_lower, candidates).most_common():
        if word not in in_corpus:
            notes.append(f"Вводное `{word}` ({n} раз): в корпусе автора его нет.")
            continue
        per_sample = [corpus.phrase_counts(s.lower(), [word])[word] for s in own]
        share = corpus.pct(sum(1 for x in per_sample if x), total)
        if n > max(per_sample):
            notes.append(f"Вводное `{word}`: {n} раз в одном тексте, у автора не больше "
                         f"{max(per_sample)} (слово есть в {share} текстов).")

    draft_rates, corpus_rates = corpus.punctuation_per_1000(draft), corpus.punctuation_per_1000(joined)
    for name, count in corpus.PUNCTUATION.items():
        n = count(draft)
        if n and not count(joined):
            notes.append(f"Пунктуация: {name} ({n}) — в корпусе автора их нет.")
        elif (draft_words >= MIN_WORDS_FOR_RATES and n >= 3
              and draft_rates[name] > corpus_rates[name] * RATE_FACTOR):
            notes.append(f"Пунктуация: {name} {draft_rates[name]} на 1000 слов, "
                         f"у автора {corpus_rates[name]}.")

    known = set(corpus.count_markers(joined, corpus.TEXT_MARKERS)) | set(corpus.EMOJI_RE.findall(joined))
    used = list(corpus.count_markers(draft, corpus.TEXT_MARKERS)) + corpus.EMOJI_RE.findall(draft)
    for marker in dict.fromkeys(m for m in used if m not in known and m.strip("\ufe0f")):
        notes.append(f"Маркер тона {marker}: в корпусе автора его нет.")

    corpus_forms = corpus.anti_slop_forms(own)
    for name, (count, examples) in corpus.anti_slop_forms([draft]).items():
        if not count or name == "пассив":
            continue
        if name == corpus.COPULAR_FORM:
            notes.append(f"Форма анти-слоя: {name} — запрет без исключений: «{examples[0]}».")
        elif not corpus.should_soften(name, corpus_forms[name][0], total):
            notes.append(f"Форма анти-слоя: {name} — у автора она редка "
                         f"({corpus.pct(corpus_forms[name][0], total)} текстов): «{examples[0]}».")

    ending = corpus.classify_ending(draft)
    endings = {corpus.classify_ending(s) for s in shape}
    if len(shape) >= MIN_CHANNEL_SAMPLES and ending not in endings:
        notes.append(f"Концовка: {ending}; автор заканчивает иначе ({', '.join(sorted(endings))}).")

    return notes


def main():
    parser = argparse.ArgumentParser(description="Сверка черновика с корпусом автора.")
    parser.add_argument("draft", help="файл с черновиком или - для stdin")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", help="файл со своими образцами (как для analyze_corpus.py)")
    source.add_argument("--profile", help="voice-profile.json собранного голоса")
    parser.add_argument("--channel", help="канал из профиля: длина, ритм и концовка берутся по нему")
    args = parser.parse_args()

    draft = corpus.read_input(args.draft).strip()
    if args.profile:
        own, in_channel = load_profile(args.profile, args.channel)
    else:
        own, in_channel = corpus.split_samples(corpus.read_input(args.corpus)), []
    if not draft or not own:
        print("Нет черновика или своих образцов — сверять не с чем.", file=sys.stderr)
        sys.exit(1)

    words = len(corpus.WORD_RE.findall("\n".join(own)))
    tier = corpus.confidence_tier(words, len(own))
    notes = check(draft, own, in_channel)

    print(f"# Сверка черновика с корпусом ({len(own)} образцов, {words} слов, надёжность {tier})\n")
    if args.channel and len(in_channel) < MIN_CHANNEL_SAMPLES:
        print(f"> В канале «{args.channel}» образцов {len(in_channel)}: длина и концовка не сверялись "
              "или взяты по всему корпусу.\n")
    if notes:
        print("\n".join(f"- {note}" for note in notes))
        print("\nЭто подсказки, а не приговор: скрипт считает форму и не видит смысла.")
    else:
        print("Отклонений не найдено. Смысл, дугу и строки из «Так не звучит» скрипт не проверяет.")


if __name__ == "__main__":
    main()
