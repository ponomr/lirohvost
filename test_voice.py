import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import analyze_corpus as corpus


class VoiceTests(unittest.TestCase):
    def test_separator_precedence(self):
        self.assertEqual(corpus.split_samples(" A\n\nB\n---\n C\n===\n "), ["A\n\nB", "C"])

    def test_fallbacks(self):
        self.assertEqual(corpus.split_samples(" A\nB\n\n C "), ["A\nB", "C"])
        self.assertEqual(corpus.split_samples(" A\n B \n "), ["A", "B"])
        self.assertEqual(corpus.split_samples("  \n---\n\t"), [])

    def test_openers(self):
        self.assertEqual(corpus.sentence_openers(["... Cat runs! Cat sleeps.", "??", "Bird"]),
                         ([("cat", 2)], 3))

    def test_report(self):
        result = subprocess.run(
            [sys.executable, "scripts/analyze_corpus.py", "-"],
            input="The Blue bird flies! " * 3, text=True, capture_output=True, check=True,
        )
        self.assertIn("blue×3, bird×3, flies×3", result.stdout)
        self.assertNotIn("the×3", result.stdout)
        self.assertIn("«blue bird flies» — 3", result.stdout)
        self.assertNotIn("«bird flies» —", result.stdout)

    def test_export_to_samples(self):
        messages = [
            {"type": "message", "from": "A", "text": ["a", {"text": "bc"}]},
            {"type": "message", "from": "A", "text": "abc", "forwarded_from": "B"},
            {"type": "message", "from": "A", "text": "https://example.org"},
            {"type": "message", "from": "A", "text": "def"},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps({"messages": messages}), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "scripts/extract_telegram.py", str(path),
                 "--from", "A", "--min-len", "3"],
                text=True, capture_output=True, check=True,
            )
        self.assertEqual(result.stdout, "abc\n---\ndef\n")
        self.assertEqual(corpus.split_samples(result.stdout), ["abc", "def"])

    def test_filler_share_of_samples(self):
        # Счёт вхождений не говорит, как часто слово встречается в текстах:
        # три «ну» в двух образцах из четырёх — это половина текстов, а не «везде».
        result = subprocess.run(
            [sys.executable, "scripts/analyze_corpus.py", "-"],
            input="Ну привет.\n---\nНу, ну пока.\n---\nДа.\n---\nНет.",
            text=True, capture_output=True, check=True,
        )
        self.assertIn("`ну` — 3 раз, в 2 из 4 образцов (50%)", result.stdout)
        self.assertNotIn("Обязательные вводные", result.stdout)

    def run_report(self, text):
        return subprocess.run(
            [sys.executable, "scripts/analyze_corpus.py", "-"],
            input=text, text=True, capture_output=True, check=True,
        ).stdout

    def test_confidence_by_words(self):
        # Пять твитов и пять лонгридов — разная надёжность: считаем слова, а не образцы.
        self.assertEqual(corpus.confidence_tier(120, 9), "низкая")
        self.assertEqual(corpus.confidence_tier(800, 3), "средняя")
        self.assertEqual(corpus.confidence_tier(2500, 4), "средняя")
        self.assertEqual(corpus.confidence_tier(2500, 5), "высокая")
        report = self.run_report("Раз два три.\n---\nЧетыре пять.")
        self.assertIn("**Слов всего:** 5", report)
        self.assertIn("**Надёжность:** низкая", report)

    def test_comparable_numbers(self):
        # 10 слов, 2 тире и 1 восклицание → 200 и 100 на 1000 слов.
        report = self.run_report("Я иду — мы идём — вы стоите! Я рад очень сильно.")
        self.assertIn("тире 200", report)
        self.assertIn("восклицания 100", report)
        self.assertIn("я 2, мы 1, вы 1", report)

    def test_single_sentence_paragraphs(self):
        samples = ["Один.\n\nДва. Три.", "Четыре."]
        self.assertEqual(corpus.single_sentence_paragraphs(samples), (2, 3))

    def check(self, draft, corpus_text, *extra):
        with tempfile.TemporaryDirectory() as folder:
            d, c = Path(folder) / "draft.txt", Path(folder) / "corpus.txt"
            d.write_text(draft, encoding="utf-8")
            c.write_text(corpus_text, encoding="utf-8")
            return subprocess.run(
                [sys.executable, "scripts/check_draft.py", str(d), "--corpus", str(c), *extra],
                text=True, capture_output=True, check=True,
            ).stdout

    CORPUS = "\n---\n".join(
        f"Сегодня чинил кран номер {i}, и он опять победил. Завтра попробую ещё раз, но без видео."
        for i in range(6)
    )

    def test_check_flags_what_author_never_does(self):
        out = self.check(
            "Ну, это не просто кран, а вызов! Короче, ну и ну, ну что тут скажешь 🙂", self.CORPUS)
        self.assertIn("`ну`", out)                 # слова нет в корпусе
        self.assertIn("связочная антитеза", out)   # запрет без исключений
        self.assertIn("восклицания", out)          # автор не ставит
        self.assertIn("🙂", out)                    # маркера нет в корпусе
        self.assertIn("Концовка", out)             # так автор не заканчивает

    def test_check_passes_text_like_the_author(self):
        out = self.check(
            "Сегодня чинил кран номер семь, и он опять победил. Завтра попробую ещё раз, но без видео.",
            self.CORPUS)
        self.assertIn("Отклонений не найдено", out)

    def test_check_flags_length(self):
        out = self.check(" ".join(["Сегодня чинил кран, и он опять победил."] * 40), self.CORPUS)
        self.assertIn("Длина", out)

    def test_check_reads_profile(self):
        profile = {"version": 2, "corpus": [
            {"text": t, "channel": "Блог", "kind": "own"} for t in self.CORPUS.split("\n---\n")
        ] + [{"text": "Wow!!! Amazing!!!", "channel": "Блог", "kind": "admired"}]}
        with tempfile.TemporaryDirectory() as folder:
            d, p = Path(folder) / "draft.txt", Path(folder) / "voice-profile.json"
            d.write_text("Кран победил! Опять!", encoding="utf-8")
            p.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")
            out = subprocess.run(
                [sys.executable, "scripts/check_draft.py", str(d), "--profile", str(p),
                 "--channel", "Блог"],
                text=True, capture_output=True, check=True,
            ).stdout
        self.assertIn("восклицания", out)  # чужой текст-ориентир в норму не входит
