import tempfile
import unittest
from pathlib import Path

from harness import LearnHarness, add_days, validate_dag


class TestLearnHarness(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.harness = LearnHarness(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_validate_dag_rejects_cycles_and_missing_prereqs(self) -> None:
        with self.assertRaisesRegex(ValueError, "цикл"):
            validate_dag(
                [
                    {"id": "a", "title": "A", "prereqs": ["b"]},
                    {"id": "b", "title": "B", "prereqs": ["a"]},
                ]
            )

        with self.assertRaisesRegex(ValueError, "несуществующий пререквизит"):
            validate_dag([{"id": "a", "title": "A", "prereqs": ["missing"]}])

        order = validate_dag(
            [
                {"id": "c", "title": "C", "prereqs": ["b"]},
                {"id": "a", "title": "A", "prereqs": []},
                {"id": "b", "title": "B", "prereqs": ["a"]},
            ]
        )
        self.assertEqual(order, ["a", "b", "c"])

    def test_state_machine_invariants(self) -> None:
        self.harness.init_topic("test-topic", title="Тестовая тема", goal="Освоить цикл")

        with self.assertRaisesRegex(ValueError, "без предварительной диагностики"):
            self.harness.set_plan("test-topic", [{"id": "n1", "title": "Узел 1", "prereqs": []}])

        self.harness.record_probe(
            "test-topic",
            confidence=2,
            observed="Базовое представление есть, деталей нет",
            gap="Путает роли модели и обвязки",
        )

        self.harness.set_plan(
            "test-topic",
            [
                {"id": "n1", "title": "Узел 1", "kind": "concept", "prereqs": []},
                {"id": "n2", "title": "Узел 2", "kind": "skill", "prereqs": ["n1"]},
            ],
        )

        with self.assertRaisesRegex(ValueError, "не закрыты пререквизиты"):
            self.harness.start_node("test-topic", "n2", stage="teach")

        self.harness.start_node("test-topic", "n1", stage="teach")

        with self.assertRaisesRegex(ValueError, "prediction-first"):
            self.harness.record_check(
                "test-topic",
                node_id="n1",
                mode="teach",
                result="passed",
                assistance="independent",
                confidence=4,
                evidence="Верно объяснил своими словами",
                date_str="2026-11-29",
            )

        self.harness.record_prediction(
            "test-topic",
            confidence=3,
            summary="Предположил, что запрет проверяет обвязка до вызова инструмента",
            matched=True,
        )

        hinted = self.harness.record_check(
            "test-topic",
            node_id="n1",
            mode="teach",
            result="passed",
            assistance="hinted",
            confidence=3,
            evidence="Справился с наводящим вопросом",
            date_str="2026-11-29",
        )
        self.assertEqual(hinted["status"], "fragile")
        self.assertEqual(hinted["review_due"], "2026-11-30")

        independent = self.harness.record_check(
            "test-topic",
            node_id="n1",
            mode="drill",
            result="passed",
            assistance="independent",
            confidence=4,
            evidence="Самостоятельно разобрал новый сценарий",
            date_str="2026-11-30",
        )
        self.assertEqual(independent["status"], "solid")
        self.assertEqual(independent["mastery_streak"], 1)
        self.assertEqual(independent["review_due"], "2026-12-01")

        started_n2 = self.harness.start_node("test-topic", "n2", stage="teach")
        self.assertEqual(started_n2["active_node"], "n2")

    def test_spaced_repetition_confidence_and_pause(self) -> None:
        self.harness.init_topic("sr-topic", title="Интервалы", goal="Проверка повторений")
        self.harness.record_probe("sr-topic", confidence=3, observed="Знаком частично")
        self.harness.set_plan("sr-topic", [{"id": "k1", "title": "Ключевая идея", "prereqs": []}])

        r1 = self.harness.record_check(
            "sr-topic",
            node_id="k1",
            mode="drill",
            result="passed",
            assistance="independent",
            confidence=5,
            evidence="Точно воспроизвёл",
            date_str="2026-11-01",
        )
        self.assertEqual(r1["review_due"], "2026-11-02")

        r2 = self.harness.record_check(
            "sr-topic",
            node_id="k1",
            mode="review",
            result="passed",
            assistance="independent",
            confidence=4,
            evidence="Перенёс на новый кейс",
            date_str="2026-11-02",
        )
        self.assertEqual(r2["review_due"], "2026-11-05")

        r3 = self.harness.record_check(
            "sr-topic",
            node_id="k1",
            mode="review",
            result="passed",
            assistance="independent",
            confidence=2,
            evidence="Угадал, но сомневался",
            date_str="2026-11-05",
        )
        self.assertEqual(r3["interval_days"], 2)
        self.assertEqual(r3["review_due"], "2026-11-07")

        summary = self.harness.get_today_summary("2026-11-07")
        self.assertEqual(len(summary["due_reviews"]), 1)
        self.assertEqual(summary["due_reviews"][0]["node_id"], "k1")

        self.harness.pause_topic("sr-topic", note="Вернуться к разбору примера", minutes=15)
        status_md = (self.root / "STATUS.md").read_text(encoding="utf-8")
        self.assertIn("Вернуться к разбору примера", status_md)
        self.assertEqual(len(self.harness.validate_all()), 1)

    def test_add_days_month_and_year_boundaries(self) -> None:
        self.assertEqual(add_days("2026-11-29", 3), "2026-12-02")
        self.assertEqual(add_days("2026-12-30", 5), "2027-01-04")


if __name__ == "__main__":
    unittest.main()
