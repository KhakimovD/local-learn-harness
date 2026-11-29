#!/usr/bin/env python3
"""
LearnHarness — локальный детерминированный движок обучения (state machine + DAG + spaced repetition).
Без внешних зависимостей, работает на стандартной библиотеке Python 3.10+.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

VALID_KINDS = {"concept", "fact", "skill"}
VALID_STATUSES = {"unknown", "probed", "fragile", "solid"}
VALID_STAGES = {"probe", "plan", "teach", "drill", "done"}
VALID_MODES = {"teach", "drill", "review"}
VALID_RESULTS = {"passed", "needs_work"}
VALID_ASSISTANCE = {"independent", "hinted", "guided"}
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SPACED_INTERVALS = [1, 3, 7, 14, 30]


def now_local() -> dt.datetime:
    return dt.datetime.now().astimezone()


def format_local_iso(when: dt.datetime | None = None) -> str:
    d = when or now_local()
    return d.replace(microsecond=0).isoformat()


def format_local_date(when: dt.datetime | None = None) -> str:
    d = when or now_local()
    return d.strftime("%Y-%m-%d")


def add_days(date_str: str, days: int) -> str:
    if not DATE_RE.match(date_str):
        raise ValueError(f"Некорректный формат даты (ожидается YYYY-MM-DD): {date_str}")
    base = dt.date.fromisoformat(date_str)
    return (base + dt.timedelta(days=days)).isoformat()


def assert_slug(slug: str | None, label: str = "ID") -> str:
    if not slug or not SLUG_RE.match(slug):
        raise ValueError(
            f'{label} должен состоять из строчных латинских букв, цифр и дефисов: "{slug}"'
        )
    return slug


def assert_confidence(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"confidence должен быть целым числом от 1 до 5, получено: {value}") from exc
    if n < 1 or n > 5:
        raise ValueError(f"confidence должен быть целым числом от 1 до 5, получено: {value}")
    return n


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def validate_dag(nodes: Any) -> list[str]:
    if not isinstance(nodes, list) or len(nodes) == 0:
        raise ValueError("Граф должен содержать хотя бы один узел.")

    by_id: dict[str, dict[str, Any]] = {}
    for raw in nodes:
        if not isinstance(raw, dict):
            raise ValueError("Каждый узел должен быть объектом.")
        nid = assert_slug(raw.get("id"), "node.id")
        if nid in by_id:
            raise ValueError(f"Дублирующийся node.id: {nid}")
        title = raw.get("title")
        if not title or not isinstance(title, str):
            raise ValueError(f'У узла "{nid}" отсутствует title.')
        kind = raw.get("kind", "concept")
        if kind not in VALID_KINDS:
            raise ValueError(f'Некорректный kind у "{nid}": {kind}')
        status = raw.get("status", "unknown")
        if status not in VALID_STATUSES:
            raise ValueError(f'Некорректный status у "{nid}": {status}')
        prereqs = raw.get("prereqs", [])
        if not isinstance(prereqs, list):
            raise ValueError(f'prereqs у "{nid}" должен быть массивом.')
        by_id[nid] = {**raw, "kind": kind, "status": status, "prereqs": prereqs}

    for node in by_id.values():
        nid = node["id"]
        for p in node["prereqs"]:
            if p not in by_id:
                raise ValueError(f'Узел "{nid}" ссылается на несуществующий пререквизит "{p}".')
            if p == nid:
                raise ValueError(f'Узел "{nid}" не может зависеть сам от себя.')

    color: dict[str, int] = {}  # 0=white, 1=gray, 2=black
    order: list[str] = []

    def dfs(nid: str, stack: list[str]) -> None:
        color[nid] = 1
        for p in by_id[nid]["prereqs"]:
            c = color.get(p, 0)
            if c == 1:
                cycle = " -> ".join(stack[stack.index(p) :] + [p])
                raise ValueError(f"Обнаружен цикл зависимостей в графе: {cycle}")
            if c == 0:
                dfs(p, stack + [p])
        color[nid] = 2
        order.append(nid)

    for nid in by_id:
        if color.get(nid, 0) == 0:
            dfs(nid, [nid])

    return order


class LearnHarness:
    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir).resolve() if root_dir else Path(__file__).resolve().parent
        self.topics_dir = self.root_dir / "topics"
        self.status_path = self.root_dir / "STATUS.md"

    def topic_dir(self, slug: str) -> Path:
        assert_slug(slug, "topic")
        return self.topics_dir / slug

    def ensure_topic_exists(self, slug: str) -> Path:
        tdir = self.topic_dir(slug)
        if not (tdir / "graph.json").exists() or not (tdir / "state.json").exists():
            raise ValueError(
                f'Тема "{slug}" не найдена. Создай её через: python harness.py init {slug} --title "..." --goal "..."'
            )
        return tdir

    def load_topic(self, slug: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        tdir = self.ensure_topic_exists(slug)
        graph = read_json(tdir / "graph.json")
        state = read_json(tdir / "state.json")
        return tdir, graph, state

    def save_topic(self, slug: str, graph: dict[str, Any], state: dict[str, Any], now_iso: str) -> None:
        tdir = self.topic_dir(slug)
        graph["updated_at"] = now_iso
        state["updated_at"] = now_iso
        write_json(tdir / "graph.json", graph)
        write_json(tdir / "state.json", state)

    def list_topics(self) -> list[str]:
        if not self.topics_dir.exists():
            return []
        return sorted(
            d.name
            for d in self.topics_dir.iterdir()
            if d.is_dir() and (d / "graph.json").exists()
        )

    def init_topic(
        self,
        slug: str,
        *,
        title: str,
        goal: str,
        sources: list[str] | None = None,
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        assert_slug(slug, "topic")
        if not title:
            raise ValueError("Не указан --title.")
        if not goal:
            raise ValueError("Не указана цель --goal.")
        tdir = self.topic_dir(slug)
        if (tdir / "graph.json").exists():
            raise ValueError(f'Тема "{slug}" уже существует.')

        now_iso = format_local_iso(when)
        src_list = list(sources or [])
        graph = {
            "schema_version": 1,
            "topic": slug,
            "title": title,
            "goal": goal,
            "sources": src_list,
            "created_at": now_iso,
            "updated_at": now_iso,
            "nodes": [],
        }
        state = {
            "topic": slug,
            "stage": "probe",
            "active_node": None,
            "probe_count": 0,
            "predicted": False,
            "paused_note": None,
            "updated_at": now_iso,
        }

        tdir.mkdir(parents=True, exist_ok=True)
        write_json(tdir / "graph.json", graph)
        write_json(tdir / "state.json", state)
        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "init",
                "topic": slug,
                "title": title,
                "goal": goal,
                "sources": src_list,
            },
        )
        (tdir / "notes.md").write_text(
            f"# {title}\n\n**Цель:** {goal}\n\n"
            "> Здесь собираются твои собственные проверенные формулировки, схемы и разборы ошибок.\n",
            encoding="utf-8",
        )
        self.render_status(format_local_date(when))
        return {"graph": graph, "state": state}

    def record_probe(
        self,
        slug: str,
        *,
        confidence: int,
        observed: str,
        gap: str | None = None,
        prompt: str | None = None,
        node_id: str | None = None,
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        tdir, graph, state = self.load_topic(slug)
        if state["stage"] not in {"probe", "plan"}:
            raise ValueError(
                f'Нельзя записывать probe на стадии "{state["stage"]}". '
                "Перейди в probe или используй record для проверок."
            )
        conf = assert_confidence(confidence)
        if not observed:
            raise ValueError("Укажи --observed (что показал ответ ученика).")

        now_iso = format_local_iso(when)
        state["probe_count"] = int(state.get("probe_count", 0)) + 1

        if node_id:
            for node in graph["nodes"]:
                if node["id"] == node_id:
                    if node["status"] == "unknown":
                        node["status"] = "probed"
                    node["confidence"] = conf
                    if gap and gap not in node["misconceptions"]:
                        node["misconceptions"].append(gap)
                    break

        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "probe",
                "node_id": node_id,
                "prompt": prompt,
                "confidence": conf,
                "observed": observed,
                "gap": gap,
            },
        )
        self.save_topic(slug, graph, state, now_iso)
        self.render_status(format_local_date(when))
        return {"probe_count": state["probe_count"], "stage": state["stage"]}

    def set_plan(
        self,
        slug: str,
        raw_nodes: list[dict[str, Any]],
        *,
        summary: str = "Граф знаний обновлён",
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        tdir, graph, state = self.load_topic(slug)
        if int(state.get("probe_count", 0)) < 1:
            raise ValueError(
                "Нельзя строить план без предварительной диагностики (probe_count = 0). "
                "Сначала проведи и запиши хотя бы один probe."
            )

        topo_order = validate_dag(raw_nodes)
        existing_by_id = {n["id"]: n for n in graph["nodes"]}
        raw_by_id = {n["id"]: n for n in raw_nodes}
        today_str = format_local_date(when)
        now_iso = format_local_iso(when)

        merged_nodes: list[dict[str, Any]] = []
        for nid in topo_order:
            incoming = raw_by_id[nid]
            prev = existing_by_id.get(nid)
            if prev:
                merged_nodes.append(
                    {
                        **prev,
                        "title": incoming["title"],
                        "kind": incoming.get("kind", prev.get("kind", "concept")),
                        "prereqs": list(incoming.get("prereqs", [])),
                        "description": incoming.get("description", prev.get("description", "")),
                    }
                )
            else:
                initial_status = incoming.get("status", "unknown")
                is_solid = initial_status == "solid"
                merged_nodes.append(
                    {
                        "id": incoming["id"],
                        "title": incoming["title"],
                        "kind": incoming.get("kind", "concept"),
                        "description": incoming.get("description", ""),
                        "prereqs": list(incoming.get("prereqs", [])),
                        "status": initial_status,
                        "confidence": incoming.get("confidence"),
                        "mastery_streak": 1 if is_solid else 0,
                        "interval_days": 3 if is_solid else 0,
                        "review_due": add_days(today_str, 3) if is_solid else None,
                        "last_checked": now_iso if is_solid else None,
                        "misconceptions": list(incoming.get("misconceptions", [])),
                        "evidence": list(incoming.get("evidence", [])),
                    }
                )

        prev_stage = state["stage"]
        graph["nodes"] = merged_nodes
        state["stage"] = "plan"
        if state.get("active_node") and not any(n["id"] == state["active_node"] for n in merged_nodes):
            state["active_node"] = None
            state["predicted"] = False

        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "plan",
                "from_stage": prev_stage,
                "node_count": len(merged_nodes),
                "node_ids": [n["id"] for n in merged_nodes],
                "summary": summary,
            },
        )
        self.save_topic(slug, graph, state, now_iso)
        self.render_status(today_str)
        return {"topo_order": topo_order, "node_count": len(merged_nodes)}

    def get_node_readiness(self, graph: dict[str, Any], today_str: str) -> dict[str, Any]:
        by_id = {n["id"]: n for n in graph["nodes"]}
        due_reviews: list[dict[str, Any]] = []
        ready_to_learn: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        solid: list[dict[str, Any]] = []

        for node in graph["nodes"]:
            if node.get("review_due") and node["review_due"] <= today_str:
                due_reviews.append(node)
            if node["status"] == "solid":
                solid.append(node)
                continue
            missing = [p for p in node["prereqs"] if by_id.get(p, {}).get("status") != "solid"]
            if not missing:
                ready_to_learn.append(node)
            else:
                blocked.append({"node": node, "missing_prereqs": missing})

        return {
            "due_reviews": due_reviews,
            "ready_to_learn": ready_to_learn,
            "blocked": blocked,
            "solid": solid,
        }

    def start_node(
        self,
        slug: str,
        node_id: str,
        *,
        stage: str = "teach",
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        tdir, graph, state = self.load_topic(slug)
        if stage not in {"teach", "drill"}:
            raise ValueError(f"start-node поддерживает только стадии teach или drill, получено: {stage}")
        if not graph["nodes"]:
            raise ValueError("В теме ещё нет графа знаний. Сначала выполни диагностику (probe) и построй план (plan).")

        by_id = {n["id"]: n for n in graph["nodes"]}
        if node_id not in by_id:
            raise ValueError(f'Узел "{node_id}" не найден в теме "{slug}".')
        node = by_id[node_id]

        if stage == "teach":
            unmet = [p for p in node["prereqs"] if by_id.get(p, {}).get("status") != "solid"]
            if unmet:
                raise ValueError(
                    f'Нельзя перейти к изучению "{node_id}": не закрыты пререквизиты ({", ".join(unmet)}). '
                    "Сначала доведи их до solid."
                )

        now_iso = format_local_iso(when)
        prev_stage = state["stage"]
        state["stage"] = stage
        state["active_node"] = node_id
        state["predicted"] = False
        state["paused_note"] = None

        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "stage",
                "from": prev_stage,
                "to": stage,
                "active_node": node_id,
            },
        )
        self.save_topic(slug, graph, state, now_iso)
        self.render_status(format_local_date(when))
        return {"stage": stage, "active_node": node_id, "node": node}

    def record_prediction(
        self,
        slug: str,
        *,
        confidence: int,
        summary: str,
        matched: bool | None = None,
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        tdir, graph, state = self.load_topic(slug)
        if state["stage"] != "teach" or not state.get("active_node"):
            raise ValueError("Команда predict используется на стадии teach при выбранном active_node (сначала start-node).")
        conf = assert_confidence(confidence)
        if not summary:
            raise ValueError("Укажи --summary (кратко суть прогноза/попытки ученика).")

        now_iso = format_local_iso(when)
        state["predicted"] = True
        for node in graph["nodes"]:
            if node["id"] == state["active_node"]:
                node["confidence"] = conf
                if node["status"] == "unknown":
                    node["status"] = "probed"
                break

        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "predict",
                "node_id": state["active_node"],
                "confidence": conf,
                "summary": summary,
                "matched": matched,
            },
        )
        self.save_topic(slug, graph, state, now_iso)
        return {"active_node": state["active_node"], "predicted": True}

    def record_check(
        self,
        slug: str,
        *,
        node_id: str | None,
        mode: str,
        result: str,
        assistance: str,
        confidence: int,
        evidence: str,
        misconception: str | None = None,
        date_str: str | None = None,
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        tdir, graph, state = self.load_topic(slug)
        if mode not in VALID_MODES:
            raise ValueError(f"Некорректный --mode: {mode}")
        if result not in VALID_RESULTS:
            raise ValueError(f"Некорректный --result: {result}")
        if assistance not in VALID_ASSISTANCE:
            raise ValueError(f"Некорректный --assistance: {assistance}")
        conf = assert_confidence(confidence)
        if not evidence:
            raise ValueError("Укажи --evidence (наблюдаемое доказательство: ответ, тест, файл).")

        target_id = node_id or state.get("active_node")
        if not target_id:
            raise ValueError("Не указан --node и нет active_node.")

        node = next((n for n in graph["nodes"] if n["id"] == target_id), None)
        if node is None:
            raise ValueError(f'Узел "{target_id}" не найден в теме "{slug}".')

        # Главный инвариант LearnHarness: в режиме teach нельзя засчитывать шаг без предварительного predict
        if mode == "teach":
            if state["stage"] != "teach" or state.get("active_node") != target_id:
                raise ValueError(
                    f'Для записи mode=teach узел "{target_id}" должен быть активен на стадии teach '
                    f'(сейчас stage={state["stage"]}, active_node={state.get("active_node")}).'
                )
            if not state.get("predicted"):
                raise ValueError(
                    f'Нарушение prediction-first: нельзя записать teach-проверку для "{target_id}" '
                    f"до фиксации прогноза/попытки ученика (python harness.py predict {slug} ...)."
                )

        today_str = date_str or format_local_date(when)
        now_iso = format_local_iso(when)

        if result == "passed" and assistance == "independent":
            node["mastery_streak"] = int(node.get("mastery_streak", 0)) + 1
            idx = min(node["mastery_streak"] - 1, len(SPACED_INTERVALS) - 1)
            next_interval = SPACED_INTERVALS[idx]
            # Калибровка уверенности: если ответ верный, но неуверенный (1-2), ограничиваем интервал 2 днями
            if conf <= 2:
                next_interval = min(next_interval, 2)
            next_status = "solid"
        else:
            node["mastery_streak"] = 0
            next_interval = 1
            next_status = "fragile"

        node["status"] = next_status
        node["confidence"] = conf
        node["interval_days"] = next_interval
        node["review_due"] = add_days(today_str, next_interval)
        node["last_checked"] = now_iso
        if evidence not in node["evidence"]:
            node["evidence"].append(evidence)
        if misconception and misconception not in node["misconceptions"]:
            node["misconceptions"].append(misconception)

        state["predicted"] = False
        state["paused_note"] = None

        readiness = self.get_node_readiness(graph, today_str)
        if not readiness["ready_to_learn"] and not readiness["blocked"] and not readiness["due_reviews"]:
            state["stage"] = "done"
            state["active_node"] = None

        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "check",
                "node_id": target_id,
                "mode": mode,
                "result": result,
                "assistance": assistance,
                "confidence": conf,
                "evidence": evidence,
                "misconception": misconception,
                "next_status": next_status,
                "interval_days": next_interval,
                "review_due": node["review_due"],
            },
        )
        self.save_topic(slug, graph, state, now_iso)
        self.render_status(today_str)

        return {
            "node_id": target_id,
            "status": next_status,
            "mastery_streak": node["mastery_streak"],
            "interval_days": next_interval,
            "review_due": node["review_due"],
            "stage": state["stage"],
        }

    def pause_topic(
        self,
        slug: str,
        *,
        note: str,
        minutes: int | None = None,
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        tdir, graph, state = self.load_topic(slug)
        if not note:
            raise ValueError("Укажи --note (на чём остановились и что делать дальше).")
        now_iso = format_local_iso(when)
        state["paused_note"] = note

        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "pause",
                "stage": state["stage"],
                "active_node": state.get("active_node"),
                "minutes": int(minutes) if minutes is not None else None,
                "note": note,
            },
        )
        self.save_topic(slug, graph, state, now_iso)
        self.render_status(format_local_date(when))
        return {
            "topic": slug,
            "stage": state["stage"],
            "active_node": state.get("active_node"),
            "paused_note": note,
        }

    def set_stage(
        self,
        slug: str,
        stage: str,
        *,
        reason: str | None = None,
        when: dt.datetime | None = None,
    ) -> dict[str, Any]:
        tdir, graph, state = self.load_topic(slug)
        if stage not in VALID_STAGES:
            raise ValueError(f"Некорректная стадия: {stage}")
        if stage == "plan" and int(state.get("probe_count", 0)) < 1:
            raise ValueError("Нельзя перейти в plan до проведения хотя бы одного probe.")
        if stage in {"teach", "drill"} and not graph["nodes"]:
            raise ValueError(f"Нельзя перейти в {stage}: граф знаний пуст.")

        now_iso = format_local_iso(when)
        prev = state["stage"]
        state["stage"] = stage
        if stage in {"probe", "plan", "done"}:
            state["active_node"] = None
            state["predicted"] = False

        append_jsonl(
            tdir / "log.jsonl",
            {
                "at": now_iso,
                "type": "stage",
                "from": prev,
                "to": stage,
                "reason": reason,
            },
        )
        self.save_topic(slug, graph, state, now_iso)
        self.render_status(format_local_date(when))
        return {"from": prev, "to": stage}

    def get_today_summary(self, date_str: str | None = None) -> dict[str, Any]:
        today_str = date_str or format_local_date()
        topics: list[dict[str, Any]] = []
        all_due: list[dict[str, Any]] = []

        for slug in self.list_topics():
            _, graph, state = self.load_topic(slug)
            readiness = self.get_node_readiness(graph, today_str)
            for n in readiness["due_reviews"]:
                all_due.append(
                    {
                        "topic": slug,
                        "topic_title": graph["title"],
                        "node_id": n["id"],
                        "node_title": n["title"],
                        "status": n["status"],
                        "review_due": n["review_due"],
                    }
                )
            topics.append(
                {
                    "slug": slug,
                    "title": graph["title"],
                    "goal": graph["goal"],
                    "stage": state["stage"],
                    "active_node": state.get("active_node"),
                    "predicted": state.get("predicted", False),
                    "paused_note": state.get("paused_note"),
                    "total_nodes": len(graph["nodes"]),
                    "solid_nodes": len(readiness["solid"]),
                    "due_count": len(readiness["due_reviews"]),
                    "ready_nodes": [
                        {"id": n["id"], "title": n["title"], "status": n["status"]}
                        for n in readiness["ready_to_learn"]
                    ],
                    "blocked_count": len(readiness["blocked"]),
                    "updated_at": state.get("updated_at", ""),
                }
            )

        all_due.sort(key=lambda r: r["review_due"])
        topics.sort(key=lambda t: t["updated_at"], reverse=True)
        return {"date": today_str, "due_reviews": all_due, "topics": topics}

    def render_status(self, date_str: str | None = None) -> dict[str, Any]:
        summary = self.get_today_summary(date_str)
        lines = [
            "# STATUS — Учебный тренажёр",
            "",
            f"> Автогенерируемая сводка на **{summary['date']}**. Обновляется автоматически командами `python harness.py`.",
            "",
            "## Повторения на сегодня",
        ]
        if not summary["due_reviews"]:
            lines.append("Просроченных и сегодняшних повторений нет.")
        else:
            lines.append("| Тема | Узел | Статус | Срок |")
            lines.append("| --- | --- | --- | --- |")
            for r in summary["due_reviews"]:
                lines.append(
                    f"| `{r['topic']}` | `{r['node_id']}` — {r['node_title']} | `{r['status']}` | {r['review_due']} |"
                )

        lines.extend(["", "## Активные темы"])
        if not summary["topics"]:
            lines.append(
                "Тем пока нет. Напиши в чате: **«Новая тема: <название>»** (или положи материалы в `sources/` и укажи их)."
            )
        else:
            lines.append("| Тема | Стадия | Активный узел | Прогресс (`solid`) | К повтору | Заметка паузы |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for t in summary["topics"]:
                active = f"`{t['active_node']}`" if t["active_node"] else "—"
                progress = f"{t['solid_nodes']}/{t['total_nodes']}" if t["total_nodes"] > 0 else "нет графа"
                note = t["paused_note"].replace("|", "\\|") if t["paused_note"] else "—"
                lines.append(
                    f"| [{t['title']}](topics/{t['slug']}/notes.md) (`{t['slug']}`) | `{t['stage']}` | {active} | {progress} | {t['due_count']} | {note} |"
                )
        lines.append("")
        self.status_path.write_text("\n".join(lines), encoding="utf-8")
        return summary

    def validate_all(self) -> list[dict[str, Any]]:
        report: list[dict[str, Any]] = []
        for slug in self.list_topics():
            tdir, graph, state = self.load_topic(slug)
            if state["stage"] not in VALID_STAGES:
                raise ValueError(f'Тема "{slug}": некорректная стадия "{state["stage"]}".')
            if graph["nodes"]:
                validate_dag(graph["nodes"])
            log_path = tdir / "log.jsonl"
            if log_path.exists():
                for idx, line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f'Тема "{slug}": битая строка {idx} в log.jsonl ({exc})') from exc
            report.append({"slug": slug, "stage": state["stage"], "nodes": len(graph["nodes"])})
        return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness.py",
        description="LearnHarness CLI — локальный тренажёр с конечным автоматом и графом знаний",
    )
    parser.add_argument("--root", help="Корневая папка проекта (по умолчанию рядом с harness.py)")
    sub = parser.add_subparsers(dest="cmd")

    for name in ("today", "status"):
        p = sub.add_parser(name, help="Показать повторения, активные темы и обновить STATUS.md")
        p.add_argument("--date", help="Дата в формате YYYY-MM-DD")
        p.add_argument("--json", action="store_true", help="Вывод в JSON")

    p_init = sub.add_parser("init", help="Создать новую тему и начать со стадии probe")
    p_init.add_argument("slug")
    p_init.add_argument("--title", required=True)
    p_init.add_argument("--goal", required=True)
    p_init.add_argument("--source", action="append", default=[])

    p_probe = sub.add_parser("probe", help="Зафиксировать результат диагностического вопроса")
    p_probe.add_argument("slug")
    p_probe.add_argument("--confidence", required=True, type=int)
    p_probe.add_argument("--observed", required=True)
    p_probe.add_argument("--gap")
    p_probe.add_argument("--prompt")
    p_probe.add_argument("--node")

    p_plan = sub.add_parser("plan", help="Загрузить и провалидировать DAG понятий")
    p_plan.add_argument("slug")
    p_plan.add_argument("--file", help="Путь к UTF-8 JSON-файлу со списком узлов")
    p_plan.add_argument("--stdin", action="store_true", help="Читать JSON из stdin")
    p_plan.add_argument("--summary", default="Граф знаний обновлён")

    p_start = sub.add_parser("start-node", help="Выбрать активный узел и перейти на teach или drill")
    p_start.add_argument("slug")
    p_start.add_argument("node_id")
    p_start.add_argument("--stage", default="teach", choices=["teach", "drill"])

    p_pred = sub.add_parser("predict", help="Зафиксировать прогноз ученика перед объяснением")
    p_pred.add_argument("slug")
    p_pred.add_argument("--confidence", required=True, type=int)
    p_pred.add_argument("--summary", required=True)
    p_pred.add_argument("--matched", choices=["true", "false"])

    p_rec = sub.add_parser("record", help="Записать проверку и рассчитать дату повторения")
    p_rec.add_argument("slug")
    p_rec.add_argument("--node")
    p_rec.add_argument("--mode", required=True, choices=sorted(VALID_MODES))
    p_rec.add_argument("--result", required=True, choices=sorted(VALID_RESULTS))
    p_rec.add_argument("--assistance", required=True, choices=sorted(VALID_ASSISTANCE))
    p_rec.add_argument("--confidence", required=True, type=int)
    p_rec.add_argument("--evidence", required=True)
    p_rec.add_argument("--misconception")
    p_rec.add_argument("--date")

    p_pause = sub.add_parser("pause", help="Сохранить точку паузы")
    p_pause.add_argument("slug")
    p_pause.add_argument("--note", required=True)
    p_pause.add_argument("--minutes", type=int)

    p_stage = sub.add_parser("stage", help="Явно сменить стадию темы")
    p_stage.add_argument("slug")
    p_stage.add_argument("target_stage", choices=sorted(VALID_STAGES))
    p_stage.add_argument("--reason")

    p_show = sub.add_parser("show", help="Показать подробное состояние темы и графа")
    p_show.add_argument("slug")
    p_show.add_argument("--date")
    p_show.add_argument("--json", action="store_true")

    sub.add_parser("validate", help="Проверить целостность всех тем, DAG и журналов")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 0

    harness = LearnHarness(args.root)

    if args.cmd in {"today", "status"}:
        summary = harness.render_status(args.date)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        print(f"=== LearnHarness ({summary['date']}) ===")
        print(f"\nПовторений на сегодня: {len(summary['due_reviews'])}")
        for r in summary["due_reviews"]:
            print(f"  - [{r['topic']}] {r['node_id']} ({r['node_title']}) | {r['status']} | срок: {r['review_due']}")
        print(f"\nТемы ({len(summary['topics'])}):")
        if not summary["topics"]:
            print("  (пока нет тем)")
        for t in summary["topics"]:
            next_ready = f"следующий готовый: {t['ready_nodes'][0]['id']}" if t["ready_nodes"] else "нет готовых"
            print(
                f"  - {t['slug']} ({t['title']}) | stage={t['stage']} | active={t['active_node'] or '-'} "
                f"| solid={t['solid_nodes']}/{t['total_nodes']} | {next_ready}"
            )
            if t["paused_note"]:
                print(f"    пауза: {t['paused_note']}")
        return 0

    if args.cmd == "init":
        res = harness.init_topic(args.slug, title=args.title, goal=args.goal, sources=args.source)
        print(f'Создана тема "{args.slug}" (stage={res["state"]["stage"]}). Следующий шаг: диагностика (probe).')
        return 0

    if args.cmd == "probe":
        res = harness.record_probe(
            args.slug,
            confidence=args.confidence,
            observed=args.observed,
            gap=args.gap,
            prompt=args.prompt,
            node_id=args.node,
        )
        print(f'Записан probe #{res["probe_count"]} для "{args.slug}" (stage={res["stage"]}).')
        return 0

    if args.cmd == "plan":
        if args.file:
            raw_text = Path(args.file).read_text(encoding="utf-8")
        elif args.stdin:
            raw_text = sys.stdin.read()
        else:
            raise ValueError("Укажи --file <nodes.json> или --stdin.")
        parsed = json.loads(raw_text)
        nodes = parsed if isinstance(parsed, list) else parsed.get("nodes")
        res = harness.set_plan(args.slug, nodes, summary=args.summary)
        print(f'План сохранён для "{args.slug}": {res["node_count"]} узлов. Порядок: {" -> ".join(res["topo_order"])}')
        return 0

    if args.cmd == "start-node":
        res = harness.start_node(args.slug, args.node_id, stage=args.stage)
        print(f'Тема "{args.slug}": stage={res["stage"]}, active_node={res["active_node"]} ({res["node"]["title"]}).')
        return 0

    if args.cmd == "predict":
        matched = None if args.matched is None else (args.matched == "true")
        res = harness.record_prediction(
            args.slug,
            confidence=args.confidence,
            summary=args.summary,
            matched=matched,
        )
        print(f'Прогноз зафиксирован для "{args.slug}" / "{res["active_node"]}". Теперь доступна запись teach-проверки.')
        return 0

    if args.cmd == "record":
        res = harness.record_check(
            args.slug,
            node_id=args.node,
            mode=args.mode,
            result=args.result,
            assistance=args.assistance,
            confidence=args.confidence,
            evidence=args.evidence,
            misconception=args.misconception,
            date_str=args.date,
        )
        print(
            f'Проверка записана: {args.slug}/{res["node_id"]} -> status={res["status"]}, '
            f'streak={res["mastery_streak"]}, повтор={res["review_due"]} (+{res["interval_days"]} дн.)'
        )
        return 0

    if args.cmd == "pause":
        res = harness.pause_topic(args.slug, note=args.note, minutes=args.minutes)
        print(f'Пауза сохранена для "{res["topic"]}" (stage={res["stage"]}, active={res["active_node"] or "-"}).')
        return 0

    if args.cmd == "stage":
        res = harness.set_stage(args.slug, args.target_stage, reason=args.reason)
        print(f'Стадия "{args.slug}": {res["from"]} -> {res["to"]}')
        return 0

    if args.cmd == "show":
        date_str = args.date or format_local_date()
        _, graph, state = harness.load_topic(args.slug)
        readiness = harness.get_node_readiness(graph, date_str)
        if args.json:
            print(json.dumps({"graph": graph, "state": state, "readiness": readiness}, ensure_ascii=False, indent=2))
            return 0
        print(f"=== {graph['title']} ({args.slug}) ===")
        print(f"Цель: {graph['goal']}")
        print(
            f"Стадия: {state['stage']} | Активный узел: {state.get('active_node') or '-'} | Прогноз: {state.get('predicted')}"
        )
        if graph["sources"]:
            print(f"Источники: {', '.join(graph['sources'])}")
        if state.get("paused_note"):
            print(f"Пауза: {state['paused_note']}")
        print(f"\nУзлы ({len(graph['nodes'])}):")
        for n in graph["nodes"]:
            prereqs = f" <- [{', '.join(n['prereqs'])}]" if n["prereqs"] else ""
            due = f" | повтор: {n['review_due']}" if n.get("review_due") else ""
            conf = f" | увер.: {n['confidence']}/5" if n.get("confidence") is not None else ""
            print(f"  - {n['id']} ({n['kind']}) [{n['status']}]{conf}{due}{prereqs} — {n['title']}")
            if n.get("misconceptions"):
                print(f"      пробелы: {'; '.join(n['misconceptions'])}")
        if readiness["due_reviews"]:
            print(f"\nК повторению сегодня: {', '.join(n['id'] for n in readiness['due_reviews'])}")
        if readiness["ready_to_learn"]:
            print(f"Готовы к изучению: {', '.join(n['id'] for n in readiness['ready_to_learn'])}")
        return 0

    if args.cmd == "validate":
        report = harness.validate_all()
        print(f"OK: проверено тем — {len(report)}.")
        for r in report:
            print(f"  - {r['slug']}: stage={r['stage']}, nodes={r['nodes']}")
        return 0

    raise ValueError(f'Неизвестная команда: "{args.cmd}"')


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(1)
