"""A* search over a skill prerequisite graph to produce a minimum-hour learning plan."""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import joblib
import networkx as nx

from app.core.preprocessor import SKILL_TAXONOMY

DEFAULT_HOURS = 18.0

SKILL_HOURS: dict[str, float] = {
    "python": 40, "java": 40, "javascript": 30, "typescript": 16, "html": 8, "css": 10,
    "bash": 8, "sql": 16, "c++": 40, "c#": 30, "go": 30, "rust": 40, "scala": 30,
    "numpy": 16, "pandas": 18, "scikit-learn": 24, "matplotlib": 8, "statistics": 24,
    "data analysis": 20, "data visualization": 12, "machine learning": 24,
    "deep learning": 32, "pytorch": 24, "tensorflow": 24, "keras": 10, "nlp": 24,
    "computer vision": 24, "llm": 16, "prompt engineering": 8, "hugging face": 8,
    "mlops": 24, "docker": 30, "kubernetes": 32, "linux": 16, "git": 6, "ci/cd": 12,
    "jenkins": 10, "aws": 22, "azure": 22, "gcp": 22, "terraform": 20, "ansible": 14,
    "fastapi": 12, "flask": 10, "django": 20, "node.js": 18, "express": 10, "react": 24,
    "vue.js": 20, "angular": 24, "spring": 26, "rest api": 10, "graphql": 14,
    "microservices": 20, "postgresql": 14, "mysql": 12, "mongodb": 10, "redis": 8,
    "spark": 28, "airflow": 16, "kafka": 16, "data engineering": 24, "tableau": 12,
    "power bi": 12, "excel": 8, "cybersecurity": 30, "networking": 16,
}

PREREQUISITES: list[tuple[str, str]] = [
    ("python", "numpy"), ("numpy", "pandas"), ("pandas", "scikit-learn"),
    ("python", "matplotlib"), ("pandas", "data analysis"), ("sql", "data analysis"),
    ("statistics", "data analysis"), ("excel", "data analysis"),
    ("data analysis", "data visualization"), ("data analysis", "tableau"),
    ("data analysis", "power bi"), ("scikit-learn", "machine learning"),
    ("statistics", "machine learning"), ("machine learning", "deep learning"),
    ("deep learning", "pytorch"), ("deep learning", "tensorflow"), ("tensorflow", "keras"),
    ("deep learning", "computer vision"), ("machine learning", "nlp"),
    ("deep learning", "llm"), ("nlp", "llm"), ("llm", "prompt engineering"),
    ("pytorch", "hugging face"), ("machine learning", "mlops"), ("docker", "mlops"),
    ("python", "fastapi"), ("python", "flask"), ("python", "django"),
    ("git", "ci/cd"), ("ci/cd", "jenkins"), ("linux", "docker"), ("docker", "kubernetes"),
    ("linux", "ansible"), ("linux", "aws"), ("aws", "terraform"), ("linux", "networking"),
    ("networking", "cybersecurity"), ("linux", "cybersecurity"),
    ("html", "css"), ("javascript", "typescript"), ("css", "vue.js"),
    ("javascript", "react"), ("javascript", "angular"), ("javascript", "node.js"),
    ("node.js", "express"), ("express", "rest api"), ("rest api", "graphql"),
    ("rest api", "microservices"), ("docker", "microservices"), ("java", "spring"),
    ("spring", "microservices"), ("sql", "postgresql"), ("sql", "mysql"),
    ("python", "spark"), ("python", "airflow"), ("sql", "data engineering"),
    ("python", "data engineering"), ("data engineering", "spark"), ("kafka", "spark"),
    ("agile", "project management"), ("project management", "product management"),
    ("communication", "leadership"), ("accounting", "financial analysis"),
    ("excel", "financial analysis"), ("financial analysis", "budgeting & forecasting"),
    ("accounting", "risk & compliance"), ("communication", "sales"), ("sales", "crm"),
    ("communication", "recruiting"), ("recruiting", "employee relations"),
    ("ux design", "figma"), ("digital marketing", "seo"), ("testing", "selenium"),
]


@dataclass
class LearningStep:
    skill: str
    kind: Literal["required", "prerequisite"]
    prerequisites: list[str]
    hours: float
    cumulative_hours: float


@dataclass
class LearningPlan:
    steps: list[LearningStep] = field(default_factory=list)
    total_hours: float = 0.0
    states_explored: int = 0
    unreachable: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "steps": [
                {
                    "skill": step.skill,
                    "kind": step.kind,
                    "prerequisites": step.prerequisites,
                    "hours": step.hours,
                    "cumulative_hours": step.cumulative_hours,
                }
                for step in self.steps
            ],
            "total_hours": self.total_hours,
            "states_explored": self.states_explored,
            "unreachable": self.unreachable,
        }


def build_skill_graph() -> nx.DiGraph:
    """Directed prerequisite graph. Edge u -> v means u must be learned before v."""
    graph = nx.DiGraph()
    for skill in SKILL_TAXONOMY:
        graph.add_node(skill, hours=SKILL_HOURS.get(skill, DEFAULT_HOURS))
    graph.add_edges_from(PREREQUISITES)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Skill prerequisite graph must be acyclic")
    return graph


class SkillPathPlanner:
    """Finds the cheapest ordered list of skills that covers a job's missing skills.

    State: the frozenset of skills the candidate holds (including newly learned ones).
    Action: learn one skill whose prerequisites are all held; cost = that skill's hours.
    g(n): hours spent on the path so far.
    h(n): hours of every still-missing target skill plus every missing prerequisite
          of those targets. Each of these must be learned at least once at its own
          cost, so h never overestimates and A* returns a minimum-hour plan.
    """

    def __init__(self, graph: nx.DiGraph | None = None, max_expansions: int = 20000) -> None:
        self.graph = graph or build_skill_graph()
        self.max_expansions = max_expansions

    def plan(self, known_skills: set[str], target_skills: set[str]) -> LearningPlan:
        missing_targets = frozenset(target_skills - known_skills)
        unreachable = sorted(s for s in missing_targets if s not in self.graph)
        goals = frozenset(s for s in missing_targets if s in self.graph)
        if not goals:
            return LearningPlan(unreachable=unreachable)

        relevant = self._relevant_nodes(goals)
        start = frozenset(known_skills)
        counter = itertools.count()
        open_heap: list[tuple[float, float, int, frozenset, float, tuple]] = []
        h0 = self._heuristic(start, goals)
        heapq.heappush(open_heap, (h0, h0, next(counter), start, 0.0, ()))
        best_g: dict[frozenset, float] = {start: 0.0}
        expanded = 0

        while open_heap:
            f, h, _, state, g, path = heapq.heappop(open_heap)
            if goals <= state:
                return self._build_plan(path, g, expanded, unreachable, goals)
            if g > best_g.get(state, float("inf")):
                continue
            expanded += 1
            if expanded > self.max_expansions:
                break
            for skill in relevant:
                if skill in state or not self._prerequisites_met(skill, state):
                    continue
                hours = float(self.graph.nodes[skill]["hours"])
                new_state = state | {skill}
                new_g = g + hours
                if new_g < best_g.get(new_state, float("inf")):
                    best_g[new_state] = new_g
                    new_h = self._heuristic(new_state, goals)
                    heapq.heappush(
                        open_heap,
                        (new_g + new_h, new_h, next(counter), new_state, new_g, path + (skill,)),
                    )

        return LearningPlan(unreachable=unreachable, states_explored=expanded)

    def _heuristic(self, state: frozenset, goals: frozenset) -> float:
        remaining_goals = goals - state
        required = set(remaining_goals)
        for goal in remaining_goals:
            required |= nx.ancestors(self.graph, goal)
        required -= state
        return sum(float(self.graph.nodes[node]["hours"]) for node in required)

    def _prerequisites_met(self, skill: str, state: frozenset) -> bool:
        return all(pred in state for pred in self.graph.predecessors(skill))

    def _relevant_nodes(self, goals: frozenset) -> set[str]:
        relevant = set(goals)
        for goal in goals:
            relevant |= nx.ancestors(self.graph, goal)
        return relevant

    def _build_plan(
        self,
        path: tuple,
        total: float,
        expanded: int,
        unreachable: list[str],
        required_skills: frozenset[str],
    ) -> LearningPlan:
        steps: list[LearningStep] = []
        cumulative = 0.0
        for skill in path:
            hours = float(self.graph.nodes[skill]["hours"])
            cumulative += hours
            steps.append(
                LearningStep(
                    skill=skill,
                    kind="required" if skill in required_skills else "prerequisite",
                    prerequisites=sorted(self.graph.predecessors(skill)),
                    hours=hours,
                    cumulative_hours=round(cumulative, 1),
                )
            )
        return LearningPlan(
            steps=steps,
            total_hours=round(total, 1),
            states_explored=expanded,
            unreachable=unreachable,
        )


def save_skill_graph(graph: nx.DiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(graph, path)


def load_skill_graph(path: Path) -> nx.DiGraph:
    return joblib.load(path)
