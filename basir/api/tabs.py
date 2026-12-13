"""The Console's tabs: one registry that the sidebar, the routes and the "coming later" pages read.

Adding a feature = a router module with its page at `/<key>`, a template, and one `Tab` here.
A tab with a `phase` is not built yet: the sidebar greys it out and `/<key>` explains what it will do.
"""

from __future__ import annotations

from dataclasses import dataclass

GROUPS = ("Operate", "Observe", "Coming later")


@dataclass(frozen=True)
class Tab:
    key: str
    title: str
    icon: str  # one character, shown in the sidebar
    group: str
    summary: str = ""
    phase: int | None = None  # set while the feature is planned but not built

    @property
    def path(self) -> str:
        return f"/{self.key}"

    @property
    def enabled(self) -> bool:
        return self.phase is None


TABS = (
    Tab("live", "Live", "◉", "Operate", "Colour and depth from a phone, side by side"),
    Tab("map", "3D map", "△", "Operate", "The live map fused from keyframes, and saved runs"),
    Tab("devices", "Devices", "▦", "Operate", "Connected phones, pairing and tokens"),
    Tab("ask", "Ask", "?", "Operate", "Ask by voice or text, in Arabic or English"),
    Tab(
        "conversations",
        "Conversations",
        "≋",
        "Observe",
        "Every Ask conversation live: transcripts, LLM calls, tools, audio, timings",
    ),
    Tab("dashboards", "Dashboards", "▤", "Observe", "Grafana: server, host, GPU, Postgres, Airflow"),
    Tab("experiments", "Experiments", "⚖", "Observe", "MLflow runs"),
    Tab("objects", "Objects", "▣", "Operate", "Every object seen, with its mask, place and last-seen time"),
    Tab("people", "People", "☺", "Operate", "People introduced in each phone session: face, name, relation, notes"),
    Tab("guide", "Guide me", "➤", "Operate", "Lead a phone to an object along a floor path"),
    Tab("pipelines", "Pipelines", "⇄", "Observe", "Airflow DAG runs and their task states"),
    Tab("robot", "Robot", "⚙", "Coming later", "ROS 2 bridge and Nav2 paths to remembered objects", phase=7),
)


def tab(key: str) -> Tab | None:
    return next((t for t in TABS if t.key == key), None)


def grouped() -> list[tuple[str, list[Tab]]]:
    """(group, tabs) in sidebar order."""
    return [(group, [t for t in TABS if t.group == group]) for group in GROUPS]
