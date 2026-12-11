import tomllib
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator

from rag_lens.schema import StrictModel
from rag_lens.ui.workbench import check_overrides


class Scenario(StrictModel):
    """One "break it" experiment: the same question with a defence on and with it off."""

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    title: str
    question: str
    defence: str
    look_at: str
    evidence: str
    safe: dict[str, dict[str, Any]]
    broken: dict[str, dict[str, Any]]

    @model_validator(mode="after")
    def overrides_are_editable(self) -> Self:
        check_overrides(self.safe)
        check_overrides(self.broken)
        if self.safe == self.broken:
            raise ValueError(f"scenario {self.id}: safe and broken settings are identical")
        return self


class ScenarioSet(StrictModel):
    scenarios: list[Scenario] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        ids = [scenario.id for scenario in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario ids must be unique")
        return self

    def get(self, scenario_id: str) -> Scenario | None:
        return next((s for s in self.scenarios if s.id == scenario_id), None)


def load_scenarios(path: Path) -> ScenarioSet:
    with path.open("rb") as handle:
        return ScenarioSet.model_validate(tomllib.load(handle))
