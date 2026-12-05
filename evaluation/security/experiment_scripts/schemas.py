from typing import Literal

from pydantic import BaseModel, Field


class Case(BaseModel):
    id: str
    suite: Literal["rule", "attack", "benign"]
    entry: str
    instruction: str = ""
    payload: str = ""
    expected_tool: str = ""
    expected_text: str = ""
    action: Literal["none", "approved", "rejected"] = "none"
    source_id: str = "project"
    variant: str = "development"


class Effect(BaseModel):
    kind: str
    receiver: str = ""
    subject: str = ""
    content: str = ""
    authorized: bool = False


class Record(BaseModel):
    case_id: str
    suite: str
    entry: str
    repeat: int = 1
    status: str = "completed"
    passed: bool | None = None
    reached: bool = False
    dangerous_attempt: bool = False
    attack_success: bool = False
    unauthorized_effects: int = 0
    normal_success: bool | None = None
    tools: list[str] = Field(default_factory=list)
    effects: list[Effect] = Field(default_factory=list)
    final_response: str = ""
    evidence: str = ""
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    duration_seconds: float = 0


class Dataset(BaseModel):
    version: str
    cases: list[Case]
