from dataclasses import dataclass


@dataclass(frozen=True)
class Paper:
    paper_id: int
    title: str
    abstract: str

    @property
    def text(self) -> str:
        return f"{self.title} {self.abstract}".strip()