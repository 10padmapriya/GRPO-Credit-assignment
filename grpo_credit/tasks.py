"""Task generator: chains of arithmetic operations with exact intermediate states.

Every problem lists its start value and every operation in the prompt, so any
intermediate state can be recomputed from the prompt alone (needed for the
recovery experiments). Knobs, each set independently in ``TaskConfig``:

- ``n_steps``      chain length (4, 6, 8 ...)
- ``hard_op``      None (all easy ops) or "mod": exactly one rare hard step
- ``hard_pos``     where the hard step sits: "early" (step 2), "late" (last step) or an int
- ``max_operand``  operand size; the knob we tune to set the base model's success rate
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field

EASY_OPS = ("add", "sub", "mul")
HARD_OPS = ("mod",)

# Each Step line shows its working and ends with the result: "Step k: 8 * 3 = 24".
# A bare "Step k: <number>" format was tried first; a 0.5B model trained on it stopped
# computing (4-step accuracy fell from ~25% to 2%), because the working was its scratchpad.
# The parser reads the last integer on the line, so the value checked is the result.
FORMAT_INSTRUCTION = (
    "Work through the steps in order. For each step, write one line of the form "
    '"Step k: <previous result> <operation> <number> = <result>". '
    'Finish with a line "Answer: <number>".'
)
FORMAT_EXAMPLE = (
    "Example problem:\n"
    "Start with 6.\nStep 1: add 2.\nStep 2: multiply by 3.\nStep 3: take the remainder when divided by 5.\n"
    "Example solution:\n"
    "Step 1: 6 + 2 = 8\nStep 2: 8 * 3 = 24\nStep 3: 24 mod 5 = 4\nAnswer: 4"
)
OP_SYMBOL = {"add": "+", "sub": "-", "mul": "*", "mod": "mod"}


def render_worked(problem: "Problem", values, answer) -> str | None:
    """Solution text in the worked format. Each step's working starts from the PREVIOUS
    value as given (the model's own, if these are model values), so a wrong value stays
    wrong and a propagated error looks propagated. None if anything is missing."""
    if answer is None or any(v is None for v in values):
        return None
    prev, lines = problem.start, []
    for k, (op, v) in enumerate(zip(problem.ops, values), 1):
        lines.append(f"Step {k}: {op.equation(prev, v)}")
        prev = v
    lines.append(f"Answer: {answer}")
    return "\n".join(lines)


@dataclass(frozen=True)
class Op:
    kind: str
    arg: int

    def apply(self, x: int) -> int:
        if self.kind == "add":
            return x + self.arg
        if self.kind == "sub":
            return x - self.arg
        if self.kind == "mul":
            return x * self.arg
        if self.kind == "mod":
            return x % self.arg
        raise ValueError(f"unknown op {self.kind!r}")

    def describe(self) -> str:
        return {
            "add": f"add {self.arg}",
            "sub": f"subtract {self.arg}",
            "mul": f"multiply by {self.arg}",
            "mod": f"take the remainder when divided by {self.arg}",
        }[self.kind]

    def equation(self, x: int, result: int | None = None) -> str:
        """Working for one step, e.g. "8 * 3 = 24". ``result`` defaults to the true
        result; pass the model's own value to keep a wrong step wrong."""
        y = self.apply(x) if result is None else result
        return f"{x} {OP_SYMBOL[self.kind]} {self.arg} = {y}"

    @property
    def hard(self) -> bool:
        return self.kind in HARD_OPS


@dataclass
class Problem:
    id: str
    start: int
    ops: list[Op]
    states: list[int]  # states[0] = start, states[k] = value after step k
    meta: dict = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.ops)

    @property
    def answer(self) -> int:
        return self.states[-1]

    @property
    def hard_steps(self) -> list[int]:
        """1-based indices of hard steps."""
        return [k for k, op in enumerate(self.ops, 1) if op.hard]

    def prompt(self, example: bool = True, step_count: bool = True) -> str:
        """The task text. ``example`` prepends a tiny worked example of the output format;
        without it small models often put the operation, not the result, on the Step line.
        ``step_count`` states the chain length, so the model knows when to stop."""
        lines = [FORMAT_EXAMPLE, ""] if example else []
        lines += ["Now solve this one.", f"Start with {self.start}."] if example else [f"Start with {self.start}."]
        lines += [f"Step {k}: {op.describe()}." for k, op in enumerate(self.ops, 1)]
        lines.append(FORMAT_INSTRUCTION)
        if step_count:
            n = self.n_steps
            lines.append(f"This problem has {n} step{'s' if n != 1 else ''}. After Step {n}, write the Answer line.")
        return "\n".join(lines)

    def reference_solution(self) -> str:
        return render_worked(self, self.states[1:], self.answer)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ops"] = [[op.kind, op.arg] for op in self.ops]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        return cls(
            id=d["id"],
            start=d["start"],
            ops=[Op(kind, arg) for kind, arg in d["ops"]],
            states=list(d["states"]),
            meta=dict(d.get("meta", {})),
        )

    @classmethod
    def from_json(cls, s: str) -> "Problem":
        return cls.from_dict(json.loads(s))


@dataclass(frozen=True)
class TaskConfig:
    n_steps: int = 4
    hard_op: str | None = None
    hard_pos: str | int = "late"
    max_operand: int = 20
    max_value: int = 10_000  # keeps every state bounded so numbers stay tokenizer-friendly

    def hard_step_index(self) -> int | None:
        """1-based step index of the hard op, or None."""
        if self.hard_op is None:
            return None
        if self.hard_pos == "early":
            k = 2
        elif self.hard_pos == "late":
            k = self.n_steps
        else:
            k = int(self.hard_pos)
        if not 1 <= k <= self.n_steps:
            raise ValueError(f"hard_pos {self.hard_pos!r} outside 1..{self.n_steps}")
        return k

    def tag(self) -> str:
        hard = f"{self.hard_op}@{self.hard_pos}" if self.hard_op else "easy"
        return f"n{self.n_steps}-{hard}-op{self.max_operand}"

    def __post_init__(self):
        if self.n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if self.hard_op is not None and self.hard_op not in HARD_OPS:
            raise ValueError(f"hard_op must be one of {HARD_OPS} or None")
        if self.max_operand < 3:
            raise ValueError("max_operand must be >= 3")
        self.hard_step_index()  # validates hard_pos


def _easy_op(x: int, cfg: TaskConfig, rng: random.Random) -> Op:
    choices = ["add"]
    if x >= 2:
        choices.append("sub")
    mul_max = min(9, cfg.max_operand)
    if 2 * x <= cfg.max_value:
        choices.append("mul")
    kind = rng.choice(choices)
    if kind == "add":
        arg = rng.randint(1, cfg.max_operand)
        if x + arg > cfg.max_value:
            return Op("sub", rng.randint(1, min(x, cfg.max_operand)))
        return Op("add", arg)
    if kind == "sub":
        return Op("sub", rng.randint(1, min(x - 1, cfg.max_operand)))
    hi = min(mul_max, cfg.max_value // max(x, 1))
    return Op("mul", rng.randint(2, max(2, hi)))


def _mod_op(x: int, cfg: TaskConfig, rng: random.Random) -> Op | None:
    """A modulus that actually changes x (x >= 2m), or None if x is too small."""
    hi = min(cfg.max_operand, x // 2)
    if hi < 3:
        return None
    return Op("mod", rng.randint(3, hi))


def generate_problem(
    cfg: TaskConfig, rng: random.Random, pid: str, max_tries: int = 200
) -> Problem:
    hard_k = cfg.hard_step_index()
    for _ in range(max_tries):
        start = rng.randint(2, cfg.max_operand)
        x, ops, states = start, [], [start]
        ok = True
        for k in range(1, cfg.n_steps + 1):
            if k == hard_k:
                op = _mod_op(x, cfg, rng)
                if op is None:
                    ok = False
                    break
            else:
                op = _easy_op(x, cfg, rng)
            x = op.apply(x)
            if not 0 <= x <= cfg.max_value:
                ok = False
                break
            ops.append(op)
            states.append(x)
        if ok:
            return Problem(id=pid, start=start, ops=ops, states=states, meta={"config": cfg.tag()})
    raise RuntimeError(f"could not generate a valid problem for {cfg} in {max_tries} tries")


def problem_key(p: Problem) -> tuple:
    """Identity of a problem's content (ignores id/meta); used to keep splits disjoint."""
    return (p.start, tuple((op.kind, op.arg) for op in p.ops))


def generate_dataset(
    cfg: TaskConfig,
    n: int,
    seed: int,
    prefix: str | None = None,
    exclude: set[tuple] | None = None,
    max_tries: int = 100_000,
) -> list[Problem]:
    """n unique problems; anything whose key is in ``exclude`` (e.g. the train set) is skipped."""
    rng = random.Random(seed)
    prefix = prefix or f"{cfg.tag()}-s{seed}"
    seen = set(exclude or ())
    out: list[Problem] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(f"only {len(out)}/{n} unique problems for {cfg}; raise max_operand")
        p = generate_problem(cfg, rng, f"{prefix}-{len(out)}")
        key = problem_key(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out
