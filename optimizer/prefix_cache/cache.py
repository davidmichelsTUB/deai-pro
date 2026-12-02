"""PrefixCache: runs a pipeline statement by statement, resumes it from the deepest stored copy of its prefix and
takes copies of its state along the way"""

import ast
import io
import sys
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from optimizer.prefix_cache.state import copy_state, restore_state
from optimizer.prefix_cache.statements import Statement, split_into_statements
from optimizer.prefix_cache.store import CopyStore

DEFAULT_COPY_INTERVAL_SECONDS = 1.0  # a pipeline takes a copy once this much work ran since its last copy
DEFAULT_MAX_COPIES = 16  # the copies that the store keeps


@dataclass
class PipelineStats:
    """What the prefix cache did for one pipeline"""
    resumed_from: str | None = None  # the pipeline that took the copy it resumed from, None if it ran from the start
    depth: int = 0  # how many statements of the prefix that copy covered
    copies: int = 0  # how many copies the pipeline took
    seconds: float = 0.0  # the time spent taking and restoring copies


@dataclass
class PipelineRun:
    """A pipeline while the prefix cache runs it"""
    pipeline: str
    statements: list[Statement]  # what the cache knows about each top-level statement
    body_to_run: list[ast.stmt]  # the same statements as the session runs them, e.g. instrumented for a CPU budget
    namespace: dict[str, Any]
    output: io.StringIO  # the text that the pipeline printed so far
    filename: str  # for tracebacks
    stats: PipelineStats

    def run_statement(self, index: int) -> float:
        """Run one top-level statement and return the seconds it took"""
        started = perf_counter()
        module = ast.Module(body=[self.body_to_run[index]], type_ignores=[])
        exec(compile(module, self.filename, "exec"), self.namespace)
        return perf_counter() - started


class PrefixCache:
    """Lets a pipeline resume from a copy of the state of an earlier pipeline that starts with the same statements

    A pipeline takes a copy of its state once copy_interval_seconds of work ran since its last copy, and the store keeps
    at most max_copies of them."""

    def __init__(self, copy_interval_seconds: float = DEFAULT_COPY_INTERVAL_SECONDS,
                 max_copies: int = DEFAULT_MAX_COPIES):
        self.copy_interval_seconds = copy_interval_seconds
        self.store = CopyStore(max_copies)
        self.stats: dict[str, PipelineStats] = {}  # pipeline -> what the cache did for it

    def run(self, pipeline: str, tree: ast.Module, body_to_run: list[ast.stmt], namespace: dict[str, Any],
            output: io.StringIO, filename: str) -> None:
        """Run a pipeline: resume from the deepest stored copy of its prefix, then run the rest and take copies

        tree is the pipeline the prefix ids come from. body_to_run holds the same statements in the same order as the
        session runs them, which may differ from the tree, e.g. when the session instruments them for a CPU budget."""
        statements = split_into_statements(tree, filename)
        if len(statements) != len(body_to_run):
            raise ValueError(f"{pipeline}: {len(statements)} statements in the tree but {len(body_to_run)} to run")
        run = PipelineRun(pipeline, statements, body_to_run, namespace, output, filename, PipelineStats())
        self.stats[pipeline] = run.stats
        first_to_run = self._resume(run)
        self._run_and_copy(run, first_to_run)

    def _deepest_stored_prefix(self, statements: list[Statement]) -> int | None:
        """The index of the last statement whose prefix has a stored copy, or None if no prefix has one"""
        with_copy = (index for index, statement in enumerate(statements)
                     if statement.in_prefix and statement.prefix_id in self.store)
        return max(with_copy, default=None)

    def _resume(self, run: PipelineRun) -> int:
        """Resume a pipeline from the deepest stored copy of its prefix and return the index of the first statement
        that is still to run, which is 0 if there is no copy to resume from

        The declarations among the statements that the copy covers run first, since a copy leaves them out."""
        last_covered = self._deepest_stored_prefix(run.statements)
        if last_covered is None:
            return 0
        first_to_run = last_covered + 1
        for index in range(first_to_run):
            if not run.statements[index].in_prefix:
                run.run_statement(index)
        resume_point = run.statements[last_covered]
        started = perf_counter()
        stored = self.store.use(resume_point.prefix_id)
        restore_state(stored.state, run.namespace, resume_point, run.output)
        run.stats.seconds += perf_counter() - started
        run.stats.resumed_from = stored.pipeline
        run.stats.depth = stored.depth
        return first_to_run

    def _run_and_copy(self, run: PipelineRun, first_to_run: int) -> None:
        """Run the statements from first_to_run on and, after a statement of the prefix, take a copy when it is due

        After a copy fails, the pipeline takes no more: the value that cannot be copied usually stays in the namespace,
        so every later copy would fail as well."""
        depth = run.stats.depth  # the statements of the prefix that ran or were restored so far
        work_since_last_copy = 0.0  # or since the start or the resume point
        copying = True
        for index in range(first_to_run, len(run.statements)):
            work_since_last_copy += run.run_statement(index)
            statement = run.statements[index]
            if not statement.in_prefix:
                continue
            depth += 1
            if copying and self._copy_is_due(statement, work_since_last_copy):
                copying = self._take_copy(run, statement, depth)
                work_since_last_copy = 0.0

    def _copy_is_due(self, statement: Statement, work_since_last_copy: float) -> bool:
        """Whether enough work ran since the last copy and the store has no copy of this prefix yet"""
        return work_since_last_copy >= self.copy_interval_seconds and statement.prefix_id not in self.store

    def _take_copy(self, run: PipelineRun, statement: Statement, depth: int) -> bool:
        """Store a copy of the state after a statement of the prefix; return False if the state cannot be copied

        Generators, open files and built lightgbm Datasets, for example, cannot be copied. A failed copy is reported on
        stderr, since the pipeline's stdout is its output."""
        started = perf_counter()
        try:
            state = copy_state(run.namespace, statement, run.output.getvalue())
        except Exception as error:
            print(f"prefix cache: no copy of {run.pipeline} after line {statement.node.lineno} "
                  f"({type(error).__name__}: {error})", file=sys.stderr)
            copied = False
        else:
            self.store.add(statement.prefix_id, state, run.pipeline, depth)
            run.stats.copies += 1
            copied = True
        run.stats.seconds += perf_counter() - started
        return copied
