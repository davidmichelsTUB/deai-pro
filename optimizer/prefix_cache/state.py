"""Taking and restoring a copy of the state of a pipeline: its variables, the states of the random number generators
and the text it printed"""

import io
import random
import sys
from copy import deepcopy
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Self

from optimizer.prefix_cache.statements import Statement

NUMPY = "numpy"  # the name of its module, which is only touched if a pipeline imported it


@dataclass(frozen=True)
class RandomStates:
    """The states of the global random number generators of numpy and of Python's random module"""
    numpy: tuple | None  # None if numpy was not imported
    python: tuple

    @classmethod
    def capture(cls) -> Self:
        """The current states"""
        numpy = sys.modules.get(NUMPY)
        return cls(numpy.random.get_state() if numpy is not None else None, random.getstate())

    def restore(self) -> None:
        """Set the random number generators to these states"""
        numpy = sys.modules.get(NUMPY)
        if self.numpy is not None and numpy is not None:
            numpy.random.set_state(self.numpy)
        random.setstate(self.python)


@dataclass(frozen=True)
class StateCopy:
    """A copy of the state of a pipeline after a statement of its prefix"""
    variables: dict[str, Any]  # deep copies of the values in the namespace, without dunders and imported names
    definition_hashes: dict[str, str]  # the def and class names among the variables -> hash of their code
    random_states: RandomStates
    printed: str  # the text that the pipeline printed up to the statement


def is_dunder(name: str) -> bool:
    """Whether a name looks like __name__, which the session sets for every pipeline"""
    return name.startswith("__") and name.endswith("__")


def modules_kept_as_they_are() -> dict[int, ModuleType]:
    """A deepcopy memo that maps every loaded module to itself, so a copy shares the modules, which deepcopy cannot
    copy"""
    loaded_modules = list(sys.modules.values())  # a snapshot, since another thread may import meanwhile
    return {id(module): module for module in loaded_modules if module is not None}


def copy_state(namespace: dict[str, Any], statement: Statement, printed: str) -> StateCopy:
    """A copy of the state of a pipeline after a statement of its prefix

    It leaves out dunders, which the session sets for every pipeline, and imported names, which every pipeline imports
    again. Raises what deepcopy raises for a value that cannot be copied, such as a generator or an open file."""
    variables = {name: value for name, value in namespace.items()
                 if not is_dunder(name) and name not in statement.imported_names}
    variables = deepcopy(variables, modules_kept_as_they_are())
    definition_hashes = {name: code_hash for name, code_hash in statement.definition_hashes.items()
                         if name in variables}
    return StateCopy(variables, definition_hashes, RandomStates.capture(), printed)


def takes_from_copy(name: str, state: StateCopy, statement: Statement) -> bool:
    """Whether a pipeline that resumes after the statement takes the name from the copy: always for data, and for a def
    or class only if the pipeline has the same code for it, since otherwise it keeps its own definition"""
    if name not in state.definition_hashes:
        return True
    return statement.definition_hashes.get(name) == state.definition_hashes[name]


def restore_state(state: StateCopy, namespace: dict[str, Any], statement: Statement, output: io.StringIO) -> None:
    """Put a copy of the state into the namespace of a pipeline that resumes after the statement, set the random
    number generators to their saved states and print the saved text again

    The values are copied once more, so the stored copy stays as it is for the pipelines after this one."""
    for name, value in deepcopy(state.variables, modules_kept_as_they_are()).items():
        if takes_from_copy(name, state, statement):
            namespace[name] = value
    state.random_states.restore()
    output.write(state.printed)
