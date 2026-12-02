"""Splitting a pipeline into its top-level statements and giving each statement of the prefix an id

A statement is part of the prefix unless it does nothing (a docstring or pass) or is a declaration (an import, def or
class) that every pipeline can run again. The id of the prefix that ends with a statement is a hash of the id of the
prefix before it, the statement's syntax tree and its inputs: what the declarations it reads are bound to and what it
reads of __file__. Two pipelines therefore start with the same prefix exactly when the ids after its last statement are
equal."""

import ast
import builtins
import hashlib
import os
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

from optimizer.prefix_cache.syntax import (
    DEFINITIONS,
    IMPORTS,
    bound_names,
    definition_time_parts,
    import_targets,
    is_noop,
    is_star_import,
    occurrences,
    only_folder_is_used,
    read_names,
)

DECLARATIONS = (*IMPORTS, *DEFINITIONS)
FILE_VARIABLE = "__file__"  # the session sets it to the path of the pipeline
EMPTY_PREFIX_ID = ""  # the id of the prefix before the first statement
HASH_BYTES = 16  # 128-bit hashes: two different prefixes or definitions practically never get the same one


class Kind(StrEnum):
    """What bound a name that a statement reads"""
    IMPORT = "import"  # an import, the value is what it imports, e.g. pandas
    DEFINITION = "definition"  # a def or class, the value is a hash of its code
    FILE = "file"  # the session for __file__, the value is the folder of the pipeline or its whole path


class Binding(NamedTuple):
    """What a name is bound to, e.g. Binding(Kind.IMPORT, "pandas") for pd after import pandas as pd"""
    kind: Kind
    value: str


Input = tuple[str, Binding]  # a name that a statement reads and what it is bound to


@dataclass(frozen=True)
class Statement:
    """A top-level statement of a pipeline and what the prefix cache needs to know about it"""
    node: ast.stmt
    prefix_id: str | None  # the id of the prefix that ends with this statement, None if it is not part of the prefix
    imported_names: frozenset[str]  # the names bound by imports at this point, which a copy leaves out
    definition_hashes: dict[str, str]  # the def and class names at this point -> hash of their code

    @property
    def in_prefix(self) -> bool:
        """Whether the statement is part of the prefix, so that a copy of the state can stand in for it"""
        return self.prefix_id is not None


def hash_text(text: str) -> str:
    """A hash of the text: the same for the same text and practically never the same for different texts"""
    return hashlib.blake2b(text.encode(), digest_size=HASH_BYTES).hexdigest()


class Declarations:
    """The names bound by the declarations met so far, reading the pipeline from the top, and what each is bound to"""

    def __init__(self, path: str):
        self.path = path  # of the pipeline, for what a statement reads of __file__
        self.bindings: dict[str, Binding] = {}
        self.definition_nodes: dict[str, ast.stmt] = {}  # def and class names -> their node, to follow what they read

    def __contains__(self, name: str) -> bool:
        """Whether a declaration bound the name"""
        return name in self.bindings

    def add_import(self, node: ast.Import | ast.ImportFrom) -> None:
        """Bind each name of an import to what it imports"""
        for name, target in import_targets(node).items():
            self.bindings[name] = Binding(Kind.IMPORT, target)
            self.definition_nodes.pop(name, None)

    def add_definition(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        """Bind the name of a def or class to a hash of its code and of what the declarations it reads when it is
        defined are bound to, e.g. the class it inherits from"""
        read_when_defined = {name for part in definition_time_parts(node) for name in read_names(part)}
        inputs = sorted((name, self.bindings[name]) for name in read_when_defined if name in self.bindings)
        self.bindings[node.name] = Binding(Kind.DEFINITION, hash_text(repr((ast.dump(node), inputs))))
        self.definition_nodes[node.name] = node

    def forget(self, names: set[str]) -> None:
        """Forget the declarations of names that a statement of the prefix assigned: they hold data from now on"""
        for name in names:
            self.bindings.pop(name, None)
            self.definition_nodes.pop(name, None)

    def imported_names(self) -> frozenset[str]:
        """The names bound by imports"""
        return frozenset(name for name, binding in self.bindings.items() if binding.kind == Kind.IMPORT)

    def definition_hashes(self) -> dict[str, str]:
        """The names bound by defs and classes -> the hash of their code"""
        return {name: binding.value for name, binding in self.bindings.items() if binding.kind == Kind.DEFINITION}

    def inputs(self, node: ast.stmt) -> list[Input]:
        """What a statement reads of the declarations and of __file__, also inside the defs and classes it uses

        Two statements with the same syntax tree compute the same when they have the same inputs. They are sorted, so
        the order in which a statement reads them does not matter."""
        found: set[Input] = set()
        seen_names: set[str] = set()
        to_visit = [node]
        while to_visit:
            current = to_visit.pop()
            file_input = self.file_input(current)
            if file_input is not None:
                found.add((FILE_VARIABLE, file_input))
            for name in read_names(current) - seen_names:
                seen_names.add(name)
                if name in self.bindings:
                    found.add((name, self.bindings[name]))
                    if name in self.definition_nodes:
                        to_visit.append(self.definition_nodes[name])  # what a def or class reads counts as well
        return sorted(found)

    def file_input(self, node: ast.AST) -> Binding | None:
        """What a node reads of __file__: nothing (None), only the folder of the pipeline, which all pipelines in the
        folder share, or the whole path"""
        if not occurrences(node, FILE_VARIABLE):
            return None
        path = os.path.abspath(self.path)
        if only_folder_is_used(node, FILE_VARIABLE):
            return Binding(Kind.FILE, os.path.dirname(path))
        return Binding(Kind.FILE, path)


def is_builtin(name: str, assigned: set[str]) -> bool:
    """Whether a name refers to a builtin: it is one, and no statement of the prefix assigned it"""
    return hasattr(builtins, name) and name not in assigned


def is_declaration(node: ast.stmt, declarations: Declarations, assigned: set[str]) -> bool:
    """Whether a statement is an import, def or class that every pipeline can run again instead of taking it from a
    copy of the state

    That needs three things. It is no star import, which binds names its syntax tree does not show. It does not rebind
    a name that a statement of the prefix assigned, since then the order of the two matters. And what runs when it is
    defined (decorators, default values, annotations, class body) only reads builtins and declared names."""
    if not isinstance(node, DECLARATIONS) or is_star_import(node):
        return False
    if bound_names(node) & assigned:
        return False
    return all(name in declarations or is_builtin(name, assigned)
               for part in definition_time_parts(node) for name in read_names(part))


def prefix_id_after(previous_id: str, node: ast.stmt, inputs: list[Input]) -> str:
    """The id of the prefix that ends with a statement: a hash of the id of the prefix before it, the statement's
    syntax tree (which leaves out comments, formatting and line numbers) and its inputs"""
    return hash_text(previous_id + repr((ast.dump(node), inputs)))


def split_into_statements(tree: ast.Module, path: str) -> list[Statement]:
    """The top-level statements of a pipeline, each with its prefix id if it is part of the prefix

    path is the file of the pipeline, for the statements that read __file__."""
    declarations = Declarations(path)
    assigned: set[str] = set()  # the names that the statements of the prefix assigned so far
    prefix_id = EMPTY_PREFIX_ID
    statements = []
    for node in tree.body:
        in_prefix = not is_noop(node) and not is_declaration(node, declarations, assigned)
        if in_prefix:
            prefix_id = prefix_id_after(prefix_id, node, declarations.inputs(node))
            names = bound_names(node)
            assigned |= names
            declarations.forget(names)
        elif isinstance(node, IMPORTS):
            declarations.add_import(node)
        elif isinstance(node, DEFINITIONS):
            declarations.add_definition(node)
        statements.append(Statement(node, prefix_id if in_prefix else None, declarations.imported_names(),
                                    declarations.definition_hashes()))
    return statements
