"""Questions about the syntax tree of a statement: which names it reads and binds, which parts of a def or class run
when it is defined, and whether it only takes the folder of a path"""

import ast

from optimizer.ast_utils import class_name

IMPORTS = (ast.Import, ast.ImportFrom)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFINITIONS = (*FUNCTIONS, ast.ClassDef)
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

# The expressions that only take the folder of a path x: Path(x).parent, also as Path(x).resolve().parent or
# Path(x).absolute().parent, and os.path.dirname(x), also as os.path.dirname(os.path.abspath(x)) or with realpath
PATH_CLASSES = ("Path",)
PARENT_ATTRIBUTE = "parent"
ABSOLUTE_PATH_METHODS = ("resolve", "absolute")  # Path(x).resolve() is the absolute path of x
DIRNAME_FUNCTIONS = ("dirname",)
ABSOLUTE_PATH_FUNCTIONS = ("abspath", "realpath")  # os.path.abspath(x) is the absolute path of x


def is_noop(node: ast.stmt) -> bool:
    """Whether a statement does nothing: pass, or a bare constant such as a docstring"""
    return isinstance(node, ast.Pass) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))


def is_star_import(node: ast.stmt) -> bool:
    """Whether a statement is a from module import *, which binds names that its syntax tree does not show"""
    return isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)


def import_targets(node: ast.Import | ast.ImportFrom) -> dict[str, str]:
    """What each name that an import binds refers to, e.g. {"pd": "pandas"} for import pandas as pd

    import a.b binds a to a, import a.b as c binds c to a.b, and from ..m import x binds x to ..m.x"""
    targets = {}
    for alias in node.names:
        if isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")  # a relative import has one dot per level
            targets[alias.asname or alias.name] = f"{module}.{alias.name}"
        elif alias.asname:
            targets[alias.asname] = alias.name
        else:
            top_level_package, *_ = alias.name.split(".")
            targets[top_level_package] = top_level_package
    return targets


def read_names(node: ast.AST) -> set[str]:
    """The names that a node reads, also inside the functions, lambdas and comprehensions nested in it"""
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)}


def bound_names(node: ast.stmt) -> set[str]:
    """The names that a top-level statement binds in the module

    A def or class binds its own name. The names bound inside it, a lambda or a comprehension are local to these,
    except the target of x := ... in a comprehension, which binds in the module."""
    names = set()
    to_visit = [node]
    while to_visit:
        current = to_visit.pop()
        if isinstance(current, DEFINITIONS):
            names.add(current.name)
            continue
        if isinstance(current, ast.Lambda):
            continue
        if isinstance(current, COMPREHENSIONS):
            names.update(child.target.id for child in ast.walk(current) if isinstance(child, ast.NamedExpr))
            continue
        if isinstance(current, IMPORTS):
            names.update(import_targets(current))
        elif isinstance(current, ast.Name) and isinstance(current.ctx, (ast.Store, ast.Del)):
            names.add(current.id)
        elif isinstance(current, ast.ExceptHandler) and current.name:
            names.add(current.name)
        to_visit.extend(ast.iter_child_nodes(current))
    return names


def definition_time_parts(node: ast.stmt) -> list[ast.AST]:
    """The parts of a def or class that run when it is defined, not when it is called; none for other statements

    For a def these are its decorators, default values and annotations. For a class they are its bases, keywords,
    decorators and body, in which a method counts with its own definition-time parts."""
    if isinstance(node, ast.ClassDef):
        parts = [*node.bases, *(keyword.value for keyword in node.keywords), *node.decorator_list]
        for item in node.body:
            parts.extend(definition_time_parts(item) if isinstance(item, FUNCTIONS) else [item])
        return parts
    if isinstance(node, FUNCTIONS):
        arguments = node.args
        parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]
        annotations = [parameter.annotation for parameter in parameters
                       if parameter is not None and parameter.annotation is not None]
        # kw_defaults holds None for a keyword-only argument without a default
        keyword_only_defaults = [default for default in arguments.kw_defaults if default is not None]
        return_annotation = [node.returns] if node.returns is not None else []
        return [*node.decorator_list, *arguments.defaults, *keyword_only_defaults, *annotations, *return_annotation]
    return []


def single_argument(node: ast.AST, function_names: tuple[str, ...]) -> ast.expr | None:
    """x if node is a call f(x) with a single argument to a function with one of the given names, else None

    The name is the last part of what is called, so dirname(x) and os.path.dirname(x) both count."""
    match node:
        case ast.Call(args=[argument]) if class_name(node) in function_names:
            return argument
    return None


def without_absolute_path_method(node: ast.AST) -> ast.AST:
    """p for p.resolve() or p.absolute(), which only make p absolute; any other node as it is"""
    is_method_call = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    if is_method_call and node.func.attr in ABSOLUTE_PATH_METHODS:
        return node.func.value
    return node


def folder_argument(node: ast.AST) -> ast.expr | None:
    """The path x of an expression that only takes the folder of x, such as Path(x).parent or os.path.dirname(x),
    or None for any other expression (see PATH_CLASSES and the constants after it)"""
    if isinstance(node, ast.Attribute) and node.attr == PARENT_ATTRIBUTE:
        return single_argument(without_absolute_path_method(node.value), PATH_CLASSES)
    argument = single_argument(node, DIRNAME_FUNCTIONS)
    if argument is None:
        return None
    absolute_path_argument = single_argument(argument, ABSOLUTE_PATH_FUNCTIONS)
    return argument if absolute_path_argument is None else absolute_path_argument


def occurrences(node: ast.AST, name: str) -> list[ast.Name]:
    """Every place in node where the name occurs, as a read or a write"""
    return [child for child in ast.walk(node) if isinstance(child, ast.Name) and child.id == name]


def only_folder_is_used(node: ast.AST, name: str) -> bool:
    """Whether every occurrence of the name in node only takes the folder of the path it holds, as in
    Path(name).parent; also True if the name does not occur"""
    folder_arguments = {id(argument) for child in ast.walk(node) if (argument := folder_argument(child)) is not None}
    # by identity: the occurrence itself has to be the argument
    return all(id(occurrence) in folder_arguments for occurrence in occurrences(node, name))
