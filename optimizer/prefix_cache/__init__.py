"""Prefix cache: a pipeline resumes from a copy of the state of an earlier pipeline that starts the same way

The pipelines of a trajectory are near-copies of each other: they share their loading and feature engineering and
differ in the model, its parameters or a few features. The session runs each pipeline statement by statement (the top
level of its syntax tree, after the unwrap_main rule). After a statement of the prefix, the cache keeps a deep copy of
the state from time to time. A later pipeline resumes from the deepest copy of a prefix it starts with instead of
running those statements again. The cache works online: it only knows the pipelines that ran so far.

The prefix_cache rule (rule.py) turns the cache on. It is the last stage of STAGES in optimizer/optimizer.py and needs
the unwrap_main rule.

Which statements make up the prefix (statements.py, with the syntax questions in syntax.py):
- declarations (import, def and class) are run again by every pipeline and are not part of the prefix. A declaration
  is an ordinary statement if it is a star import, rebinds a name that an earlier statement assigned, or its
  decorators, default values, annotations or class body read something other than builtins and other declarations
- docstrings and pass do nothing and are not part of the prefix either
- two statements are the same if their syntax trees are the same (comments, formatting and line numbers do not count)
  and so is what the declarations they read are bound to, also inside the defs and classes they use: the target of an
  import (pd to pandas or to modin.pandas) or the code of a def or class. __file__ counts as the folder of the
  pipeline if it is only used as in Path(__file__).parent or os.path.dirname(__file__), else as its whole path
- the id of a prefix hashes the id of the prefix one statement shorter with the last statement, so two pipelines
  share a prefix exactly when its ids are equal

What a copy holds (state.py): the namespace without dunders and imported names, the states of the numpy and random
number generators, and the text printed so far. All pipelines run in one namespace dict, so the functions and classes
in a copy see the globals of the pipeline that resumes. A def or class is taken from the copy only if the resuming
pipeline has the same code for it.

When a copy is taken (cache.py): after a statement of the prefix, once copy_interval_seconds of work ran since the
last copy. A pipeline whose state cannot be copied (generators, open files, built lightgbm Datasets) takes no more
copies.

Which copies are kept (store.py): at most max_copies. A new copy pushes out the deepest copy no pipeline resumed from
yet or, if every copy was used, the least recently used one.

Not covered: global state other than the random number generators (pandas options and warnings filters carry over in
the session anyway), files that a prefix writes, state kept in functions and classes (mutable default values, class
attributes changed after the copy) and memory that separate objects share (numpy and pandas views become separate
copies). A pipeline that differs inside a top-level statement, e.g. in the CV loop, runs that whole statement again.
"""

from optimizer.prefix_cache.cache import (
    DEFAULT_COPY_INTERVAL_SECONDS,
    DEFAULT_MAX_COPIES,
    PipelineStats,
    PrefixCache,
)
from optimizer.prefix_cache.rule import prefix_cache
from optimizer.prefix_cache.statements import Statement, split_into_statements

__all__ = [
    "DEFAULT_COPY_INTERVAL_SECONDS",
    "DEFAULT_MAX_COPIES",
    "PipelineStats",
    "PrefixCache",
    "Statement",
    "prefix_cache",
    "split_into_statements",
]
