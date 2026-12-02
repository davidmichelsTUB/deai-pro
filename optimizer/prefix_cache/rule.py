"""The prefix_cache rule, which turns the prefix cache on: the stage reuse in STAGES in optimizer/optimizer.py"""

import ast


def prefix_cache(tree: ast.Module) -> ast.Module:
    """Turns the prefix cache on and leaves the code as it is

    The cache does not change the code but how the session runs it: when this rule is chosen,
    scripts/run_trajectory_optimized.py gives the session a PrefixCache. The rule comes after all rules that change the
    code, since the cache builds its keys from the final tree, and it needs unwrap_main, since the prefix is made of
    top-level statements."""
    return tree
