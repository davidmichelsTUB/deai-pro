import ast

# Run pandas code on Modin (https://github.com/modin-project/modin), which splits DataFrames over all CPU cores
# NOTE: Modin falls back to pandas for operations it does not implement, and needs pandas < 3


def pandas(tree):
    """Imports modin.pandas in place of pandas"""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pandas":  # import pandas (as pd) -> import modin.pandas as pd
                    alias.name, alias.asname = "modin.pandas", alias.asname or "pandas"
        elif isinstance(node, ast.ImportFrom) and node.module == "pandas":  # from pandas import DataFrame
            node.module = "modin.pandas"
    return tree
