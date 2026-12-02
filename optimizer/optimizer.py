import ast

from optimizer.backend.pandas import pandas
from optimizer.backend.xgboost_cuda import xgboost_cuda
from optimizer.normalize.unwrap_main import unwrap_main
from optimizer.optimize.n_jobs import n_jobs
from optimizer.prefix_cache import prefix_cache

# Order of stages important
STAGES = {
    "normalize": [unwrap_main],             # same shape for every pipeline
    "optimize": [n_jobs],                   # intra pipeline optimizations (later: CSE, caching)
    "backend": [xgboost_cuda, pandas],      # intra pipeline backend change (e.g. pandas -> polars)
    "reuse": [prefix_cache],                # inter pipeline: resume from the state of earlier pipelines
}


class CodeOptimizer:
    """Parses the source code of a pipeline and applies the chosen rules, stage by stage"""

    def __init__(self, names):
        wanted = set(names)
        # the chosen rules, in stage order
        self.rules = []
        for rules in STAGES.values():
            for rule in rules:
                if rule.__name__ in wanted:
                    self.rules.append(rule)
                    wanted.discard(rule.__name__)
        if wanted:
            raise ValueError(f"unknown rules {sorted(wanted)}")

    def __call__(self, source):
        tree = ast.parse(source)
        for rule in self.rules:
            tree = rule(tree)
        return ast.fix_missing_locations(tree)  # new nodes from the rules get line numbers
