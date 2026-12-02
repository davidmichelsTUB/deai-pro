import gc
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path


class Session:
    """Runs pipelines one after another in this Python process"""

    def __init__(self, cpu_budget=None, prefix_cache=None):
        from optimizer.runtime import CpuPolicy
        self.cpu_policy = CpuPolicy(cpu_budget) if cpu_budget is not None else None
        self.prefix_cache = prefix_cache  # optimizer.prefix_cache.PrefixCache, shares equal prefixes between pipelines
        # one namespace for all pipelines: functions and classes from a copied prefix use it as their globals
        self.namespace = {}

    def run(self, tree, path):
        """Run the code of one pipeline and return its printed lines"""
        path = Path(path)
        namespace = self.namespace
        namespace.clear()
        namespace.update({"__name__": "__main__", "__file__": str(path)})
        source = tree  # the prefix cache takes its keys from the tree before instrument

        if self.cpu_policy is not None:
            from optimizer.runtime import instrument
            tree = instrument(tree)
            namespace["__cpu_policy_call__"] = self.cpu_policy.call
            self.cpu_policy.events.clear()
        output = io.StringIO()
        old_sys_path = sys.path.copy()
        sys.path.insert(0, str(path.resolve().parent))  # so "import settings" works
        try:
            with redirect_stdout(output):
                if self.prefix_cache is None:
                    exec(compile(tree, str(path), "exec"), namespace)
                else:
                    self.prefix_cache.run(path.stem, source, tree.body, namespace, output, str(path))
        finally:
            sys.path[:] = old_sys_path
            namespace.clear()
            gc.collect()
        return output.getvalue().splitlines(keepends=True)
