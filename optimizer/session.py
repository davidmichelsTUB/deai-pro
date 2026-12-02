import gc
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path


class Session:
    """Runs pipelines one after another in this Python process"""

    def __init__(self, cpu_budget=None):
        from optimizer.runtime import CpuPolicy
        self.cpu_policy = CpuPolicy(cpu_budget) if cpu_budget is not None else None
        self.cache = {}  # later: results shared between pipelines (feature cache)

    def run(self, tree, path):
        """Run the code of one pipeline and return its printed lines"""
        path = Path(path)
        namespace = {"__name__": "__main__", "__file__": str(path)}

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
                exec(compile(tree, str(path), "exec"), namespace)
        finally:
            sys.path[:] = old_sys_path
            namespace.clear()
            gc.collect()
        return output.getvalue().splitlines(keepends=True)
