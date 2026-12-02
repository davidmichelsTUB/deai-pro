import ast
import io
import sys
import types
import unittest
from contextlib import redirect_stderr

from optimizer.optimizer import CodeOptimizer
from optimizer.prefix_cache import PrefixCache, split_into_statements
from optimizer.session import Session


def prefix_ids(source, path="/tmp/pipeline_a.py"):
    """The prefix ids of the statements that make up the prefix"""
    return [step.prefix_id for step in split_into_statements(ast.parse(source), path) if step.in_prefix]


class RuleTests(unittest.TestCase):
    def test_the_rule_turns_the_cache_on_without_changing_the_code(self):
        source = "import pandas as pd\ndef main():\n    frame = pd.DataFrame()\nif __name__ == '__main__':\n    main()\n"
        with_cache = CodeOptimizer(["unwrap_main", "prefix_cache"])
        self.assertEqual([rule.__name__ for rule in with_cache.rules], ["unwrap_main", "prefix_cache"])
        self.assertEqual(ast.dump(with_cache(source)), ast.dump(CodeOptimizer(["unwrap_main"])(source)))


class KeyTests(unittest.TestCase):
    def test_declarations_comments_and_formatting_do_not_matter(self):
        first = (
            '"""Variant A"""\n'
            "import numpy as np\n"
            "import pandas as pd\n"
            "def unused():\n"
            "    return 1\n"
            "x = np.arange(3)  # a comment\n"
            "frame = pd.DataFrame({'x': x})\n"
        )
        second = (
            '"""Variant B, with other imports and helpers"""\n'
            "import pandas as pd\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "import numpy as np\n"
            "\n"
            "def unused():\n"
            "    return 2\n"
            "x = np.arange( 3 )\n"
            "frame = pd.DataFrame({'x':x})\n"
            "model = LogisticRegression()\n"
        )
        self.assertEqual(prefix_ids(first), prefix_ids(second)[:2])

    def test_what_a_statement_reads_matters(self):
        source = "import pandas as pd\ndef load():\n    return pd.DataFrame()\nframe = load()\n"
        self.assertNotEqual(prefix_ids(source), prefix_ids(source.replace("import pandas", "import modin.pandas")))
        self.assertNotEqual(prefix_ids(source), prefix_ids(source.replace("pd.DataFrame()", "pd.DataFrame([1])")))

    def test_file_counts_as_its_folder_only_if_only_the_folder_is_used(self):
        folder = "from pathlib import Path\nroot = Path(__file__).parent / 'input'\n"
        self.assertEqual(prefix_ids(folder, "/t/pipeline_a.py"), prefix_ids(folder, "/t/pipeline_b.py"))
        self.assertNotEqual(prefix_ids(folder, "/t/pipeline_a.py"), prefix_ids(folder, "/u/pipeline_a.py"))
        name = "from pathlib import Path\nname = Path(__file__).stem\n"
        self.assertNotEqual(prefix_ids(name, "/t/pipeline_a.py"), prefix_ids(name, "/t/pipeline_b.py"))

    def test_declarations_that_need_their_place_stay_in_the_prefix(self):
        source = (
            "limit = 3\n"
            "def clip(x, top=limit):\n"  # its default value reads data
            "    return min(x, top)\n"
            "import math\n"  # re-run by every pipeline
            "math = 2\n"
            "import math\n"  # rebinds math, which a statement assigned
            "from os.path import *\n"  # binds names nobody can see
        )
        steps = split_into_statements(ast.parse(source), "/tmp/pipeline_a.py")
        self.assertEqual([step.in_prefix for step in steps], [True, True, False, True, True, True])


PREFIX = (
    '"""The same start"""\n'
    "import prefix_counter\n"
    "import numpy as np\n"
    "np.random.seed(0)\n"
    "prefix_counter.calls.append(1)\n"
    "print('loading')\n"
    "class Model:\n"
    "    seen = []\n"
    "    def predict(self, x):\n"
    "        return x * SCALE\n"
    "def helper():\n"
    "    return 'first'\n"
    "data = np.arange(3)\n"
    "model = Model()\n"
    "Model.seen.append('prefix')\n"
)
REPORT = "print(model.predict(1), isinstance(model, Model), Model.seen, helper(), data.tolist(), np.random.rand())\n"
# the first pipeline changes data in place, the second has another helper, which the prefix does not use
FIRST = PREFIX + "SCALE = 2\ndata += 10\n" + REPORT
SECOND = PREFIX.replace("'first'", "'second'") + "SCALE = 3\n" + REPORT


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.counter = types.SimpleNamespace(calls=[])
        sys.modules["prefix_counter"] = self.counter  # counts how often the prefix runs

    def tearDown(self):
        del sys.modules["prefix_counter"]

    def run_pipelines(self, session, *sources):
        return [session.run(ast.parse(source), f"/tmp/pipeline_{i}.py") for i, source in enumerate(sources)]

    def test_resuming_prints_the_same_and_runs_the_prefix_once(self):
        expected = self.run_pipelines(Session(), FIRST, SECOND)
        self.assertEqual(expected[1], ["loading\n", "3 True ['prefix'] second [0, 1, 2] 0.5488135039273248\n"])
        self.assertEqual(len(self.counter.calls), 2)
        self.counter.calls.clear()

        cache = PrefixCache(copy_interval_seconds=0)
        self.assertEqual(self.run_pipelines(Session(prefix_cache=cache), FIRST, SECOND), expected)
        self.assertEqual(len(self.counter.calls), 1)
        self.assertEqual(cache.stats["pipeline_1"].resumed_from, "pipeline_0")
        self.assertEqual(cache.stats["pipeline_1"].depth, 6)

    def test_resuming_works_with_a_cpu_budget(self):
        source = (
            "from sklearn.linear_model import LinearRegression\n"
            "model = LinearRegression().fit([[0], [1], [2]], [0, 2, 4])\n"
            "print(round(float(model.predict([[{x}]])[0]), 6))\n"
        )
        first, second = source.format(x=3), source.format(x=4)
        expected = self.run_pipelines(Session(cpu_budget=1), first, second)
        cache = PrefixCache(copy_interval_seconds=0)
        self.assertEqual(self.run_pipelines(Session(cpu_budget=1, prefix_cache=cache), first, second), expected)
        self.assertEqual(cache.stats["pipeline_1"].depth, 1)

    def test_state_that_cannot_be_copied_is_run_again(self):
        source = "import prefix_counter\nprefix_counter.calls.append(1)\nnumbers = (n for n in range(3))\nprint(sum(numbers))\n"
        cache = PrefixCache(copy_interval_seconds=0)
        with redirect_stderr(io.StringIO()) as errors:
            lines = self.run_pipelines(Session(prefix_cache=cache), source, source)
        self.assertEqual(lines, [["3\n"], ["3\n"]])
        self.assertIn("no copy", errors.getvalue())
        self.assertEqual(cache.stats["pipeline_1"].depth, 1)  # resumed after the count, before the generator
        self.assertEqual(len(self.counter.calls), 1)


class EvictionTests(unittest.TestCase):
    def test_deepest_unused_copy_goes_first_then_least_recently_used(self):
        cache = PrefixCache(copy_interval_seconds=0, max_copies=2)
        session = Session(prefix_cache=cache)

        def copies():
            return sorted((stored.pipeline, stored.depth) for stored in cache.store.copies.values())

        session.run(ast.parse("a = 1\nb = 2\nc = 3\n"), "/tmp/pipeline_0.py")
        # the copy after c pushed out the copy after b: the deepest one nobody resumed from
        self.assertEqual(copies(), [("pipeline_0", 1), ("pipeline_0", 3)])
        session.run(ast.parse("a = 1\nx = 9\n"), "/tmp/pipeline_1.py")
        self.assertEqual(cache.stats["pipeline_1"].depth, 1)
        self.assertEqual(copies(), [("pipeline_0", 1), ("pipeline_1", 2)])
        session.run(ast.parse("a = 1\nx = 9\ny = 0\n"), "/tmp/pipeline_2.py")
        self.assertEqual(cache.stats["pipeline_2"].depth, 2)
        # every copy was used, so the least recently used one (after a) made room
        self.assertEqual(copies(), [("pipeline_1", 2), ("pipeline_2", 3)])


if __name__ == "__main__":
    unittest.main()
