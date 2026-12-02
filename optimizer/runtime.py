"""CPU budgets for supported estimator operations; no global monkey-patching.

Scopes are process-wide: run concurrent pipelines in separate processes.
CatBoost retains its training thread_count because fitted CatBoost objects reject
set_params; prediction uses a per-call thread_count instead.
"""
import copy
import inspect
from contextlib import ExitStack, contextmanager

from joblib import cpu_count, parallel_config
from threadpoolctl import threadpool_limits

SUPPORTED_LIBRARIES = {"sklearn", "lightgbm", "xgboost", "catboost"}
NATIVE_LIBRARIES = {"lightgbm", "xgboost"}
THREAD_ALIASES = {"num_threads", "num_thread", "nthread", "nthreads"}
OPERATIONS = {"fit", "fit_transform", "predict", "predict_proba", "transform"}
JOBLIB_MODELS = {
    "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier",
    "ExtraTreesRegressor", "IsolationForest", "RandomTreesEmbedding",
    "BaggingClassifier", "BaggingRegressor", "KNeighborsClassifier",
    "KNeighborsRegressor",
}


def instrument(tree):
    """Bridge method and native train calls to runtime inspection, preserving aliases."""
    import ast

    tree = copy.deepcopy(tree)
    if any(isinstance(n, ast.Name) and n.id == "__cpu_policy_call__" for n in ast.walk(tree)):
        raise ValueError("Pipeline uses reserved name __cpu_policy_call__")
    train_names = {"train"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"lightgbm", "xgboost"}:
            train_names.update(a.asname or a.name for a in node.names if a.name == "train")

    class Calls(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            method = isinstance(node.func, ast.Attribute) and node.func.attr in OPERATIONS | {"train"}
            native = isinstance(node.func, ast.Name) and node.func.id in train_names
            if method or native:
                return ast.copy_location(ast.Call(
                    func=ast.Name(id="__cpu_policy_call__", ctx=ast.Load()),
                    args=[node.func, *node.args], keywords=node.keywords), node)
            return node

    return ast.fix_missing_locations(Calls().visit(tree))


def _estimator_library(estimator):
    return type(estimator).__module__.split(".")[0]


def _is_joblib_model(estimator):
    return (
        type(estimator).__name__ in JOBLIB_MODELS
        and type(estimator).__module__.startswith("sklearn.")
    )


def _uses_openmp(estimator):
    return (
        _estimator_library(estimator) in NATIVE_LIBRARIES
        or type(estimator).__name__.startswith("HistGradientBoosting")
    )


def _collect_estimators(owner):
    """Find constructor templates and fitted clones, visiting each object once."""
    nodes = []
    seen = set()

    def collect(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                collect(item)
        elif hasattr(value, "get_params") and id(value) not in seen:
            seen.add(id(value))
            nodes.append(value)
            for child in value.get_params(deep=False).values():
                collect(child)
            # Voting/Bagging/forests keep fitted clones outside get_params.
            fitted = getattr(value, "estimators_", None)
            if hasattr(fitted, "ravel"):
                fitted = fitted.ravel().tolist()
            collect(fitted)
            collect(getattr(value, "estimator_", None))

    collect(owner)
    return nodes


class CpuPolicy:
    def __init__(self, budget):
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError("CPU budget must be a positive integer")
        self.requested = budget
        self.available = cpu_count()
        self.budget = min(budget, self.available)
        self.events = []

    def call(self, function, /, *args, **kwargs):
        """Dispatch an intercepted operation to its library-specific adapter."""
        owner = getattr(function, "__self__", None)
        library = (
            _estimator_library(owner) if owner is not None
            else getattr(function, "__module__", "").split(".")[0]
        )
        operation = getattr(function, "__name__", "")

        if owner is None and operation == "train" and library in NATIVE_LIBRARIES:
            return self._call_native_train(function, library, args, kwargs)
        if operation not in OPERATIONS or library not in SUPPORTED_LIBRARIES:
            if operation in {"fit", "fit_transform"}:
                self._record(type(owner).__name__, operation, "unsupported", None)
            return function(*args, **kwargs)
        if library == "catboost":
            return self._call_catboost(function, owner, operation, args, kwargs)
        if not hasattr(owner, "get_params"):
            return self._call_booster(function, owner, library, operation, args, kwargs)
        return self._call_estimator(function, owner, operation, args, kwargs)

    def _call_native_train(self, function, library, args, kwargs):
        """Configure native LightGBM/XGBoost training without changing caller data."""
        bound = inspect.signature(function).bind(*args, **kwargs)
        params = dict(bound.arguments["params"])
        aliases = (
            THREAD_ALIASES | {"n_jobs"} if library == "lightgbm"
            else {"nthread", "n_jobs"}
        )
        params = {key: value for key, value in params.items() if key not in aliases}
        parameter = "num_threads" if library == "lightgbm" else "nthread"
        params[parameter] = self.budget
        bound.arguments["params"] = params
        self._record(library, "train", "native", self.budget)
        with self._native_scope(self.budget):
            return function(*bound.args, **bound.kwargs)

    def _call_catboost(self, function, owner, operation, args, kwargs):
        """Keep CatBoost's training setting; pass prediction limits per call."""
        self._record(
            type(owner).__name__, operation,
            "native (training setting retained)", self.budget,
        )
        if operation in {"fit", "fit_transform"}:
            if not owner.is_fitted():
                owner.set_params(thread_count=self.budget)
            elif owner.get_params().get("thread_count") != self.budget:
                raise ValueError("Cannot change CPU budget on an already fitted CatBoost model")
        else:
            bound = inspect.signature(function).bind(*args, **kwargs)
            bound.arguments["thread_count"] = self.budget
            args, kwargs = bound.args, bound.kwargs
        with self._native_scope(self.budget):
            return function(*args, **kwargs)

    def _call_booster(self, function, owner, library, operation, args, kwargs):
        """Handle objects without sklearn's get_params/set_params interface."""
        if library == "lightgbm" and operation == "predict":
            kwargs = dict(kwargs, num_threads=self.budget)
            self._record(type(owner).__name__, operation, "native", self.budget)
            with self._native_scope(self.budget):
                return function(*args, **kwargs)
        self._record(type(owner).__name__, operation, "unsupported", None)
        return function(*args, **kwargs)

    def _call_estimator(self, function, owner, operation, args, kwargs):
        """Select one parallel layer for the complete estimator tree."""
        nodes = _collect_estimators(owner)
        uses_joblib = any(_is_joblib_model(model) for model in nodes)
        native_threads = 1 if uses_joblib else self.budget
        layer = "joblib" if uses_joblib else "native"
        native_api = "openmp" if any(_uses_openmp(model) for model in nodes) else "blas"
        self._record(type(owner).__name__, operation, layer, native_threads)
        with self._estimator_scope(nodes, native_threads, native_api):
            return function(*args, **kwargs)

    def _parameter_updates(self, model, native_threads):
        """Allocate workers to parallel leaves while keeping orchestration serial."""
        params = model.get_params(deep=False)
        library = _estimator_library(model)
        if library not in SUPPORTED_LIBRARIES:
            return {}
        if library == "catboost":
            raise ValueError("Nested CatBoost requires a dedicated adapter; run it separately")

        children = [
            value for value in model.get_params(deep=True).values()
            if hasattr(value, "get_params")
        ]
        parallel_leaf = _is_joblib_model(model) and not any(
            _is_joblib_model(child) for child in children
        )
        updates = {}
        if "n_jobs" in params:
            if parallel_leaf:
                updates["n_jobs"] = self.budget
            elif library in NATIVE_LIBRARIES:
                updates["n_jobs"] = native_threads
            else:
                updates["n_jobs"] = 1
        if library in NATIVE_LIBRARIES:
            updates.update({alias: native_threads for alias in THREAD_ALIASES & params.keys()})
        return updates

    @contextmanager
    def _estimator_scope(self, nodes, native_threads, native_api):
        """Restore estimator parameters and thread controls on success or failure."""
        with ExitStack() as stack:
            for model in nodes:
                updates = self._parameter_updates(model, native_threads)
                if updates:
                    stack.enter_context(self._parameters(model, updates))
            # Threads share scoped native limits; spawned processes would not.
            stack.enter_context(parallel_config(backend="threading", n_jobs=1))
            stack.enter_context(self._native_scope(native_threads, native_api))
            yield

    @contextmanager
    def _parameters(self, estimator, updates):
        original = estimator.get_params(deep=True)
        changes = {key: value for key, value in updates.items() if original[key] != value}
        try:
            if changes:
                estimator.set_params(**changes)
            yield
        finally:
            if changes:
                estimator.set_params(**{key: original[key] for key in changes})

    @contextmanager
    def _native_scope(self, threads, api="openmp"):
        # Give one native parallel layer the budget, keeping nested pools serial.
        with threadpool_limits(limits=1), threadpool_limits(limits=threads, user_api=api):
            yield

    def _record(self, model, operation, layer, native_threads):
        self.events.append({
            "model": model,
            "operation": operation,
            "layer": layer,
            "requested": self.requested,
            "budget": self.budget,
            "native_threads": native_threads,
        })
