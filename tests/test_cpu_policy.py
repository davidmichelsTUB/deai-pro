import ast
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestRegressor, VotingRegressor, BaggingRegressor
from threadpoolctl import threadpool_info

from optimizer.runtime import CpuPolicy, instrument
from optimizer.session import Session


class CpuPolicyTests(unittest.TestCase):
    def test_budget(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                CpuPolicy(value)
        with patch('optimizer.runtime.cpu_count', return_value=2):
            self.assertEqual(CpuPolicy(8).budget, 2)

    def test_actual_fit_prediction_and_restoration(self):
        X, y = make_regression(n_samples=80, n_features=4, random_state=42)
        policy = CpuPolicy(2)
        model = RandomForestRegressor(n_estimators=5, n_jobs=1, random_state=42)
        original_pools = [(p['prefix'], p['num_threads']) for p in threadpool_info()]
        policy.call(model.fit, X, y)
        self.assertEqual(model.n_jobs, 1)
        np.testing.assert_allclose(policy.call(model.predict, X), model.predict(X))
        self.assertEqual(original_pools, [(p['prefix'], p['num_threads']) for p in threadpool_info()])
        with self.assertRaises(ValueError):
            policy.call(model.fit, X, y[:5])
        self.assertEqual(model.n_jobs, 1)
        self.assertEqual(original_pools, [(p['prefix'], p['num_threads']) for p in threadpool_info()])

    def test_nested_budget(self):
        model = BaggingRegressor(estimator=RandomForestRegressor(n_jobs=1), n_jobs=-1)
        policy = CpuPolicy(2)
        def check(*args, **kwargs):
            self.assertEqual(model.n_jobs, 1)
            self.assertEqual(model.estimator.n_jobs, policy.budget)
        from types import MethodType
        check.__name__ = 'fit'
        bound = MethodType(check, model)
        policy.call(bound)
        self.assertEqual(model.n_jobs, -1)
        self.assertEqual(model.estimator.n_jobs, 1)

    def test_voting_real_fit(self):
        X, y = make_regression(n_samples=50, n_features=3, random_state=0)
        model = VotingRegressor([('a', RandomForestRegressor(n_estimators=2, n_jobs=1, random_state=0))], n_jobs=-1)
        policy = CpuPolicy(2)
        policy.call(model.fit, X, y)
        self.assertEqual(model.n_jobs, -1)
        self.assertEqual(model.estimators_[0].n_jobs, policy.budget)
        policy.call(model.predict, X)

    def test_native_train_alias_and_dictionary_unchanged(self):
        import lightgbm as lgb
        X, y = make_regression(n_samples=50, n_features=3, random_state=0)
        params = dict(objective='regression', verbosity=-1, n_jobs=1)
        namespace = dict(X=X, y=y, params=params, __cpu_policy_call__=CpuPolicy(2).call)
        source = 'from lightgbm import train as train_alias\nimport lightgbm as lgb\nmodel = train_alias(params, lgb.Dataset(X, label=y), num_boost_round=2)\npred = model.predict(X)'
        exec(compile(instrument(ast.parse(source)), '<test>', 'exec'), namespace)
        self.assertEqual(params['n_jobs'], 1)
        self.assertNotIn('num_threads', params)
        self.assertEqual(len(namespace['pred']), 50)

    def test_all_native_estimators(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
        from catboost import CatBoostClassifier
        X, y = make_classification(n_samples=80, n_features=5, random_state=42)
        models = [HistGradientBoostingClassifier(max_iter=2),
                  LGBMClassifier(n_estimators=2, n_jobs=1, verbosity=-1),
                  XGBClassifier(n_estimators=2, n_jobs=1),
                  CatBoostClassifier(iterations=2, thread_count=1, verbose=False, allow_writing_files=False)]
        policy = CpuPolicy(2)
        for model in models:
            with self.subTest(model=type(model).__name__):
                policy.call(model.fit, X, y)
                self.assertEqual(len(policy.call(model.predict, X)), len(y))
                if 'n_jobs' in model.get_params():
                    self.assertEqual(model.get_params()['n_jobs'], 1)

    def test_fitted_clone_budget_changes_are_scoped(self):
        from types import MethodType
        X, y = make_regression(n_samples=30, n_features=3, random_state=0)
        model = VotingRegressor([('a', RandomForestRegressor(n_estimators=2, n_jobs=1))])
        CpuPolicy(2).call(model.fit, X, y)
        original = model.estimators_[0].n_jobs
        def check(self, X):
            self_test.assertEqual(self.estimators_[0].n_jobs, 1)
            self_test.assertTrue(all(p['num_threads'] == 1 for p in threadpool_info()))
        self_test = self
        check.__name__ = 'predict'
        CpuPolicy(1).call(MethodType(check, model), X)
        self.assertEqual(model.estimators_[0].n_jobs, original)

    def test_instrument_does_not_mutate_input(self):
        tree = ast.parse('thing.fit(X)')
        before = ast.dump(tree)
        self.assertEqual(ast.dump(instrument(tree)), ast.dump(instrument(tree)))
        self.assertEqual(ast.dump(tree), before)

    def test_native_xgboost_train(self):
        import xgboost as xgb
        X, y = make_regression(n_samples=30, n_features=3, random_state=0)
        params = dict(nthread=1, max_depth=2)
        model = CpuPolicy(2).call(xgb.train, params, xgb.DMatrix(X, label=y), num_boost_round=2)
        self.assertEqual(params['nthread'], 1)
        self.assertEqual(len(model.predict(xgb.DMatrix(X))), 30)

    def test_unrelated_fit_and_session_cleanup(self):
        import sys
        policy = CpuPolicy(2)
        class Other:
            def fit(self, n_jobs=99):
                return n_jobs
        self.assertEqual(policy.call(Other().fit), 99)
        before = sys.path.copy()
        session = Session(cpu_budget=2)
        with self.assertRaises(RuntimeError):
            session.run(ast.parse('raise RuntimeError("test")'), '/tmp/example.py')
        self.assertEqual(sys.path, before)


if __name__ == '__main__':
    unittest.main()
