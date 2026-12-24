import io
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules.baseline_models import FeatureScreen, split_data, train_models
from modules.data_questions import compute_summary
from modules.datasets import MAX_COLUMNS, MAX_ROWS, SAMPLE_TARGET, load_dataset, sample_dataset
from modules.script_generator import generate_preprocessing_script

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class DatasetTests(unittest.TestCase):
    def test_csv_and_excel_import(self):
        input_frame = pd.DataFrame({"name": ["Café"], "amount": [6]})
        csv = input_frame.to_csv(index=False).encode("cp1252")
        pd.testing.assert_frame_equal(load_dataset(csv, "DATA.CSV"), input_frame)
        with io.BytesIO() as workbook:
            input_frame.to_excel(workbook, index=False)
            pd.testing.assert_frame_equal(load_dataset(workbook.getvalue(), "data.xlsx"), input_frame)

    def test_limits_reject_input_without_silent_truncation(self):
        columns = ",".join(f"col{i}" for i in range(MAX_COLUMNS + 1))
        with self.assertRaisesRegex(ValueError, "columns"):
            load_dataset(columns.encode(), "wide.csv")
        with self.assertRaisesRegex(ValueError, "row limit"):
            load_dataset(b"number\n" + b"1\n" * (MAX_ROWS + 1), "long.csv")

    def test_grouped_query_returns_computed_evidence(self):
        df = pd.DataFrame({"channel": ["web", "store", "web"], "price": [3, 12, 5]})
        table, groups = compute_summary(df, "Average", "price", "channel")
        self.assertEqual(dict(zip(table["Group"], table["Average"])), {"store": 12.0, "web": 4.0})
        self.assertEqual(groups, 2)

    def test_export_splits_before_fitting_and_supports_quoted_columns(self):
        script = generate_preprocessing_script("sample.xlsx", "target's label", ["user's id"])
        compile(script, "preprocessing.py", "exec")
        self.assertLess(script.index("train_test_split("), script.index("fit_transform("))


class BenchmarkTests(unittest.TestCase):
    def test_training_screen_excludes_recoded_target_and_preserves_unique_numeric(self):
        X = pd.DataFrame({"copy": [0] * 5 + [1] * 5, "signal": np.arange(10)})
        y = pd.Series(["first"] * 5 + ["second"] * 5)
        screened = FeatureScreen().fit(X, y)
        self.assertEqual(screened.target_copies_, ["copy"])
        self.assertEqual(screened.transform(X).columns.tolist(), ["signal"])

    def test_sample_evaluates_only_selected_model_and_dummy_on_holdout(self):
        result = train_models(sample_dataset(), SAMPLE_TARGET)
        scores = result["results"]
        evaluated = {name for name, score in scores.items() if "Macro F1" in score}
        self.assertEqual(evaluated, {result["winner"], result["baseline"]})
        self.assertEqual(result["n_test"], result["confusion_matrix"].to_numpy().sum())
        self.assertGreater(scores[result["winner"]]["Macro F1"], scores[result["baseline"]]["Macro F1"])

    def test_large_data_uses_bounded_disjoint_partitions_with_rare_labels(self):
        count = 15_000
        frame = pd.DataFrame({"signal": range(count), "target": ["common"] * (count - 5) + ["rare"] * 5})
        X_train, X_test, y_train, y_test, available = split_data(frame, "target", ["signal"], "classification")
        self.assertEqual(available, count)
        self.assertEqual(len(X_train) + len(X_test), 12_000)
        self.assertTrue(set(X_train.index).isdisjoint(X_test.index))
        self.assertIn("rare", y_train.values)
        self.assertIn("rare", y_test.values)

    def test_regression_supports_numeric_and_unseen_categorical_values(self):
        rng = np.random.default_rng(42)
        signal = rng.normal(size=200)
        frame = pd.DataFrame({"signal": signal, "category": [f"category-{i}" for i in range(200)],
                              "target": 4 * signal + rng.normal(scale=0.2, size=200)})
        result = train_models(frame, "target", task="regression")
        metrics = result["results"]
        self.assertLess(metrics[result["winner"]]["MAE"], metrics[result["baseline"]]["MAE"])


class AppTests(unittest.TestCase):
    def test_explorer_renders_heatmap_and_refreshes_with_selected_columns(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        contents = b"sales,discount,part_a,part_b\n1,4,7,\n2,3,8,\n3,2,,9\n4,1,,10\n"
        app.file_uploader[0].set_value(("correlation.csv", contents, "text/csv")).run()
        app.switch_page("pages/1_EDA.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[-1].value.loc["sales", "discount"], -1)
        self.assertTrue(pd.isna(app.dataframe[-1].value.loc["part_a", "part_b"]))
        app.multiselect[0].set_value(["discount", "sales"]).run()
        self.assertFalse(app.exception)
        spec = json.loads(app.get("vega_lite_chart")[-1].proto.spec)
        tiles = spec["layer"][0]
        self.assertEqual(tiles["mark"]["type"], "rect")
        self.assertEqual(tiles["encoding"]["x"]["sort"], ["discount", "sales"])
        self.assertEqual(tiles["encoding"]["color"]["condition"]["scale"]["domain"], [-1, 0, 1])
        self.assertEqual(app.dataframe[-1].value.shape, (2, 2))

    def test_sample_runs_all_pages_and_close_clears_results(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        next(button for button in app.button if button.label == "Load sample dataset").click().run()
        self.assertEqual(app.metric[0].value, "569")
        for path in (
            "pages/1_EDA.py", "pages/2_ML_Readiness.py", "pages/3_Baseline_Models.py",
            "pages/4_AI_Narrative.py", "pages/5_Chat.py", "pages/Processing_Script.py",
        ):
            app.switch_page(path).run()
            self.assertFalse(app.exception, path)
            if path.endswith("3_Baseline_Models.py"):
                next(button for button in app.button if button.label == "Run benchmark").click().run()
                self.assertFalse(app.error)
                self.assertTrue(app.session_state["train_result"])
            if path.endswith("5_Chat.py"):
                next(button for button in app.button if button.label == "Calculate").click().run()
                self.assertEqual(app.dataframe[0].value.iloc[0, 0], 569)
        next(button for button in app.button if button.label == "Close dataset").click().run()
        self.assertNotIn("vektor_data", app.session_state)
        self.assertNotIn("train_result", app.session_state)
        self.assertNotIn("computed_evidence", app.session_state)

    def test_new_upload_replaces_data_and_discards_derived_state(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        app.file_uploader[0].set_value(("first.csv", b"col,value\nx,1\ny,2\n", "text/csv")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["dataset_name"], "first.csv")
        app.session_state["train_result"] = {"obsolete": True}
        app.session_state["ai_narrative"] = "obsolete"
        app.session_state["chat_history"] = [{"role": "user", "content": "obsolete"}]
        app.session_state["computed_evidence"] = "obsolete"
        app.file_uploader[0].set_value(("second.csv", b"col,value\na,10\nb,20\nc,30\n", "text/csv")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["dataset_name"], "second.csv")
        self.assertEqual(app.metric[0].value, "3")
        for key in ("train_result", "ai_narrative", "chat_history", "computed_evidence"):
            self.assertNotIn(key, app.session_state)


class GroqTests(unittest.TestCase):
    def test_report_falls_back_and_displays_successful_model(self):
        from unittest.mock import Mock, patch

        from modules.groq_client import generate_narrative

        models = Mock()
        models.json.return_value = {"data": [{"id": "llama-3.1-8b-instant"}, {"id": "llama-3.3-70b-versatile"}]}
        first = Mock(status_code=404, text="Unavailable")
        first.json.return_value = {"error": {"message": "Unavailable"}}
        second = Mock(status_code=200)
        second.json.return_value = {"choices": [{"message": {"content": "Computed report."}}]}
        with patch("modules.groq_client.requests.get", return_value=models), patch(
            "modules.groq_client.requests.post", side_effect=[first, second],
        ) as post:
            report, model = generate_narrative("test-token", "569 rows")
        self.assertEqual((report, model), ("Computed report.", "llama-3.3-70b-versatile"))
        self.assertEqual(post.call_count, 2)


class ReviewRegressionTests(unittest.TestCase):
    def test_identifier_survives_exact_row_duplicates(self):
        from modules.datasets import profile_dataset

        frame = pd.DataFrame({"order_id": [1, 2, 3, 3], "amount": [20, 21, 22, 22]})
        result = profile_dataset(frame)
        self.assertEqual(result["id_cols"], ["order_id"])
        self.assertEqual(result["n_dupes"], 1)

    def test_all_missing_sum_and_literal_group_label(self):
        frame = pd.DataFrame({"group": ["A", "(missing)", None], "amount": [5.0, 0.0, np.nan]})
        table, count = compute_summary(frame, "Sum", "amount", "group")
        self.assertEqual(count, 3)
        self.assertEqual(table.loc[table["Group"].eq("(missing)"), "Sum"].item(), 0)
        self.assertTrue(pd.isna(table.loc[table["Group"].isna(), "Sum"].item()))
        empty, _ = compute_summary(frame.iloc[[-1]], "Sum", "amount")
        self.assertTrue(pd.isna(empty["Sum"].item()))

    def test_feature_screen_removes_noisy_recoding_and_keeps_ordinary_signal(self):
        target = pd.Series(np.repeat(["no", "yes"], 100))
        proxy = np.repeat(["kept", "refunded"], 100)
        proxy[[0, 1, 100, 101]] = ["refunded", "refunded", "kept", "kept"]
        ordinary = proxy.copy()
        ordinary[10:30] = "refunded"
        frame = pd.DataFrame({"proxy": proxy, "ordinary": ordinary})
        screen = FeatureScreen().fit(frame, target)
        self.assertEqual(screen.target_copies_, ["proxy"])
        self.assertEqual(screen.feature_names_, ["ordinary"])

    def test_holdout_and_cv_keep_matching_predictors_together(self):
        from modules.baseline_models import _training_folds

        frame = pd.DataFrame({"signal": np.repeat(np.arange(40), 2), "label": ["no", "yes"] * 40})
        X_train, X_test, y_train, _, _ = split_data(frame, "label", ["signal"], "classification")
        self.assertTrue(set(X_train["signal"]).isdisjoint(X_test["signal"]))
        for train, validation in _training_folds(X_train, y_train, classification=True):
            self.assertTrue(set(X_train.iloc[train]["signal"]).isdisjoint(X_train.iloc[validation]["signal"]))
            self.assertEqual(y_train.iloc[validation].nunique(), 2)

    def test_draft_benchmark_change_clears_old_outputs(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        next(button for button in app.button if button.label == "Load sample dataset").click().run()
        app.switch_page("pages/3_Baseline_Models.py").run()
        next(button for button in app.button if button.label == "Run benchmark").click().run()
        self.assertIn("train_result", app.session_state)
        app.session_state["ai_narrative"] = ("Previous result", "test")
        app.session_state["chat_history"] = [{"role": "assistant", "content": "Previous result"}]
        app.selectbox[0].select("mean radius").run()
        self.assertFalse(app.exception)
        for key in ("train_result", "ai_narrative", "chat_history"):
            self.assertNotIn(key, app.session_state)
