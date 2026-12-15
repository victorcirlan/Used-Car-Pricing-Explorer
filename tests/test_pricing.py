from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
TAB_KEY = "Explorer_tab"
NUMERIC_FEATURES = ["vehicle_age", "odometer"]
CATEGORICAL_FEATURES = ["manufacturer", "state", "model", "condition"]
OTHER_MODEL = "Other / unknown model"
MODEL_REFERENCE = "Manufacturer's reference model"
LINEAR_MODEL = "Log-price linear regression"
NONLINEAR_MODEL = "Histogram gradient boosting regression"


class PricingExplorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st.cache_resource.clear()
        cls.app = AppTest.from_file(str(APP_PATH), default_timeout=120)
        cls.app.session_state[TAB_KEY] = "Price Prediction"

        with (
            patch("sklearn.model_selection.train_test_split", wraps=train_test_split) as split,
            patch.object(TransformedTargetRegressor, "fit", autospec=True,
                         side_effect=TransformedTargetRegressor.fit) as linear_fit,
            patch.object(HistGradientBoostingRegressor, "fit", autospec=True,
                         side_effect=HistGradientBoostingRegressor.fit) as tree_fit,
            patch.object(OrdinalEncoder, "fit", autospec=True,
                         side_effect=OrdinalEncoder.fit) as encoder_fit,
        ):
            cls.market = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
            split.assert_not_called()
            cls.app.run()
            if cls.app.exception:
                raise AssertionError([error.message for error in cls.app.exception])
            split.assert_called_once()
            linear_fit.assert_called_once()
            tree_fit.assert_called_once()
            cls.features, cls.target = split.call_args.args
            cls.linear, cls.linear_x_train, cls.linear_y_train = linear_fit.call_args.args[:3]
            cls.tree, cls.tree_x_train, cls.tree_y_train = tree_fit.call_args.args[:3]
            # Gradient boosting may also fit an internal encoder on an array.
            (input_encoder_call,) = [call for call in encoder_fit.call_args_list
                                     if isinstance(call.args[1], pd.DataFrame)]
            cls.tree_encoder, cls.encoder_x_train = input_encoder_call.args[:2]
        raw_training = cls.features.loc[cls.linear_x_train.index]
        mappings = pd.DataFrame({
            "manufacturer": raw_training["manufacturer"],
            "model": cls.normalized_names(raw_training),
            "encoded": cls.linear_x_train["model"],
        })
        cls.named_model_encodings = (mappings[mappings["encoded"].ne(MODEL_REFERENCE)]
                                     .drop_duplicates().set_index(["manufacturer", "model"])["encoded"])
        cls.metrics = cls.app.tabs[5].dataframe[0].value.set_index("Model")

    @staticmethod
    def normalized_names(listings):
        return listings["model"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()

    def encode_model(self, listings):
        keys = pd.MultiIndex.from_arrays([listings["manufacturer"], self.normalized_names(listings)])
        labels = self.named_model_encodings.reindex(keys).fillna(MODEL_REFERENCE)
        return listings.assign(model=labels.to_numpy())

    def tree_features(self, listings):
        return np.column_stack([
            listings[NUMERIC_FEATURES],
            self.tree_encoder.transform(listings[CATEGORICAL_FEATURES]),
        ])

    def test_shared_split_and_training_only_preprocessing(self):
        self.assertEqual(self.features.columns.tolist(), NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        self.assertEqual(self.target.name, "price")
        x_train, x_test, y_train, y_test = train_test_split(
            self.features, self.target, test_size=0.20, random_state=42
        )
        self.assertTrue(x_train.index.intersection(x_test.index).empty)
        pd.testing.assert_frame_equal(self.linear_x_train, self.encode_model(x_train))
        pd.testing.assert_series_equal(self.linear_y_train, y_train)
        pd.testing.assert_frame_equal(self.encoder_x_train, self.linear_x_train[CATEGORICAL_FEATURES])
        np.testing.assert_allclose(self.tree_x_train, self.tree_features(self.linear_x_train))
        pd.testing.assert_series_equal(self.tree_y_train, y_train)

        linear_encoder = self.linear.regressor_[0].named_transformers_["categories"]
        for i, feature in enumerate(CATEGORICAL_FEATURES):
            expected = sorted(self.linear_x_train[feature].unique())
            np.testing.assert_array_equal(linear_encoder.categories_[i], expected)
            np.testing.assert_array_equal(self.tree_encoder.categories_[i], expected)
            reference = linear_encoder.categories_[i][linear_encoder.drop_idx_[i]]
            expected_reference = MODEL_REFERENCE if feature == "model" else x_train[feature].value_counts().index[0]
            self.assertEqual(reference, expected_reference)

        named_counts = x_train.assign(model=self.normalized_names(x_train)).value_counts(["manufacturer", "model"])
        self.assertTrue(named_counts.loc[self.named_model_encodings.index].ge(20).all())
        self.assertLessEqual(self.named_model_encodings.size, 240)
        reference_makes = self.linear_x_train.loc[self.linear_x_train["model"].eq(MODEL_REFERENCE), "manufacturer"]
        self.assertEqual(set(reference_makes), set(x_train["manufacturer"]))

        encoded_test = self.encode_model(x_test)
        predicted = {
            LINEAR_MODEL: self.linear.predict(encoded_test),
            NONLINEAR_MODEL: self.tree.predict(self.tree_features(encoded_test)),
        }
        for name, estimates in predicted.items():
            residual = y_test - estimates
            self.assertAlmostEqual(self.metrics.loc[name, "MAE"], residual.abs().mean())
            self.assertAlmostEqual(self.metrics.loc[name, "RMSE"], np.sqrt(residual.pow(2).mean()))
            self.assertAlmostEqual(self.metrics.loc[name, "R^2"],
                                   1 - residual.pow(2).sum() / (y_test - y_test.mean()).pow(2).sum())

        chart_rows = y_test.sample(n=min(len(y_test), 1_500), random_state=42).index
        charts = self.app.tabs[5].get("vega_lite_chart")
        for estimates, chart in zip(predicted.values(), charts, strict=True):
            datasets = [convert_arrow_bytes_to_pandas_df(dataset.data.data) for dataset in chart.proto.datasets]
            sample = next(dataset for dataset in datasets if len(dataset) == len(chart_rows))
            np.testing.assert_array_equal(sample["Actual asking price"], y_test.loc[chart_rows])
            np.testing.assert_allclose(sample["Predicted asking price"], pd.Series(estimates, index=x_test.index).loc[chart_rows])

    def test_linear_percentages_match_prediction_ratios(self):
        analysis = AppTest.from_file(str(APP_PATH), default_timeout=120)
        analysis.session_state[TAB_KEY] = "Regression Analysis"
        analysis.run()
        self.assertFalse(analysis.exception)
        numeric, manufacturers, states, conditions, _, _ = [table.value for table in analysis.tabs[6].dataframe]

        listing = self.features.iloc[[0]].assign(model=MODEL_REFERENCE)
        baseline = self.linear.predict(listing)[0]
        for i, (feature, step) in enumerate((("vehicle_age", 1), ("odometer", 10_000))):
            comparison = listing.assign(**{feature: listing[feature] + step})
            observed = 100 * (self.linear.predict(comparison)[0] / baseline - 1)
            self.assertAlmostEqual(numeric.loc[i, "Adjusted difference (%)"], observed)
        for feature, effects in zip(("manufacturer", "state", "condition"), (manufacturers, states, conditions)):
            reference, other = effects.iloc[0], effects.iloc[1]
            self.assertEqual(reference["Log-price coefficient"], 0)
            reference_price = self.linear.predict(listing.assign(**{feature: reference[feature.title()]}))[0]
            other_price = self.linear.predict(listing.assign(**{feature: other[feature.title()]}))[0]
            self.assertAlmostEqual(other["Adjusted difference (%)"], 100 * (other_price / reference_price - 1))

        # Select a make with a named model and compare the reported offset with the fitted model.
        manufacturer = self.named_model_encodings.index[0][0]
        analysis.tabs[6].selectbox[0].set_value(manufacturer).run()
        models = analysis.tabs[6].dataframe[-2].value
        reference, other = models.iloc[0], models.iloc[1]
        self.assertEqual(reference["Log-price coefficient"], 0)
        vehicle = listing.assign(manufacturer=manufacturer)
        reference_price = self.linear.predict(vehicle)[0]
        other_vehicle = self.encode_model(vehicle.assign(model=other["Vehicle model"]))
        other_price = self.linear.predict(other_vehicle)[0]
        self.assertAlmostEqual(other["Adjusted difference (%)"], 100 * (other_price / reference_price - 1))

    def test_tabs_form_and_cache_with_empty_sidebar_filters(self):
        self.assertFalse(self.market.exception)
        self.assertEqual([tab.label for tab in self.market.tabs], [
            "Market Overview", "Price & Vehicle Age", "Interactive Explorer", "Statistical Analysis",
            "Limitations & Insights", "Price Prediction", "Regression Analysis",
        ])
        self.assertFalse(self.market.tabs[5].dataframe)
        self.assertFalse(self.market.tabs[6].dataframe)
        initial_metrics = self.app.tabs[5].dataframe[0].value
        self.assertEqual(len(self.app.tabs[5].get("vega_lite_chart")), 2)

        with patch("sklearn.model_selection.train_test_split", wraps=train_test_split) as split:
            self.app.sidebar.multiselect[0].set_value([]).run()
            self.assertFalse(self.app.exception)
            self.assertTrue(self.app.tabs[0].info)
            prediction = self.app.tabs[5]
            pd.testing.assert_frame_equal(initial_metrics, prediction.dataframe[0].value)

            manufacturer = self.named_model_encodings.index[-1][0]
            prediction.selectbox[0].set_value(manufacturer).run()
            prediction = self.app.tabs[5]
            widgets = {widget.label: widget for widget in prediction.selectbox}
            model = next(option for option in widgets["Vehicle model"].options
                         if (manufacturer, option) in self.named_model_encodings.index)
            self.assertIn(OTHER_MODEL, widgets["Vehicle model"].options)
            condition = widgets["Condition"].options[0]
            state = widgets["State"].options[-1]
            widgets["Vehicle model"].set_value(model)
            widgets["Condition"].set_value(condition)
            widgets["State"].set_value(state)
            age, mileage = self.linear_x_train[NUMERIC_FEATURES].min().astype(int).tolist()
            prediction.number_input[0].set_value(age)
            prediction.number_input[1].set_value(mileage)
            prediction.button[0].click().run()
            self.assertFalse(self.app.exception)
            listing = self.encode_model(pd.DataFrame({
                "vehicle_age": [age], "odometer": [mileage], "manufacturer": [manufacturer], "state": [state],
                "model": [model], "condition": [condition],
            }))
            estimates = {
                LINEAR_MODEL: self.linear.predict(listing)[0],
                NONLINEAR_MODEL: self.tree.predict(self.tree_features(listing))[0],
            }
            self.assertEqual({metric.label: metric.value for metric in self.app.tabs[5].metric},
                             {name: f"${price:,.0f}" for name, price in estimates.items()})

            self.app.session_state[TAB_KEY] = "Regression Analysis"
            self.app.run()
            self.assertFalse(self.app.exception)
            regression = self.app.tabs[6]
            self.assertIn("Causal effects", regression.markdown[0].value)
            pd.testing.assert_frame_equal(initial_metrics, regression.dataframe[-1].value)
            split.assert_not_called()
