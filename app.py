from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from json import tool

import altair as alt
import kagglehub  # type: ignore[reportMissingImports]
import numpy as np  # type: ignore[reportMissingImports]
import pandas as pd  # type: ignore[reportMissingImports]
import streamlit as st  # type: ignore[reportMissingImports]
import matplotlib.pyplot as plt  # type: ignore[reportMissingImports]
import seaborn as sns  # type: ignore[reportMissingImports]

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder

st.set_page_config(
    page_title = "Used Car Pricing Explorer",
    page_icon = "🚗",
    layout = "wide"
)

st.title("Used Car Market Valuation & Pricing Explorer")
st.markdown(""" **Purpose:** This application helps budget-conscious consumers explore historical Craigslist used car asking prices and 
understand how prices vary by manufacturer, mileage, vehicle age, and state. It also provides summary statistics and correlation analysis for key variables.

**Main Questions:**
1. How are vehicle age and mileage associated with asking price?

2. How do median asking prices differ across manufacturers and states?

3. What are the summary statistics and correlations for price, mileage, and vehicle age?

4. Can a six-feature model predict the held-out asking price of a vehicle somewhat accurately?

5. How much better can the nonlinear model capture associations within the data?

**How to use:**
- Select manufacturer(s), state(s), maximum mileage, and maximum vehicle age using the sidebar filters. 
The application will update the visualizations and statistics based on your selections.
Open **Price Prediction** or **Regression Analysis** to explore models fitted to the full cleaned dataset.
""")

@st.cache_data(ttl="1d")
def load_clean_data():
    path = kagglehub.dataset_download('austinreese/craigslist-carstrucks-data')
    data = pd.read_csv(f'{path}/vehicles.csv')
    cleaning_counts = [('Original imported dataset', len(data))]

    columns_to_drop = ['id', 'url', 'region_url', 'VIN', 'image_url', 'description', 'county', 'lat', 'long']
    data = data.drop(columns = [col for col in columns_to_drop if col in data.columns], errors = 'ignore')
    data['posting_date'] = pd.to_datetime(data['posting_date'], errors = 'coerce', utc = True)
    data = data.dropna(subset = ['price', 'year', 'odometer', 'manufacturer', 'posting_date'])
    cleaning_counts.append(('After removing missing records', len(data)))


    current_year = date.today().year
    
    data = data[
        (data['price'] >= 999) &
        (data['price'] <= 100000) &
        (data['odometer'] >= 1250) &
        (data['odometer'] <= 500000) &
        (data['year'] >= 1950) &
        (data['year'] <= current_year)
    ].copy()

    cleaning_counts.append(('After applying price, odometer, and year filters', len(data)))

    data.loc[:, 'manufacturer'] = data['manufacturer'].astype('string').str.strip().str.title()

    data.loc[:, 'state'] = (
        data['state'].astype('string').str.strip().str.upper().fillna('UNKNOWN')
    )

    for column in ['condition', 'transmission']:
        if column in data.columns:
            data.loc[:, column] = data[column].fillna('Unknown').astype('string').str.strip().str.title()

    data.loc[:, 'vehicle_age'] = (
        data['posting_date'].dt.year - data['year']
    )
    data = data[data['vehicle_age'].between(0, 100)].copy()
    cleaning_counts.append(('After filtering by vehicle age', len(data)))
    
    data =  data.drop_duplicates(subset = ['price', 'vehicle_age', 'year', 'odometer', 'manufacturer', 'model'])
    cleaning_counts.append(('After removing duplicates', len(data)))

    cleaning_summary = pd.DataFrame(cleaning_counts, columns = ['Stage', 'Records remaining'])

    cleaning_summary['Removed at this stage'] = (cleaning_summary['Records remaining'].shift(1).sub( cleaning_summary['Records remaining']).fillna(0).astype(int))

    original_count = cleaning_counts[0][1]
    cleaning_summary['Original records retained (%)'] = (cleaning_summary['Records remaining'] / max(original_count, 1) * 100).round(2)

    return data, cleaning_summary

# Asking-price models
NUMERIC_FEATURES = ["vehicle_age", "odometer"]
CATEGORICAL_FEATURES = ["manufacturer", "state", "model", "condition"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MAX_NAMED_MODELS = 240 
MIN_MODEL_LISTINGS = 20
OTHER_MODEL = "Other / unknown model"
MODEL_REFERENCE = "Manufacterer's reference model"
TARGET = "price"
MILEAGE_UNIT = 10_000
LINEAR_MODEL = "Log-price linear regression"
NONLINEAR_MODEL = "Histogram gradient boosting regression"
ACTUAL_PRICE = "Actual asking price"
CHART_SAMPLE_SIZE = 1_500
MIN_LISTINGs = 6 #An 80/20 split needs at least two test listing for R^2.


@dataclass(frozen=True)
class PricingModels:
    estimators: dict[str, TransformedTargetRegressor | Pipeline]
    train_size: int
    test_size: int
    metrics: pd.DataFrame
    test_sample: pd.DataFrame
    training_ranges: pd.DataFrame
    numeric_effects: pd.DataFrame
    category_effects: dict[str, pd.DataFrame]
    model_groups: pd.DataFrame
    intercept: float

    def predict(self, listings: pd.DataFrame) -> pd.DataFrame:
        return _predict_dollars(self.estimators, _encode_vehicle_models(listings, self.model_groups))

def _mileage_in_units(values):
    return values / MILEAGE_UNIT

def _normalized_model_names(listings: pd.DataFrame) -> pd.Series:
    names = listings["model"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    return names.mask(names.eq(""))
def _fit_vehicle_model_groups(x_train: pd.DataFrame) -> pd.DataFrame:
    named = x_train.assign(model=_normalized_model_names(x_train))
    named_counts = named.groupby(["manufacturer", "model"]).size()
    eligible = named_counts[named_counts >= MIN_MODEL_LISTINGS].sort_values(ascending=False, kind="stable")
    # Retain a supported model for each manufacturer before filling the remaining slots by frequency.
    per_make = eligible.groupby(level="manufacturer").head(1).head(MAX_NAMED_MODELS)
    retained = per_make.index.append(eligible.drop(per_make.index).head(MAX_NAMED_MODELS - len(per_make)).index)
    pairs = pd.MultiIndex.from_frame(named[["manufacturer", "model"]])
    grouped = named.assign(model=named["model"].where(pairs.isin(retained), OTHER_MODEL))
    groups = grouped.value_counts(["manufacturer", "model"]).rename("Training listings").to_frame()
    # Give every manufacturer a reference with training support so the model offsets are identifiable.
    is_other = groups.index.get_level_values("model") == OTHER_MODEL
    references = (groups.assign(is_other=is_other).sort_values("is_other", ascending=False, kind="stable")
                  .groupby(level="manufacturer").head(1).index)
    groups["Encoded model"] = [f"{manufacturer} · {model}" for manufacturer, model in groups.index]
    groups.loc[references, "Encoded model"] = MODEL_REFERENCE
    return groups
def _encode_vehicle_models(listings: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    keys = pd.MultiIndex.from_arrays([listings["manufacturer"], _normalized_model_names(listings)])
    # Rare, missing, and unseen names use the manufacturer's reference model.
    encoded = groups["Encoded model"].reindex(keys).fillna(MODEL_REFERENCE)
    return listings.assign(model=encoded.to_numpy())

def _predict_dollars(estimators, listings):
    features = listings[FEATURES]
    return pd.DataFrame(
        {name: estimator.predict(features) for name, estimator in estimators.items()},
        index = listings.index,
    )

def _linear_effects(linear, category_counts):
    pipeline = linear.regressor_
    regression = pipeline[-1]
    encoder = pipeline[0].named_transformers_["categories"]
    numeric_coefficients = regression.coef_[:len(NUMERIC_FEATURES)]
    numeric_effects = pd.DataFrame({
        "Change": ["1 additional year of age", f"{MILEAGE_UNIT:,} additional miles"],
        "Log-price coefficient": numeric_coefficients,
        "Adjusted difference (%)": np.expm1(numeric_coefficients) * 100,
    })

    category_effects = {}
    start = len(NUMERIC_FEATURES)
    for feature, levels, reference_index in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_,
        encoder.drop_idx_
    ):
        stop = start + len(levels) - 1
        coefficients = np.insert(regression.coef_[start:stop], reference_index, 0.0)
        effects = pd.DataFrame({
            "Level": levels,
            "Training listings": category_counts[feature].reindex(levels).to_numpy(),
            "Log-price coefficient": coefficients,
            "Adjusted difference (%)": np.expm1(coefficients) * 100,
        })
        # List the reference first and order the other levels by training support
        effects = pd.concat([
            effects.iloc[[reference_index]],
            effects.drop(index = reference_index).sort_values("Training listings", ascending=False),
        ], ignore_index=True)
        category_effects[feature] = effects
        start = stop

    return numeric_effects, category_effects, float(regression.intercept_)


def train_pricing_models(df_clean: pd.DataFrame) -> PricingModels:
    """Fit both models on the same training rows and score the same untouched rows. Return a PricingModels object with the fitted models, metrics, and other information."""
    if len(df_clean) < MIN_LISTINGs:
        raise ValueError(f"At least {MIN_LISTINGs} listings are required to train and test the models. Only {len(df_clean)} listings are available after filtering.")

    x_train, x_test, y_train, y_test = train_test_split(
        df_clean[FEATURES],
        df_clean[TARGET],
        test_size = 0.2,
        random_state = 42,
    )

    model_groups = _fit_vehicle_model_groups(x_train)
    x_train = _encode_vehicle_models(x_train, model_groups)
    x_test = _encode_vehicle_models(x_test, model_groups)
    category_counts = {column: x_train[column].value_counts() for column in CATEGORICAL_FEATURES}
    references = [category_counts[column].index[0] for column in CATEGORICAL_FEATURES]
    references[CATEGORICAL_FEATURES.index("model")] = MODEL_REFERENCE

    linear_features = ColumnTransformer([
        ("age", "passthrough", ["vehicle_age"]),
        ("mileage", FunctionTransformer(_mileage_in_units), ["odometer"]),
        ("categories", OneHotEncoder(drop = references, handle_unknown = "ignore"), CATEGORICAL_FEATURES),
    ], sparse_threshold = 1.0)
    linear = TransformedTargetRegressor(
        regressor = make_pipeline(linear_features, LinearRegression()),
        func = np.log,
        inverse_func = np.exp,
    ).fit(x_train, y_train)

    nonlinear_features = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC_FEATURES),
        ("categories", OrdinalEncoder(handle_unknown = "use_encoded_value", unknown_value = -1), CATEGORICAL_FEATURES),
    ])
    nonlinear = make_pipeline(
        nonlinear_features,
        HistGradientBoostingRegressor(
            categorical_features = [False] * len(NUMERIC_FEATURES) + [True] * len(CATEGORICAL_FEATURES),
            max_iter = 150,
            early_stopping = False,
            random_state = 42,
        ),
    ).fit(x_train, y_train)

    estimators = {LINEAR_MODEL: linear, NONLINEAR_MODEL: nonlinear}
    predictions = _predict_dollars(estimators, x_test)
    metrics = pd.DataFrame.from_dict({
        name: {
            "MAE": mean_absolute_error(y_test, predicted),
            "RMSE": root_mean_squared_error(y_test, predicted),
            "R^2": r2_score(y_test, predicted),
        }
        for name, predicted in predictions.items()
    }, orient = "index").rename_axis("Model")
    test_sample = predictions.assign(**{ACTUAL_PRICE: y_test}).sample(n = min(len(y_test), CHART_SAMPLE_SIZE), random_state = 42)

    numeric_effects, category_effects, intercept = _linear_effects(linear, category_counts)

    return PricingModels(
        estimators = estimators,
        train_size = len(x_train),
        test_size = len(x_test),
        metrics = metrics,
        test_sample = test_sample,
        training_ranges = x_train[NUMERIC_FEATURES].agg(["min", "median", "max"]),
        numeric_effects = numeric_effects,
        category_effects = category_effects,
        model_groups = model_groups,
        intercept = intercept,
    )

# Modeling tabs
def _hash_model_data(df_clean: pd.DataFrame) -> str:
    # Include every row so a change outside Streamlit's default hash sample invalidates the fit.
    return sha256(pd.util.hash_pandas_object(df_clean).to_numpy().tobytes()).hexdigest()

@st.cache_resource(
        ttl = timedelta(days = 1),
        max_entries = 1,
        hash_funcs = {pd.DataFrame: _hash_model_data},
        show_spinner = "Training pricing models on the cleaned dataset (this may take a few minutes)...",
)
def _cached_models(df_clean: pd.DataFrame) -> PricingModels:
    return train_pricing_models(df_clean)


def get_pricing_models(df_clean: pd.DataFrame) -> PricingModels:
    return _cached_models(df_clean[FEATURES + [TARGET]])


def _show_metrics(models: PricingModels) -> None:
    st.dataframe(
        models.metrics.reset_index(),
        hide_index = True,
        column_config = {
            "MAE": st.column_config.NumberColumn("Mean Absolute Error ($) ", format = "dollar"),
            "RMSE": st.column_config.NumberColumn("Root Mean Squared Error ($) ", format = "dollar"),
            "R^2": st.column_config.NumberColumn("R-squared", format = "%.3f"),
        },
    )
    st.caption(
        f"Both models used {models.train_size:,} cleaned listings for training (80%) and the same "
        f"{models.test_size:,} listings for testing (20%). MAE and RMSE are in dollars (lower is better), and R-squared is unitless. (higher is better.)"
    )


def _show_actual_vs_predicted(models: PricingModels) -> None:
    st.subheader("Actual vs Predicted Asking Price")
    st.caption(
        f"The charts show the same sample of {len(models.test_sample):,} held-out listings used for testing both models. The dashed line represents perfect predictions. "
        f"Points above the line are over-predictions, and points below the line are under-predictions. "
    )
    predicted_price = "Predicted asking price"
    upper = float(models.test_sample.max().max())
    scale = alt.Scale(domain = [0, upper])
    diagonal = pd.DataFrame({ACTUAL_PRICE: [0, upper], predicted_price: [0, upper]})
    x = alt.X(ACTUAL_PRICE, scale = scale, axis = alt.Axis(format = "$~s"))
    y = alt.Y(predicted_price, scale = scale, axis = alt.Axis(format = "$~s"))
    guide = alt.Chart(diagonal).mark_line(strokeDash = [5, 5], color = "gray").encode(x = x, y = y)

    for column, name in zip(st.columns(len(models.estimators)), models.estimators):
        sample = models.test_sample[[ACTUAL_PRICE, name]].rename(columns = {name: predicted_price})
        points = alt.Chart(sample).mark_circle(size = 20, opacity = 0.3).encode(
            x = x,
            y = y,
            tooltip = [alt.Tooltip(field, format = "$,.0f") for field in (ACTUAL_PRICE, predicted_price)],
        )
        column.altair_chart(
            (guide + points).interactive().properties(
                title = name,
                height = 290,
                description = f"Actual versus predicted dollar asking prices for {name}.",
            ),
            width = "stretch",
        )
def _numeric_input(label: str, feature: str, models: PricingModels, help_text: str | None = None) -> int:
    limits = models.training_ranges[feature]
    return st.number_input(
        label,
        min_value = int(limits["min"]),
        max_value = int(limits["max"]),
        value = int(limits["median"]),
        step = 1,
        help = help_text,
    )

def show_price_prediction(models: PricingModels) -> None:
    st.subheader("Estimate a historical asking price for a used car")
    st.caption("The models use historical Craigslist asking prices to estimate the price of a used car based on its age, mileage, manufacturer, state, vehicle model, and condition. " \
    "The estimates are based on the cleaned dataset and may not reflect current market conditions. The sidebar filters apply to the exploration of the cleaned dataset, but do not affect the model predictions. " \
    "The models are trained on the full cleaned dataset.")
    manufacturer_levels = models.category_effects["manufacturer"]["Level"]
    state_levels = models.category_effects["state"]["Level"]
    condition_levels = models.category_effects["condition"]["Level"]
    manufacturers = sorted(manufacturer_levels)
    states = sorted(state_levels)
    conditions = sorted(condition_levels)
    manufacturer = st.selectbox(
        "Manufacturer", manufacturers, index=manufacturers.index(manufacturer_levels.iloc[0]),
        key="prediction_manufacturer",
    )
    trained_models = models.model_groups.loc[manufacturer].index.tolist()
    model_options = [model for model in trained_models if model != OTHER_MODEL] + [OTHER_MODEL]
    with st.form("price_prediction_form"):
        left, right = st.columns(2)
        with left:
            vehicle_model = st.selectbox(
                "Vehicle model", model_options,
                help="Common model names from the training listings for this manufacturer. Use Other / unknown model if yours is absent.",
            )
            condition = st.selectbox("Condition", conditions, index=conditions.index(condition_levels.iloc[0]))
            age = _numeric_input(
                "Vehicle age (years)", "vehicle_age", models, "Enter the age of the vehicle in years at the time of the listing."
            )
        with right:
            state = st.selectbox("State", states, index = states.index(state_levels.iloc[0]))
            mileage = _numeric_input(
                "Mileage (miles)", "odometer", models)
            submitted = st.form_submit_button("Predict asking price", type = "primary")

    if submitted:
        listing = pd.DataFrame({
            "vehicle_age": [age],
            "odometer": [mileage],
            "manufacturer": [manufacturer],
            "state": [state],
            "model": [vehicle_model],
            "condition": [condition],
        })
        estimates = models.predict(listing).iloc[0]
        for column, (name, price) in zip(st.columns(len(estimates)), estimates.items()):
            column.metric(name, f"${price:,.0f}")
        st.caption("These estimates reflect historical Craigslist asking prices for similar vehicles in the cleaned dataset. They do not reflect current market conditions or actual sale prices.")

    st.subheader("Held-out model performance")
    _show_metrics(models)
    _show_actual_vs_predicted(models)

def show_regression_analysis(models: PricingModels) -> None:
    st.subheader("Adjusted associations with asking price from the linear regression model")
    st.markdown("" \
    "The linear regression model fits natural logarithm of asking price using vehicle age, mileage, manufacturer, "
    " state, vehicle_model, and condition. Each estimate holds the other predictors fixed. The results described adjusted associations in"
    " in observational listings. Casual effects would require a study that accounts for other factors that may influence asking price, " \
    "such as title status, and listing quality. ")

    effect_columns = {
        "Log-price coefficient": st.column_config.NumberColumn("Log-price coefficient", format = "%.4f"),
        "Adjusted difference (%)": st.column_config.NumberColumn("Adjusted difference (%)", format = "%.2f%%"),
    }
    st.markdown("**Age and mileage**")
    st.dataframe(models.numeric_effects, column_config = effect_columns, hide_index = True)
    st.caption("Percentage differences use 100 * (exp(coefficient) - 1) and describe differences in the fitted "
               "geometric mean asking price. The age estimate compares listings at different ages. "
               f"The log-price intercept is {models.intercept:.4f} for the reference categories at zero age and mileage. ")

    st.markdown("**Manufacturer, state, and condition**")
    st.caption(
        "Each table compares levels with the most frequent training category, shown first. "
        "Manufacturer comparisons use each manufacturer's own reference model. "
        "State and condition comparisons hold the other predictors fixed."
    )
    for column, feature in zip(st.columns(3), ("manufacturer", "state", "condition")):
        effects = models.category_effects[feature]
        reference = effects["Level"].iloc[0]
        column.markdown(f"**{feature.title()}** · Reference {reference}")
        column.dataframe(
            effects.rename(columns={"Level": feature.title()}),
            column_config=effect_columns,
            hide_index=True,
        )

    st.markdown("**Vehicle models within a manufacturer**")
    manufacturer = st.selectbox(
        "Manufacturer for model comparison", models.model_groups.index.unique(level="manufacturer"),
        key="regression_model_manufacturer",
    )
    model_groups = models.model_groups.loc[manufacturer].reset_index()
    model_coefficients = models.category_effects["model"].set_index("Level")
    model_comparison = model_groups.join(
        model_coefficients[["Log-price coefficient", "Adjusted difference (%)"]], on="Encoded model"
    )
    reference = model_comparison["Encoded model"].eq(MODEL_REFERENCE)
    reference_name = model_comparison.loc[reference, "model"].iloc[0]
    st.caption(
        f"Reference for {manufacturer} · {reference_name}. These comparisons hold age, mileage, state, and condition fixed. "
        "Other / unknown model pools sparse or missing listing names."
    )
    ordered_models = model_comparison.assign(reference=reference).sort_values("reference", ascending=False, kind="stable")
    st.dataframe(
        ordered_models.rename(columns={"model": "Vehicle model"})[
            ["Vehicle model", "Training listings", "Log-price coefficient", "Adjusted difference (%)"]
        ],
        column_config=effect_columns,
        hide_index=True,
    )
    
    st.subheader("Comparison with nonlinear regression")
    st.markdown(
        "Histogram gradient boosting uses the same predictors and can capture curved relationships and "
        "interactions. Its accuracy is measured on the same held-out listings as the linear model."
    )
    _show_metrics(models)
        


df_clean, cleaning_summary = load_clean_data()
manufacturer_counts = df_clean['manufacturer'].value_counts()
if df_clean.empty:
    st.error("No listings remain after cleaning the dataset.")
    st.stop()

st.caption(f"Cleaned total listings: {len(df_clean):,}")
st.caption(
    f"Source: Kaggle hosted Craigslist used car listings dataset (https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) "
    f"One row represents one vehicle listing. "
)

st.sidebar.header("Filter Market Data")
selected_brands = st.sidebar.multiselect(
    "Select Car Brands",
    options = sorted(df_clean['manufacturer'].dropna().unique().tolist()),
    default = sorted(df_clean['manufacturer'].dropna().unique().tolist())
)

selected_state = st.sidebar.multiselect(
    "Select States",
    options = sorted(df_clean['state'].dropna().unique().tolist()),
    default = sorted(df_clean['state'].dropna().unique().tolist())
)

max_odometer = st.sidebar.slider(
    "Maximum Odometer (Miles)",
    min_value = int(df_clean['odometer'].min()),
    max_value = int(df_clean['odometer'].max()),
    value = int(df_clean['odometer'].max())
)

max_vehicle_age = st.sidebar.slider(
    "Maximum Vehicle Age (Years)",
    min_value = int(df_clean['vehicle_age'].min()),
    max_value = int(df_clean['vehicle_age'].max()),
    value = int(df_clean['vehicle_age'].max())
)

# Apply filters
filtered_df = df_clean[
    (df_clean['manufacturer'].isin(selected_brands)) &
    (df_clean['odometer'] <= max_odometer) &
    (df_clean['vehicle_age'] <= max_vehicle_age) &
    (df_clean['state'].isin(selected_state))
]

comparison_df = df_clean[
    (df_clean['manufacturer'].isin(selected_brands)) &
    (df_clean['odometer'] <= max_odometer) &
    (df_clean['vehicle_age'] <= max_vehicle_age)
].copy()

filtered_df = comparison_df.copy()

filtered_df = filtered_df[
    filtered_df['state'].isin(selected_state)
].copy()

# Making Explorer and modeling tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["Market Overview", "Price & Vehicle Age", "Interactive Explorer", "Statistical Analysis", 
     "Limitations & Insights", "Price Prediction", "Regression Analysis"],
     key = "Explorer_tab",
     on_change = "rerun")

with tab1:
    if filtered_df.empty:
        st.info("No listings match the selected filters.")
    else:
        metric_columns = st.columns(3)
        metric_columns[0].metric("Listings", f"{len(filtered_df):,}")
        metric_columns[1].metric("Median asking price", f"${filtered_df['price'].median():,.0f}")
        metric_columns[2].metric("Median mileage", f"{filtered_df['odometer'].median():,.0f} mi")

        median_prices = (
            filtered_df.groupby('manufacturer', as_index = False)['price']
            .median()
            .sort_values('price')
        )
        st.subheader("Median asking price by manufacturer")
        st.bar_chart(
            median_prices,
            x = 'manufacturer',
            y = 'price',
            x_label = "Manufacturer",
            y_label = "Median Asking Price ($)",
            alt = "Median asking price by manufacturer"
        )

        st.subheader("Median asking price by state")
        st.caption("This chart compares all states regardless of the selected state filters, but only includes states with at least 30 listings.")
        st.caption("Manufacturer, odometer, and vehicle age filters are applied to the data used for this chart.")
        state_prices = (
            comparison_df.dropna(subset = ['state'])
            .groupby('state', as_index = False)
            .agg(
                median_price = ('price', 'median'),
                listing_count = ('price', 'size')
            )
        )

        state_prices =state_prices[
            state_prices['state'] != 'UNKNOWN' 
        ]   

        state_prices = state_prices[state_prices['listing_count'] >= 30]

        if state_prices.empty:
            st.info("Not enough data to compare states.")
        else:
            top_states = (
                state_prices.nlargest(15, 'listing_count')
                .sort_values('median_price', ascending = False)
            )
            st.bar_chart(
                top_states,
                x="state",
                y="median_price",
                horizontal=True,
                x_label="State",
                y_label="Median Asking Price ($)",
                sort="-median_price",
                alt="Median asking price by state for the top 15 states by listing count")
        
            st.caption("Number of listings per state (only states with at least 30 listings are shown):")
        
        with st.expander("View supporting data"):
            st.dataframe(
                state_prices.sort_values('median_price', ascending = False).reset_index(drop = True),
                hide_index = True,
                )

with tab2:
    if filtered_df.empty:
        st.info("No listings match the selected filters.")
    else:
        st.subheader("Median Asking Price by Vehicle Age")
        selected_brand = st.selectbox(
            "Select a Manufacturer",
            options = sorted(filtered_df['manufacturer'].unique()),
            key = "age_chart_brand"
        )

        brand_data = filtered_df[filtered_df['manufacturer'] == selected_brand]

        age_prices = (
            brand_data.groupby('vehicle_age', as_index = False)
            .agg(
                median_price = ('price', 'median'),
                listing_count = ('price', 'size')
            )
            .sort_values('vehicle_age')
        )

        age_prices = age_prices[age_prices['listing_count'] >= 20]

        if age_prices.empty:
            st.info(f"No listings with at least 20 vehicles for {selected_brand}.")
        else:
            st.line_chart(
                age_prices,
                x = 'vehicle_age',
                y = 'median_price',
                x_label = "Vehicle Age (Years)",
                y_label = "Median Asking Price ($)",
                alt = f"Median asking price by vehicle age for {selected_brand}"
            )
            st.caption(f"Number of listings per vehicle age for {selected_brand} (only ages with at least 20 listings are shown):")

            with st.expander("View supporting data"):
                st.dataframe(
                    age_prices,
                    hide_index = True,
                )

with tab3:
    if filtered_df.empty:
        st.info("No listings match the selected filters.")
    else:
        chart_data = filtered_df.sample(n = min(len(filtered_df), 5000), random_state = 42)
        st.scatter_chart(
            chart_data,
            x = 'odometer',
            y = 'price',
            color = 'manufacturer',
            x_label = "Odometer (Miles)",
            y_label = "Asking Price ($)",
            # alt = "Vehicle asking price compared with odometer mileage"
        )
        st.dataframe(
            filtered_df[['state', 'manufacturer', 'model', 'year', 'price', 'odometer', 'vehicle_age']].head(100),
            hide_index = True
            # alt = "First 100 vehicle listings matching the selected filters"
        )

with tab4:
    st.subheader("Data Cleaning Summary")
    st.caption(
        "These counts reflect the cleaning of the original dataset, before sidebar filters." \
        "Only steps that remove records change the counts. The final count is the number of listings used in the analysis."
    )
    st.dataframe(cleaning_summary.style.format({
        'Records remaining': '{:,.0f}',
        'Removed at this stage': '{:,.0f}',
        'Original records retained (%)': '{:,.2f}%'
    }),
    hide_index = True,
    width = 'stretch'
    )
    st.caption(
        "Duplicate detection matches price, age, year, odometer, manufacturer, and model; "
        "distinct listings may share those attributes. Standardizing text fields does not remove records."
    )

    st.divider()
    st.subheader('Summary Statistics and Correlation Analysis')
    if filtered_df.empty:
        st.info("No listings match the selected filters.")
    else:
        st.subheader("# of Cars per manufacturer")
        st.table(manufacturer_counts.head(10).rename_axis("Manufacturer").reset_index(name = "Count"))
        st.markdown("""
        The table displays the ten manufacturers with the most listings in the cleaned dataset.
        The full dataset contains many manufacturers with very few listings, which can skew the analysis. 
        The correlation analysis below uses all listings matching the currently selected filters.
        """)

        numeric_cols = ['price', 'odometer', 'vehicle_age']
        corr_data = filtered_df[numeric_cols].dropna()
        corr_matrix = corr_data.corr()

        summary_stats = corr_data.describe().T
        st.subheader("Summary Statistics")
        summary_stats = filtered_df[numeric_cols].describe().T
        summary_stats = summary_stats.rename(
            index = {
                'price': 'Asking Price ($)',
                'odometer': 'Odometer (miles)',
                'vehicle_age': 'Vehicle Age (years)'
            },
        columns = {
            'count': 'Count',
            'mean': 'Mean',
            'std': 'Std Deviation',
            'min': 'Minimum',
            '25%': '25th Percentile',
            '50%': 'Median',
            '75%': '75th Percentile',
            'max': 'Maximum'
        }
        )

        summary_stats = summary_stats[
            [
                'Count', 'Mean', 'Median', 'Std Deviation', 'Minimum', '25th Percentile', '75th Percentile', 'Maximum'
            ]]

        st.dataframe(
            summary_stats.style.format({
                'Count': '{:,.0f}',
                'Mean': '{:,.2f}',
                'Median': '{:,.2f}',
                'Std Deviation': '{:,.2f}',
                'Minimum': '{:,.2f}',
                '25th Percentile': '{:,.2f}',
                '75th Percentile': '{:,.2f}',
                'Maximum': '{:,.2f}'
            }),

            width = 'stretch')

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            fmt='.2f',
            ax=ax
        )
        ax.set_title('Correlation Heatmap: Price, Odometer, and Vehicle Age')
        fig.tight_layout()
        st.pyplot(
            fig,
            width = 500,
            alt="Correlation heatmap showing relationships among price, odometer, and vehicle age"
        )
        plt.close(fig)
    
        st.markdown("""
        The heatmap above shows the correlation coefficients between asking price, odometer mileage, and vehicle
        age. A negative correlation is observed between vehicle age and asking price, as well as between mileage and asking price.
        The correlation between vehicle age and mileage is slight positive, indicating that older vehicles tend to have higher mileage.

        When looking at the summary statistics, we can see that the median asking price is lower than the mean, 
        indicating a right-skewed distribution. We can see the right-skewed distribution in the scatterplot in the interactive explorer tab of the app. Given
        enough data, the skew of the scatterplot largely stays the same regardless of the filters applied.
        The median mileage and vehicle age also provide insights into the typical characteristics of vehicles in the dataset.
        Asking prices have a higher mean because of a few high-priced listings, while the median provides a better representation of the typical asking price.
        """)

        st.subheader("Correlation Coefficients")
        price_age_corr = corr_matrix.loc['price', 'vehicle_age']
        price_mileage_corr = corr_matrix.loc['price', 'odometer']
        age_mileage_corr = corr_matrix.loc['vehicle_age', 'odometer']

        col1, col2, col3 = st.columns(3)
        correlations = [
            (col1, "Price vs Vehicle Age", price_age_corr),
            (col2, "Price vs Mileage", price_mileage_corr),
            (col3, "Vehicle Age vs Mileage", age_mileage_corr)
        ]

        for column, label, value in correlations:
            if pd.notna(value):
                column.metric(label, f"{value:.2f}")
            else:
                column.metric(label, "N/A")

with tab5:
    st.subheader("How to read these results")
    st.markdown("""
    ***Key findings:***
    - There is a negative correlation between vehicle age and asking price, as well as between mileage and asking price.
    - The correlation between vehicle age and mileage is positive, indicating that older vehicles tend to have
    higher mileage.
    - The median asking price varies across manufacturers and states, with some brands and regions commanding higher prices.
    - Summary statistics provide insights into the distribution of prices, mileage, and vehicle age, which can help consumers make informed decisions when buying a used car.

    ***Limitations:***
    - Prices are Craigslist asking prices, not confirmed sale prices.
    - Listings without price, year, odometer, or manufacturer are excluded.
    - Listings outside the selected price, mileage, and model-year bounds are excluded.
    - Duplicate detection uses price, year, mileage, manufacturer, and model; distinct listings can still look identical.
    - Vehicle condition, location, title status, and listing quality can affect price but are not controlled for here.
    - The dataset is limited to Craigslist listings, which may not represent the entire used car market.
    - The analysis is based on historical data and may not reflect current market conditions.
    - Comparing prices across vehicles of different ages does not directly measure how an individual vehicle depreciates over time. 
    """)



if tab6.open or tab7.open:
    with (tab6 if tab6.open else tab7):
        if len(df_clean) < MIN_LISTINGs:
            st.info(f"At least {MIN_LISTINGs} cleaned listing are needed to evaluate both models.")
        else:
            pricing_models = get_pricing_models(df_clean)
            if tab6.open:
                show_price_prediction(pricing_models)
            else:
                show_regression_analysis(pricing_models)

# to run Streamlit app, use the command: `streamlit run app.py` in the terminal.
# Set-Location "C:\Users\angel\OneDrive\Desktop\CMSE 830" 
# .\.venv\Scripts\python.exe -m streamlit run ".\app.py"

# cd "C:\Users\angel\OneDrive\Desktop\CMSE 830"
# python -m streamlit run app.py
