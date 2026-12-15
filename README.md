# Used Car Pricing Explorer

## Project Purpose
A Streamlit data exploration application for examining historical Craigslist used-car asking prices.
This application helps budget-conscious consumers explore historical Craigslist used car asking prices and 
understand how prices vary by manufacturer, mileage, vehicle age, and state. It also provides summary statistics and correlation analysis for key variables.

## Main Questions:
1. How are vehicle age and mileage associated with asking price?

2. How do median asking prices differ across manufacturers and states?

3. What are the summary statistics and correlations for price, mileage, and vehicle age?

4. **Added** How accurately can the two price models estimate historical asking prices on held-out listings?

## DataSet
- Source: https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data/data
- Unit of observation: One Craigslist vehicle listing before cleaning (not a completed sale or necessarily one unique vehicle)
- Data access: The application uses kagglehub to download the public dataset and reads `vehicles.csv`; the raw csv is not included in the repository
- **Updated** The original project snapshot had 426,880 rows and 26 columns. The reproducibility notebook uses the version 11 snapshot, which had 295,451 rows and 41 columns before cleaning. [Kaggle version 11](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data/versions/11)

## Application Features
|Tab| What it contains|
| --- | --- |
|Market Overview| Listing count, median price, median mileage, visualization of median price by manufacturer, visualization of median price for the 15 states with the highest qualifying listing counts.|
|Price & Vehicle Age| Median asking price by age for a selected manufacturer; age groups require at least 20 listings|
|Interactive Explorer| Mileage versus price scatterplot and a table of matching listings.|
|Statistical Analysis| Data-cleaning record counts, descriptive statistics, and correlation heatmap|
|Limitations & Insights| Interpretation guidance, findings, and analytical limitations.| 
|**Added · Price Prediction**| Held-out model metrics, actual-versus-predicted charts, and a form for historical asking-price estimates with model choices by manufacturer and a condition input.|
|**Added · Regression Analysis**| Log-price coefficients, adjusted percentage differences for age and mileage, manufacturer, state, and condition comparisons, vehicle-model comparisons within a manufacturer, and held-out performance for both regressions.|

**Updated** The sidebar filters the exploratory views. Both modeling tabs use the entire cleaned dataset.

## Data Preparation
The app reports how many records remain and how many are removed at each major cleaning step in the 4th tab of the app:
1. Read original dataset and discard columns not needed for analysis.
2. Convert `posting_date` to a date-time type, remove rows with missing price, year, odometer, manufacturer, or usable posting date.
3. Retain asking prices from **$999** to **$100,000**, odometer values from **1,250** to **500,000** miles, and year from **1950 through the year the app runs.**
4. Standardize manufacturer names and state codes, fill missing condition and transmission labels with `Unknown`.
5. Calculate **vehicle age = listing year - vehicle model year** and keep ages from **0 to 100 years**.
6. Remove repeated **attribute combinations** using price, vehicle age, year, odometer, manufacturer, and model. 

The filters are project-specific choices for exploratory analysis, **not universal rules** for determining whether a listing is valid.

## Pricing Models

> **Added in this update**

Both models use only `df_clean` from `load_clean_data()`. They predict `price` from `vehicle_age`, `odometer`, `manufacturer`, `state`, `model`, and `condition`. A single shuffled `train_test_split(test_size=0.20, random_state=42)` supplies the 80% training set and the 20% test set. Categories and model parameters are fitted on the training rows. Kagglehub supplies the data automatically.

- **Vehicle-model grouping** standardizes case and whitespace in listing names for modeling. Up to 240 manufacturer/model pairs with at least 20 training listings are retained. The most frequent eligible name per manufacturer has priority, then the remaining slots go to the most frequent pairs. Unretained and missing names are pooled as **Other / unknown model**. A manufacturer's reference is its pooled group when present and its most frequent model otherwise. Unseen names use that manufacturer's reference. The grouping applies only in the modeling tabs.
- **Log-price linear regression** fits ordinary least squares to the natural log of asking price. Mileage is expressed in 10,000-mile units. Manufacturer, state, and condition use their most frequent training levels as references. Model offsets compare vehicles within a manufacturer, at fixed age, mileage, state, and condition. Exponentiating the fitted log price gives a dollar estimate of the conditional geometric mean asking price.
- **Histogram gradient boosting** fits asking price directly in dollars. It uses categorical manufacturer, state, vehicle model, and condition inputs and can capture nonlinear relationships and interactions. The prediction form offers named models within the selected manufacturer, a fallback for other or unknown models, and training ranges for age and mileage.
- **Evaluation** uses the same held-out rows and dollar-scale predictions for both models. MAE and RMSE are reported in dollars. R² is unitless. The charts use the same reproducible sample of up to 1,500 test listings, while the metrics use the full test set.
- **Interpretation** uses `100 × (exp(β) − 1)` for a one-year age increase, a 10,000-mile increase, or a categorical comparison with its reference. Manufacturer comparisons use each manufacturer's own reference model. Other comparisons hold the remaining predictors fixed. These are adjusted associations among historical listings. A causal interpretation would require evidence accounting for other differences such as title status and listing quality.

Training starts when a modeling tab is first opened. The two tabs reuse a cached fit for the same modeling data across sidebar changes and form submissions.

`app.py` contains the full Streamlit app, including model training and both modeling tabs.

## Setup and Run

This application requires Python 3.10+ and an internet
connection to download the Craigslist dataset from Kaggle.

### 1. Clone the Repository

```bash
git clone https://github.com/victorcirlan/Used-Car-Pricing-Explorer.git
cd Used-Car-Pricing-Explorer
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell:**
```powershell
.\.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will typically open at:

http://localhost:8501

The dataset is downloaded automatically using Kagglehub.
The application caches the cleaned data using Streamlit.

## Tests

> **Added in this update**

```bash
python -m unittest discover -s tests -v
```

The tests exercise the app with the existing Kagglehub loader, verify the shared split and dollar metrics, check coefficient interpretation, and submit the prediction form with the sidebar filters cleared. The first run can download the dataset. Later runs use the Kagglehub cache.

## Reproduce the Analysis

> **Updated in this revision**

The expanded Midterm notebook preserves the original exploration and marks the app reproduction cells **ADDED**. The added analysis includes the missing-value and duplicate audits, an asking-price histogram with cutoffs, the cleaned distributions, preprocessing, and both price models. [Open the expanded Midterm notebook](notebooks/midterm-cmse-expanded.ipynb)

Open it in Jupyter with a Python 3.12 kernel and run the added section from its setup cell. The notebook lists the package versions used for verification and pins the Kaggle dataset to version 11. Kagglehub downloads the CSV on first run and reuses its local cache. The Streamlit app retrieves the latest available snapshot and uses the year it runs, so its results can vary when the source data or environment changes.

With version 11, cleaning retained **168,934** of **295,451** raw listings. The price and mileage bounds plus the duplicate rule removed **111,404 listings (37.7%)**. The two models used the same **33,787** held-out listings.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Log-price linear regression | $5,224.25 | $8,972.04 | 0.5155 |
| Histogram gradient boosting | $4,300.17 | $7,213.82 | 0.6868 |

## Key Limitations
- Listing prices are seller asking prices, not transaction amounts.
- Variation by state or manufacturer may reflect differences in model mix, mileage, condition, and other attributes, rather than location or manufacturer alone.
- Craigslist listings may not represent the broader used-car market; records removed during cleaning may also bias the analyzed sample.
- Some charts suppress small groups (fewer than 20 listings for an age or fewer than 30 for a state).
- The analysis is based on historical data and may not reflect current market conditions.

## AI Disclosure

Generative AI assistance is documented separately in
[AI_DISCLOSURE.md](AI_DISCLOSURE.md). 
