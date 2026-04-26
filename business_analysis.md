# Promotion Effectiveness at a Fashion Retail Chain

## B1. Problem Formulation

### (a) Machine Learning Formulation

**Target Variable:**
- `items_sold` per store per month

**Candidate Input Features:**
- Store attributes: store_id, store_size, location_type
- Temporal features: month, year, seasonality indicators
- Promotion features: promotion_type
- Context features: is_weekend_ratio, is_festival_flag, competition_density, footfall proxies

**Problem Type:**
- Supervised **regression** problem

**Justification:**
The goal is to predict a numeric outcome (items sold) conditional on store, time, and promotion context. Regression allows comparison of expected sales volumes across different promotions for decision optimisation.

### (b) Why Items Sold Is a Better Target Than Revenue

- Revenue is influenced by price, discount depth, and product mix
- Promotions like Flat Discount reduce price, inflating volume but deflating revenue
- Items sold directly reflects customer response to promotions

**Broader Principle:**
Target variables should align with the true decision objective and be minimally confounded by external policy or pricing effects.

### (c) Alternative to a Single Global Model

**Proposed Strategy:**
- Hierarchical / segmented modelling approach

**Options:**
- Train separate models by location_type (urban / semi-urban / rural)
- Use a global model with interaction terms (promotion × location_type)
- Apply multi-task learning with store-level random effects

**Justification:**
Stores operate in heterogeneous demand environments. Explicitly modelling this prevents averaging away meaningful local responses.

---

## B2. Data and EDA Strategy

### (a) Data Joining and Grain

**Source Tables:**
- Transactions: daily sales
- Store attributes: static store metadata
- Promotion details: promotion applied per store per period
- Calendar: weekend and festival indicators

**Join Keys:**
- store_id
- transaction_date

**Final Grain:**
- One row = one store × one month

**Aggregations:**
- Sum(items_sold) per store-month
- Mean or max competition_density per store
- Share of weekends/festivals in the month

### (b) Exploratory Data Analysis

1. **Promotion vs Items Sold (Boxplots)**
   - Identify which promotions drive higher median and variance

2. **Location Type × Promotion Interaction (Grouped Bars)**
   - Detect heterogeneous promotion effectiveness by geography

3. **Time Series of Items Sold per Store**
   - Assess seasonality, trends, and structural breaks

4. **Competition Density vs Sales (Scatter / Bins)**
   - Understand market saturation effects

**Impact on Modelling:**
- Drives feature creation (seasonality, interactions)
- Informs segmentation or non-linear model choice

### (c) Promotion Imbalance

**Issue:**
- 80% of observations have “no promotion”

**Risks:**
- Model biased toward no-promotion baseline
- Poor learning of minority promotion effects

**Mitigation Strategies:**
- Stratified sampling by promotion_type
- Promotion-aware loss weighting
- Separate promotion-response sub-model

---

## B3. Model Evaluation and Deployment

### (a) Train-Test Strategy and Metrics

**Split Method:**
- Time-based split
- First ~30 months for training
- Last ~6 months for testing

**Why Not Random Split:**
- Would leak future information
- Overstates real-world performance

**Evaluation Metrics:**
- RMSE: penalises large forecasting errors
- MAE: interpretable average error in items sold

### (b) Explaining Different Monthly Recommendations

**Approach:**
- Examine feature importances and SHAP values

**Example Explanation:**
- December recommendation influenced by:
  - Festival flags
  - High loyalty customer base
- March recommendation driven by:
  - Post-festival demand dip
  - Higher price sensitivity

**Communication:**
Frame results in business language linking calendar context and customer behaviour to promotion choice.

### (c) Deployment and Monitoring

**Deployment Steps:**
1. Save trained pipeline using joblib
2. Monthly batch job ingests latest store, calendar, and competition data
3. Generate predictions for each promotion scenario per store
4. Select promotion with highest predicted items_sold

**Monitoring:**
- Track actual vs predicted monthly error
- Monitor distribution shifts in inputs
- Alert when error exceeds threshold

**Retraining Trigger:**
- Sustained error increase
- New promotion types
- Store expansion or format change
