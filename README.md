# MoveEasy Dispatch Capstone

## Project summary
This project tackles the MoveEasy machine learning task and aims to help the Dispatch team identify parcels at risk of being late using machine learning algorithms. The pipeline focuses on predicting whether parcels will be late or not late at two points, before the assignment of drivers and after the assignment of drivers, to enable the Dispatch team to identify, rectify and double-check the late parcels and their responses to said late parcels. 


## Project details

Freshman AI Bootcamp Group 3
Members:
Celestine Sheum Rui Li (celestine.sheum@gmail.com)
Chiramal Kevin (kevinchira@gmail.com)
Lim Yi Tong (limyitong@hotmail.com)
Sivakumar Aishvarya (aish.varya1801@gmail.com)
Yip Jun Hao (yipjunhao98@gmail.com)


## Repository Folder Structure

| Path | Purpose |
|---|---|
| `data/delivery.db` | Local SQLite input with delivery and feedback records |
| `eda.ipynb` | Exploratory data analysis and findings |
| `src/config.yaml` | Pipeline settings |
| `src/data_preparation.py` | Data loading, cleaning, and feature preparation |
| `src/model_training.py` | Model fitting and evaluation |
| `src/main.py` | Pipeline entry point |
| `output/` | Generated results and figures |
| `requirements.txt` | Python dependencies |

Add the supplied SQLite file at `data/delivery.db`. Git ignores this file.

## Pipeline Flow

```mermaid
flowchart TD
    A[data/delivery.db<br/>deliveries + feedback tables] --> B[src/main.py<br/>reads src/config.yaml]
    B --> C[src/data_preparation.py]

    subgraph C[Data preparation · src/data_preparation.py]
        C1[Cleans dataset, creates engineered features and creates preprocessor for machine learning models]
    end

    C --> D[src/model_training.py]

    subgraph D[Model training · src/model_training.py]
        D1[Trains and evaluates models used for classifying late parcels before and after the assignment of drivers]
    end

    D --> E[output/<br/>metrics · confusion matrices]
```
## Installing dependencies, running the pipeline and configuring parameters. 

From the Capstone root directory, install the dependencies with
`python -m pip install -r requirements.txt`. To run the pipeline, run `python main.py` in the root folder. 
All parameters used, such as the data columns used in the machine learning models, can be edited by changing the respective parameters in `config.yaml`.

## Key EDA findings and resulting feature engineering choices

### Data quality
- 150,750 raw rows → **149,526** after removing 750 duplicates and 474 rows delivered before pickup.
- Numbers and dates were stored as text, and  various category labels had typos and spacing variants (e.g. `Cnetral`, `west `, `refrig.`).
- About 8,000 missing values each in weight, value, stops and driver experience (blanks plus `-1` placeholders), and about 6,000 in vehicle type and postal code.
- `driver_id` does not identify a consistent driver: each ID appears at every depot and with every vehicle type, with experience ranging from 0 to 120 months.

### Target
- **11.0%** of deliveries are late, so the classes are imbalanced.
- The late rate rose from **8.6% to 14.0%** over six months.
- Late deliveries average **2.97★** vs **4.63★** for on-time ones, and 84–98% of every complaint theme comes from late deliveries.

### Drivers of lateness

| Feature | Late rate | Signal |
|---|---|---|
| Driver experience | 16.5% (0–6 mo) → 4.2% (60+ mo) | Strong |
| Stops on route | 3.7% (≤20) → 18.8% (60+) | Strong |
| Distance | 8.4% (<5 km) → 22.1% (20–30 km) | Strong |
| Parcel type | Refrigerated 22.4%, oversized 18.4%, fragile 12.8%, standard 9.3% | Strong |
| Delivery tier | Standard 14.0% → VIP 3.7% | Strong |
| Depot | East 13.9% → Central 7.7% | Moderate |
| Vehicle, payment, client, booking day | ~11% across groups | None |

## Pipeline Decisions

### Problem statement
Owing to the fact that lateness was a more significant issue with delivered parcels compared to other identified problems, we crafted our problem statement to predict which parcels would likely be late. This is accomplished in two stages, before the parcels have been assigned a driver and after the parcels have been assigned to a driver, but before the parcels have left the depot. This framework allows for the dispatch team to have two signals for the lateness of parcels and thus take action before the parcels leaves the warehouse. 

### Feature engineering

| Feature | Rationale | Result |
|---|---|---|
| `is_special_parcel` | Non-standard parcels are riskier | 16.2% vs 9.3% late |
| `is_rookie_driver` | Drivers with under 12 months' experience | 14.3% vs 8.4% late |
| `booking_hour` | Late bookings leave less time | Small effect (12.5% at 18:00) |
| `booking_dayofweek` | Daily volume differences | Weak alone; kept |
| `stops_per_km` | Route density | Weak alone; kept |


**Excluded:** IDs, `driver_id` (unreliable), `client_id` and `payment_method` (no signal), pickup and delivery times (leakage).

## Feature Processing

| Column | Cleaning | Missing values | Derived features | Used in |
|---|---|---|---|---|
| `delivery_id` | Exact duplicates removed | – | – | Not used (identifier) |
| `branch` | Stripped, lowercased, typos fixed (`cnetral`, `noth`) | Most common value | – | Both models |
| `client_id` | – | – | – | Not used (no signal) |
| `booking_datetime` | Parsed to datetime | – | `booking_hour`, `booking_dayofweek` | Both models (derived); chronological split |
| `pickup_datetime` | Parsed; rows delivered before pickup removed | – | `pickup_is_peak`, `pickup_is_weekend` | Not used (known too late) |
| `promised_delivery_datetime` | Parsed; must be after booking | – | – | Target only |
| `delivery_datetime` | Parsed; must be after pickup | – | – | Target only; split leakage filter |
| `distance_km` | Converted to numeric | Median | `stops_per_km` | Both models |
| `parcel_weight_kg` | Converted to numeric; ≤ 0 and `-1` set to missing | Median by parcel type | – | Both models |
| `parcel_value_sgd` | Converted to numeric; < 0 and `-1` set to missing | Median by parcel type | – | Both models |
| `parcel_category` | Stripped, lowercased, variants merged into 4 types | Most common value | `is_special_parcel` | Both models |
| `delivery_priority` | Already clean | – | – | Both models |
| `recipient_postal_code` | – | Most common value | – | Both models |
| `payment_method` | – | – | – | Not used (no signal) |
| `driver_id` | – | – | – | Not used (unreliable) |
| `driver_experience_months` | Converted to numeric; < 0 and `-1` set to missing | Median | `is_rookie_driver` | Post-assignment |
| `num_stops_on_route` | Converted to numeric; < 1 and `-1` set to missing | Median | `stops_per_km` | Post-assignment |
| `vehicle_type` | Stripped, lowercased | Most common value | – | Post-assignment |

**Target:** `is_late = 1` if `delivery_datetime` > `promised_delivery_datetime`.

All imputation, scaling and encoding are fitted on the training set only. Numeric features are standard-scaled and categorical features are one-hot encoded.


### Approach
- **Features:** parcel attributes, service tier, depot, recipient postal sector, whether the recipient is in the depot's region, booking hour and day, special parcel flag, and (after assignment only) stops on route, stops per km, vehicle type and driver experience.
- **Preprocessing** (fitted on training data only): parcel weight and value imputed with per-category medians; other numeric features imputed with the median and scaled; categorical features one-hot encoded.
- **Validation:** time-based. The most recent 10% of bookings is the held-out test set, and `TimeSeriesSplit` cross-validation on earlier data ensures models are always validated on later data than they were trained on.
- **Class imbalance:** Handling using class weights yielded the best results. 
- **Models:** logistic regression (baseline), random forest (bagging) and XGBoost (boosting)
- **Metrics:** recall (share of late deliveries caught), precision (share of flags that are truly late) and PR AUC (ranking quality across thresholds, suited to imbalanced data). Thresholds were set so each model flags a similar number of deliveries.
- **Tuning:** hyperparameters were tuned with `RandomizedSearchCV` for the RandomForest model and `GridSearchCV` for both the Logistic Regression and XGBoost models. 

### Model choice
Three model families of increasing flexibility were compared, so that any added complexity had to justify itself against a simple baseline.

| Model | Type | How it works | Why it suits this problem |
|---|---|---|---|
| **Logistic regression** | Linear baseline | Combines features into a weighted score, then converts it to a probability with a sigmoid function | Fast, stable and interpretable: each coefficient shows how a factor raises or lowers lateness risk. Sets the benchmark the other models must beat. |
| **Random forest** | Bagging | Trains many deep decision trees independently on random samples of rows and features, then averages their votes | Captures non-linear effects and interactions (e.g. hour of day, stops × service tier) without manual feature design, and is robust to overfitting with little tuning. |
| **XGBoost** | Boosting | Builds shallow trees one after another, each correcting the errors of the trees before it, with built-in regularisation | Often the strongest model for tabular data. Learns interactions precisely, handles missing values natively, and can be tuned to the strength of the signal. |


### Evaluation results and metrics used

#### Results (test set: most recent 10% of bookings)
| Stage | Model | Test PR AUC | Test precision | Test recall |
|---|---|---|---|---|
| After assignment | XGBoost | 0.305 | 0.241 | 0.676 |
| After assignment | Logistic regression | 0.301 | 0.241 | 0.675 |
| After assignment | Random forest | 0.290 | 0.237 | 0.669 |
| Before assignment | Logistic regression | 0.252 | 0.220 | 0.616 |
| Before assignment | XGBoost | 0.251 | 0.220 | 0.621 |
| Before assignment | Random forest | 0.240 | 0.213 | 0.590 |


| Metric | What it measures | Why it was chosen |
|---|---|---|
| **Recall** | Share of late deliveries the model flags | The client said missing a late delivery is worse than a false alarm, so this is the main metric |
| **Precision** | Share of flagged deliveries that are actually late | Dispatch has limited capacity, and too many false alarms waste their time |
| **PR-AUC** | How well the model ranks late deliveries above on-time ones, across all thresholds | Used to compare models without first picking a threshold. It suits imbalanced data better than ROC-AUC. A random model scores about 0.11, the late rate |

**Outcome and recommendation**
- Logistic regression and XGBoost performed almost identically at both stages (e.g. test PR AUC 0.301 vs 0.305 after assignment) with XGBoost being slightly ahead, with random forest slightly behind.
- The tie suggests the signal is mostly additive and that performance is limited by the information in the data rather than by model complexity. One-hot encoding also lets logistic regression capture uneven effects such as hour of day.
- Random forest trails slightly because its independently built trees don't target hard cases, and random feature selection often misses the few strong predictors among many one-hot columns.
- **XGBoost remains the better option** if richer data is added later (workload, GPS, reliable driver history), where interactions are likely to matter more.

### Business recommendations

#### 1. Use risk scores to guide driver and route assignment
- Score every order at booking with the before-assignment model, and route high-risk deliveries to lighter routes, drivers with spare capacity or more experienced drivers.

#### 2. Add a pre-dispatch check
- Re-score deliveries once drivers and routes are set, before vans leave the warehouse.
- Review deliveries whose risk *increased* after assignment: reorder stops, rebalance overloaded routes or swap drivers while there's still time to act.

#### 3. Monitor performance of the model regularly and implement regular batch training
- Track performance of the model periodically and watch for data drift - the model may need to be adjusted regularly, such as adjusting the threshold for the late category to continue being insightful to the Dispatch team

### Limitations and areas for further improvements

- This project intentionally focuses on classifying parcels on their being late or not. Other concerns such as parcels being rougly handled, driver behaviour and others could be explored further to provide an even more comprehensive system for MoveEasy.
- A model predicting the time by which the late parcels would be delayed was attempted. Though our team found it infeasible in the course of this project, having a more extensive data set could perhaps enable such a model to provide that insight and support the operations of MoveEasy even more. 
















