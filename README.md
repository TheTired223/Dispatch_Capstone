# MoveEasy Dispatch Capstone

## Project summary
This project tackles the MoveEasy machine learning task and aims to help the Dispatch team identify parcels at risk of being late using machine learning algorithms.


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

### Modelling
- **Two models:**
  - **Pre-assignment:** order details only.
  - **Post-assignment:** adds driver experience, rookie flag, stops, stops per km and vehicle type.
- **Chronological 80/10/10 split** by booking date, because the late rate drifts over time. Rows whose outcome was still unknown when the next period began are dropped.
- **Imputation fitted on training data only:** weight and value by median per parcel type, other numbers by median, categories by most common value.
- **Imbalance:** late deliveries are weighted more in training, and models are compared on PR AUC (random baseline ≈ 0.11).
- **Recall first:** dispatch reviews the riskiest 40%; the threshold is set on validation and checked on test.

#### Models used
- Logistic Regression to act as a baseline model
- Random Forest as a 'bagging model' 
- XGBoost as a 'boosting model'
(explain more)

### Evaluation results and metrics used
- XGBoost performed the best out of all the models with (to add results here)

- The metrics chosen were Recall, Precision and PR-AUC(Precision-Recall Area Under Curve). Only 11% of deliveries are late. A model that predicts "on time" for every delivery would be 89% accurate and still miss every late one, so accuracy is not used. The metrics below all focus on the late class.

| Metric | What it measures | Why it was chosen |
|---|---|---|
| **Recall** | Share of late deliveries the model flags | The client said missing a late delivery is worse than a false alarm, so this is the main metric |
| **Precision** | Share of flagged deliveries that are actually late | Dispatch has limited capacity, and too many false alarms waste their time |
| **PR-AUC** | How well the model ranks late deliveries above on-time ones, across all thresholds | Used to compare models without first picking a threshold. It suits imbalanced data better than ROC-AUC. A random model scores about 0.11, the late rate |

PR-AUC is used to select the model. The flagging threshold is then set on validation data to favour recall, and recall and precision are reported on the test set.

### Limitations and other considerations
- The cause of the rising late rate is unknown, so the models may need regular retraining.














