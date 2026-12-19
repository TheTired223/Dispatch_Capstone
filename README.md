# MoveEasy Dispatch Capstone

## Project layout

| Path | Purpose |
|---|---|
| `data/delivery.db` | Local SQLite input with delivery and feedback records |
| `eda.ipynb` | Exploratory analysis and findings |
| `src/config.yaml` | Pipeline settings |
| `src/data_preparation.py` | Data loading, cleaning, and feature preparation |
| `src/model_training.py` | Model fitting and evaluation |
| `src/main.py` | Pipeline entry point |
| `output/` | Generated results and figures |
| `requirements.txt` | Python dependencies |

Add the supplied SQLite file at `data/delivery.db`. Git ignores this file.

## Submission notes

Add the group number, member names and emails, setup and run commands, EDA findings, feature handling, model choices, evaluation, and deployment considerations as the project develops. Export the finished presentation to `slides.pdf` at the project root.

## Run the pre-assignment workflow

From the Capstone directory, install the dependencies with
`python -m pip install -r requirements.txt`. Run
`python src/main.py` for the model comparison, or open `eda.ipynb` and run it
from top to bottom for the data checks, feature engineering, and evaluation.

The model ranks parcels by their risk of missing the delivery promise while
dispatch can still prioritise and assign them. Booking time is the feature
cutoff. In the absence of assignment queue records, depot and booking day
define retrospective proxy batches. The evaluation reports recall across
several shares of each batch prioritised. Live evaluation requires records
of the queue and resources available at each assignment decision.
