# ⚽ Soccer Match Outcome Prediction

Machine learning project for probabilistic prediction of soccer match outcomes using historical data, Elo ratings, and uncertainty-aware methods.

Author: Eleni Kalaitzi

--------------------------------------------------

## Project Overview

This project focuses on predicting soccer match outcomes using statistical and machine learning models.

It implements and compares multiple probabilistic approaches, including logistic regression, latent factor models, and neural networks, with emphasis on calibration and uncertainty estimation.

--------------------------------------------------

## Features

- Feature engineering using Elo ratings and team form
- Time-based train / validation / test split
- Custom ML implementations in NumPy
- Probability calibration with isotonic regression
- Reliability diagrams
- Conformal prediction intervals
- Evaluation with LogLoss and Brier Score

--------------------------------------------------

## Project Structure

soccer_odds_project/

- data/        (Datasets)
- notebooks/   (Main pipeline)
- scripts/     (Training scripts)
- soccer_odds/ (Core package)
- reports/     (Results)
- README.md
- .gitignore

--------------------------------------------------

## Installation

Install dependencies:

pip install -r requirements.txt

--------------------------------------------------

## Usage

Run the main pipeline:

jupyter notebook notebooks/main_pipeline.ipynb

Train models:

python scripts/train_logreg.py
python scripts/train_nn.py
python scripts/train_latent.py

--------------------------------------------------

## Models Implemented

- L1-Regularized Logistic Regression
- Latent Team-Strength Model (SGD)
- Neural Network (NumPy)
- Probability Calibration
- Conformal Prediction

--------------------------------------------------

## Results

The neural network optimized with Adam achieves the best overall performance.

Detailed results are available in the reports folder.

--------------------------------------------------

## Dataset

- Historical soccer match data
- Elo ratings
- Team form indicators
- Bookmaker odds

Data is split chronologically.

Due to file size limitations, the full match dataset (Matches.csv) is not included in this repository.

It is available upon request.

--------------------------------------------------

## Evaluation

- LogLoss
- Brier Score
- Reliability diagrams
- Conformal coverage

--------------------------------------------------

## Future Work

- Player-level statistics
- Injury data
- Sequence models
- Bayesian approaches
- Real-time prediction

--------------------------------------------------

## Contact

GitHub: https://github.com/Elena-Kalaitzi