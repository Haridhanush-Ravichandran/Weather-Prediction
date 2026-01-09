# Weather Forecasting – Deep Learning Challenge

## UNIPD Deep Learning 2025 – Challenge 2

This repository contains my solution for **Challenge 2: Weather Forecasting** from the **University of Padua (UNIPD) Deep Learning 2025** course.

The goal of the challenge is to perform **multi-step time series forecasting** for weather data collected from **422 weather stations**, using deep learning models implemented in **PyTorch**.

---

## Problem Description

The task consists of predicting future weather values over a fixed forecasting horizon given historical observations.

Key characteristics:
- Multivariate time-series data
- Multiple weather stations (422)
- Multi-step forecasting (predicting multiple future time steps)
- Supervised learning setup

---

## Approach

### Data Processing
- Time-series sequences are generated using a **sliding window** approach
- Each input sample consists of a fixed-length historical sequence
- Targets correspond to future values over a forecasting horizon
- Features are standardized using **z-score normalization**

### Model Architecture
- Recurrent Neural Network based on **LSTM**
- Key hyperparameters:
  - Sequence length: `60`
  - Forecast horizon: `30`
  - Hidden size: `512`
  - Number of LSTM layers: `3`
  - Dropout: `0.3`
- Fully connected output layer for multi-step prediction

### Training Setup
- Loss function: **Mean Squared Error (MSE)**
- Optimizer: **Adam**
- Learning rate: `0.0005`
- Batch size: `64`
- Number of epochs: `50`
- Early stopping with patience of `7` epochs

---

## Notebook Contents

The main notebook is:

- `Weather_Forecastng_Challenge.ipynb`

It includes:
- Data loading and preprocessing
- Custom PyTorch `Dataset` and `DataLoader`
- LSTM model definition
- Training and validation loops
- Loss visualization
- Model evaluation

---

## Dataset

The dataset used in this challenge is provided **exclusively through the UNIPD course platform** and is **only accessible to students with a valid university email address**.

Due to access restrictions and academic integrity policies, the dataset is **not included** in this repository.

Eligible users can obtain the dataset by:
- Logging into the official UNIPD course platform
- Following the instructions provided in the challenge description

All experiments and results reported here are based on the official dataset.

---

