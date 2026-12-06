# Wall-following robot navigation with a neural network

CSC3034 Computational Intelligence, Assignment 2.

A feedforward network learns to pick one of 4 actions from ultrasound distances,
then drives a simulated robot around a room in NVIDIA Isaac Sim.

## Group members

- Lanisha Anusri Saravanan
- Vitalii Markov
- Aakash Pai
- Lai Eu Wen

## Report

[Read the report (Google Docs)](https://docs.google.com/document/d/1L-mtFVLxhjWk4Uqp3L8v8qOuKBxuAtLNX-uW12ZoKVo/edit?tab=t.0)

## Dataset

Wall-Following Robot Navigation Data, UCI Machine Learning Repository (dataset 194),
by Freire, Veloso and Barreto: <https://archive.ics.uci.edu/dataset/194/wall+following+robot+navigation+data>

Note on sensor numbering: `data/Wall-following.names` says US1 is at the front.
The data disagrees: the "front" simplified distance is the minimum of US11-US15,
so US13 faces forward, US19 left, US7 right and US1 back. The code follows the data.

## Requirements

Python 3.12 with Isaac Sim 6.2.0 (pip), PyTorch, NumPy and Matplotlib.

## Run

From the `code` folder, using the Python that has Isaac Sim installed:

    python train.py                      # explore, train, test (a few minutes)
    python isaac_run.py                  # closed-loop test, no window
    python isaac_run.py --gui --sensors 4   # watch it drive
    python isaac_run.py --shots          # also save rendered pictures of the scene

`train.py` must run first, because `isaac_run.py` loads the models it saves.

## Files

    code/common.py     dataset loading and the network
    code/train.py      analysis, training, testing, comparisons
    code/style.py      colours and chart settings
    code/isaac_run.py  Isaac Sim scene, sensors and driving
    data/              the UCI files
    outputs/           results.md, isaac_results.md, figures/, saved models
