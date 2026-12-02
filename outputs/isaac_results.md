# Closed-loop test in NVIDIA Isaac Sim

| Sensors | Time driven s | Distance m | Laps | Collision | Median left distance m | Move-Forward % | Slight-Right-Turn % | Sharp-Right-Turn % | Slight-Left-Turn % |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 180.0 | 46.4 | 3.20 | no | 0.62 | 75.5 | 3.2 | 11.9 | 9.4 |
| 4 | 180.0 | 45.7 | 3.18 | no | 0.64 | 73.3 | 2.8 | 12.9 | 11.0 |
| 24 | 180.0 | 46.9 | 3.46 | no | 0.73 | 78.1 | 2.8 | 11.7 | 7.4 |

How to read this: a network passes if it keeps going round the room without touching a wall. 'Left distance' is how far the robot stayed from the wall it was following. The path plot (figures/isaac_trajectories.png) is coloured by the action chosen at each step.

Limits: ray casts are ideal sensors with no ultrasonic noise or echoes; the robot is moved directly (no wheel dynamics); speeds, turn rates and robot radius are our assumptions; and only one room was tested.
