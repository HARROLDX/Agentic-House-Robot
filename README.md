# Spatially Grounded Agentic Planning for Long-Horizon Household Manipulation

## Overview

Fetch follows natural-language instructions in an Isaac Sim home. Its locally deployed planner, Qwen3-VL-8B-Instruct, uses first-person RGB images, spatial memory, and a skill handbook to select, combine, and refine skill programs for household mobile manipulation.

## Demo

[![Watch the original household demo](media/household-showcase-preview.gif)](media/household-showcase.mp4)

Two cameras follow one continuous run from an earlier version of the project. Fetch puts an apple in a drawer, folds a T-shirt in the bedroom, and returns to the living room.

## How It Works

1. Qwen reads the instruction, camera images, and spatial memory to choose a skill or compose a sequence. Fetch executes it using RGB-D, LiDAR, and joint feedback, then updates its memory.
2. When a new task fails, Qwen uses the execution feedback to revise its program. After a configurable number of failed attempts, Astra can teach a skill in simulation. The teacher can optionally inspect simulator state. Deployed skills use onboard observations.
3. The system checks the physical outcome from independent starting positions. Skills that pass are added to the handbook with instructions for when to use them. Qwen can then reuse them locally with its weights frozen. [Method and code](Agent_doc/Code_of_algorithm.md)

## Verified Tasks

- Carry a bottle from the kitchen to the bedroom desk and leave it standing on the desk.
- Pick up a discarded carton from the floor and place it in the wastebasket.
- Bring the kitchen bottle to the living room and hold it for the user.
- Open the kitchen drawer, then close it.
- From the living room, report whether the bottle was last seen on the bedroom desk or on the floor.
- Inspect the bedroom desk, visit the living room, and guide the user back to the same desk.
- Check the bedroom bottle and leave it in place if it is already on the desk.
- Fold a T-shirt on the bedroom bed and release it.

## How to Run

On a simulation host with the assets, model weights, and dependencies installed, start an interactive session to give Fetch successive instructions in the same home.

```bash
HOUSE_SCENARIO=shirt ./robotctl start
./robotctl session
./robotctl stop
```

Use the following commands to check bottle delivery or practice a new instruction.

```bash
./robotctl check-tasks --task delivery
./robotctl practice --task "Fold the T-shirt, then wait in the living room." --scenario shirt
```

Run `./robotctl check-tasks` for the full suite. New physical outcomes need a matching scene and an independent success check. [Setup and training guide](Agent_doc/Run_and_reproduce.md)

## Acknowledgments

This project builds on [Fast-LIO2](https://github.com/emNavi/Fast-LIO2), [SC-A-LOAM](https://github.com/gisbi-kim/SC-A-LOAM), [EGO-Planner](https://github.com/JackJu-HIT/Ego-Planner-2D-ROS2), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [SAM 2](https://github.com/facebookresearch/sam2), [GraspNet](https://github.com/graspnet/graspnet-baseline), [DovSG](https://github.com/BJHYZJ/DovSG), and [Qwen](https://github.com/QwenLM/Qwen3-VL).
