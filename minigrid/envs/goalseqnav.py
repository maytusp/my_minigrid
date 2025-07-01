from __future__ import annotations

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Ball, Box, Key
from minigrid.minigrid_env import MiniGridEnv

import numpy as np

class GoalSequenceNavigationEnv(MiniGridEnv):
    """
    ## Description

    This environment is a room with colored objects. The agent
    receives a textual (mission) string as input, telling it which colored object to go
    to, (eg: "go to the red key"). It receives a positive reward for performing
    the `done` action next to the correct object, as indicated in the mission
    string.

    ## Mission Space

    "go to the {color} {obj_type}"

    {color} is the color of the object. Can be "red", "green", "blue", "purple",
    "yellow" or "grey".
    {obj_type} is the type of the object. Can be "key", "ball", "box".

    ## Action Space

    | Num | Name         | Action               |
    |-----|--------------|----------------------|
    | 0   | left         | Turn left            |
    | 1   | right        | Turn right           |
    | 2   | forward      | Move forward         |
    | 3   | pickup       | Unused               |
    | 4   | drop         | Unused               |
    | 5   | toggle       | Unused               |
    | 6   | done         | Done completing task |

    ## Observation Encoding

    - Each tile is encoded as a 3 dimensional tuple:
        `(OBJECT_IDX, COLOR_IDX, STATE)`
    - `OBJECT_TO_IDX` and `COLOR_TO_IDX` mapping can be found in
        [minigrid/core/constants.py](minigrid/core/constants.py)
    - `STATE` refers to the door state with 0=open, 1=closed and 2=locked

    ## Rewards

    A reward of '1 - 0.9 * (step_count / max_steps)' is given for success, and '0' for failure.

    ## Termination

    The episode ends if any one of the following conditions is met:

    1. The agent stands next the correct door performing the `done` action.
    2. Timeout (see `max_steps`).

    ## Registered Configurations

    - `MiniGrid-GoToObject-6x6-N2-v0`
    - `MiniGrid-GoToObject-8x8-N2-v0`

    """

    def __init__(self, size=7, numObjs=3, max_steps: int | None = None, **kwargs):
        self.numObjs = numObjs
        self.size = size
        # Types of objects to be generated
        self.tasks = {
            1: ["key", "ball", "box"],
            2: ["key", "box", "ball"],
            3: ["ball", "box", "key"],
            4: ["ball", "key", "box"],
            5: ["box", "ball", "key"],
            6: ["box", "key", "ball"],
        }
        self.task_idx = [i for i in self.tasks.keys()]
        self.obj_types = ["key", "ball", "box"]

        mission_space = MissionSpace(
            mission_func=self._gen_mission,
            ordered_placeholders=[COLOR_NAMES, self.obj_types],
        )

        if max_steps is None:
            max_steps = 5 * size**2

        super().__init__(
            mission_space=mission_space,
            width=size,
            height=size,
            # Set this to True for maximum speed
            see_through_walls=True,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission(color: str, obj_type: str):
        return f"go to the {color} {obj_type}"

    def _get_sequence_from_class(self, goal_class: int):

        return self.tasks[goal_class]

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)

        # Generate the surrounding walls
        self.grid.wall_rect(0, 0, width, height)

        # Types and colors of objects we can generate
        types = ["key", "ball", "box"]
        colors = ["red", "green", "blue"]
        objs = []
        objPos = []

        # Until we have generated all the objects
        while len(objs) < self.numObjs:
            # objType = self._rand_elem(types)
            objType = types[len(objs)]
            objColor = colors[len(objs)] # self._rand_elem(COLOR_NAMES)

            # If this object already exists, try again
            if (objType, objColor) in objs:
                continue

            if objType == "key":
                obj = Key(objColor)
            elif objType == "ball":
                obj = Ball(objColor)
            elif objType == "box":
                obj = Box(objColor)
            else:
                raise ValueError(
                    "{} object type given. Object type can only be of values key, ball and box.".format(
                        objType
                    )
                )

            pos = self.place_obj(obj)
            objs.append((objType, objColor))
            objPos.append(pos)

        # Randomize the agent start position and orientation
        self.place_agent()

        # Choose a random object to be picked up
        objIdx = self._rand_int(0, len(objs))

        self.object_map = {(typ, col): pos for (typ, col), pos in zip(objs, objPos)}
        self.mission = f"go to and pick up the objects in order: {', '.join(self.goal_sequence)}"
        # print(self.mission)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        self.current_step_in_sequence = 0
        self.goal_class = int(np.random.choice(self.task_idx, size=1))
        self.goal_sequence = self._get_sequence_from_class(self.goal_class)
        obs, _ = super().reset()
        return obs, {}

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        ax, ay = self.agent_pos
        current_goal_type = self.goal_sequence[self.current_step_in_sequence]
        # print(f"current_goal_type {current_goal_type}")
        # # Check action done to validate current object
        # if action == self.actions.done:
        #     print("done action")
        if action == self.actions.done and self.current_step_in_sequence < len(self.goal_sequence):
            # current_goal_type = self.goal_sequence[self.current_step_in_sequence]
            
            for (obj_type, obj_color), (ox, oy) in self.object_map.items():
                if obj_type == current_goal_type:
                    if (ax == ox and abs(ay - oy) == 1) or (ay == oy and abs(ax - ox) == 1):
                        # Correct object interacted with
                        self.current_step_in_sequence += 1
                        if self.current_step_in_sequence == len(self.goal_sequence):
                            reward = self._reward()
                            terminated = True
                        break

        return obs, reward, terminated, truncated, info
