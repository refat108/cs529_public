from matplotlib.style import available
import numpy as np
from agent import Agent
from shortestpath import load_map

ACTIONS = { 'down': (0, 1), 'up': (0, -1), 'left': (-1, 0), 'right': (1, 0)}

class Environment:


    def __init__(self, image_path: str = 'map1.bmp', size=(120,120), target = None, starting_position = (0,0)):
        self.image_path = image_path
        self.map = load_map(image_path, size)
        self.states = []
        self.allowed_states = []
        self.start = starting_position
        self.agent_position = starting_position

        for row_idx, row in enumerate(self.map):
            for i, _ in enumerate(row):
                self.states.append((row_idx, i))
                if self.is_allowed_position((row_idx, i)):
                    self.allowed_states.append((row_idx, i))
        self.y_max = size[0] - 1
        self.x_max = size[1] - 1
        # Init to the other end of the map
        # 120, 120, start = (0, 0), target = (119, 119)
        self.target = (size[0] - 1, size[1] - 1) if target is None else target
        
    def reset(self):
        self.agent_position = self.start

    def should_continue(self):
 
        if self.hit_target():
            return False
        return True

    def position_in_bounds(self, position: tuple[int, int]):
        (x, y) = position

        if x > self.x_max or x < 0:
            return False
        if y > self.y_max or y < 0:
            return False
        return True

    def is_allowed_position(self, position: tuple[int, int]):
        (x, y) = position

        return self.map[x, y] == 0
    
    def hit_target(self):
        (a_x, a_y) = self.agent_position
        (t_x, t_y) = self.target
        return a_x == t_x and a_y == t_y
    
    def get_available_actions(self):
        position = self.agent_position

        available_actions = []

        # Basically test every available action to see if the result 
        # is out of bounds or is in an obstacle
        # if not, append to available actions and return
        # this way the agent never leaves the map or hits an obstacle
        for action in ACTIONS.keys():
            (x, y) = position

            x += ACTIONS[action][0]
            y += ACTIONS[action][1]

            if self.position_in_bounds((x, y)) and self.is_allowed_position((x,y)):
                available_actions.append(action)
        return available_actions

    

    def move(self, state: tuple[int, int], action: str):
        (x, y) = state
        print("X,Y", x, y)
        x += ACTIONS[action][0]
        y += ACTIONS[action][1]
        print("X,Y", x, y)
        self.agent_position = (x, y)
        distance = np.sqrt(np.sum(np.subtract(self.agent_position, self.target)**2))
        print("Distance", distance)
        print("TARGET", self.target)
        new_distance = np.linalg.norm(np.subtract())
        print("New Distance", new_distance)
        self.agent_position = (x, y)
        reward = new_distance - distance
        return reward