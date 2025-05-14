import numpy as np

class Agent:
    def __init__(self, map, position = (0,0), goal = (0,0)):
        self.position = np.array(position)
        self.goal = np.array(goal)
        self.map = map
        self.QTable