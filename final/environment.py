import numpy as np
from agent import Agent

LEFT = (-1, 0)
RIGHT = (1, 0)
UP = (0, -1)
DOWN = (0, 1)

def move(agent:Agent, direction:tuple):
    new_position = tuple(np.add(agent.position, direction))
    
    if not direction in (LEFT, RIGHT, UP, DOWN):
        raise ValueError("invalid direction provided")

    if (np.all(new_position < 0) or np.all(new_position >= agent.map.shape)):
        raise ValueError("new position is out of bounds")

    if agent.map[direction.y + agent.position.y][direction.x + agent.position.x]:
        raise ValueError("direction is obstructed")
    
    distance = np.linalg.norm(agent.goal - agent.position)
    new_distance = np.linalg.norm(agent.goal - new_position)
    
    reward = new_distance - distance
    new_agent = Agent(agent.map, new_position, agent.goal)
    
    return new_agent