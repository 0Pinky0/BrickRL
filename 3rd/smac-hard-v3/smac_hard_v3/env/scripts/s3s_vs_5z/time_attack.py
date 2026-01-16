import math
import random
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name
        self.retreat_point = random.choice([(32, 32), (32, 0)])

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):

        actions = []
        # Change from dict to list
        agents = [agent for _, agent in agents.items() if agent.health != 0]
        
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]
        if not agents or not enemies:
            return []
        sorted_agents = sorted(agents, key=lambda x:x.tag)
        
        
        if len(sorted_agents) == 1:
            time_agent = sorted_agents[0]
            agents = []
        else:
            time_agent = sorted_agents[0]
            agents = sorted_agents[1:]
            
        actions.append(move(time_agent, self.retreat_point))
        for a in agents:
            closest_enemy = nearest_n_units(a, enemies, 1)[0]
            if closest_enemy:
                actions.append(attack(a, closest_enemy, visible_matrix))
            else:
                actions.append(attack(a, (9, 16), visible_matrix))
        
        return actions