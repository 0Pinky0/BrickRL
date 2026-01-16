import math
import pdb
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):

        actions = []
        
        # Change from dict to list
        agents = [agent for _, agent in agents.items() if agent.health != 0]
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]

        if not agents or not enemies:
            return []

        for agent in agents:
            weakest_enemy = min(enemies, key=lambda e: (e.health + e.shield) / (e.health_max + e.shield_max))    
            actions.append(attack(agent, weakest_enemy, visible_matrix))                 
        
        return actions


