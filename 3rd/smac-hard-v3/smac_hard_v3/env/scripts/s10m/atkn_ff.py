import math
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name
        self.agents_per_group = 8

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):
        groups = []
        actions = []
        # Change from dict to list
        agents = [agent for _, agent in agents.items() if agent.health != 0]
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]
        if not agents or not enemies:
            return []
        group_index = 0
        while True:
            end_index = group_index + self.agents_per_group if group_index + self.agents_per_group < len(agents) else len(agents)
            groups.append(agents[group_index: end_index])
            group_index = end_index
            if end_index == len(agents):
                break

        for idx, group in enumerate(groups):
            closest_enemy = nearest_n_units(center(group), enemies, 1)[0]
            for a in group:
                if closest_enemy:
                    actions.append(attack(a, closest_enemy, visible_matrix))
                else:
                    actions.append(attack(a, (9, 16), visible_matrix)) 
                    
        return actions

