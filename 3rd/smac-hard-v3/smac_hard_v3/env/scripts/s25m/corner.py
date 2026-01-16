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

        nearest_enemies = sorted(enemies, key=lambda x: distance_to(x, center(agents)))
        nearest = nearest_enemies[0]       
        if distance_to(nearest, center(agents)) > 8:
             for i, m in enumerate(agents):
                # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                actions.append(move(m, (28, 16+ 0.65 * (i-len(agents)/2))))
        else:
            for idx, group in enumerate(groups):
                target = nearest_enemies[idx % len(nearest_enemies)]
                for a in group:
                    if target:
                        actions.append(attack(a, target, visible_matrix))
                    else:
                        actions.append(attack(a, (9, 16), visible_matrix)) 
        
        return actions

