import math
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
                

        if iteration < 10:
            for i, m in enumerate(agents):
                # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                actions.append(move(m, (25, 16+ 0.5 * (i-len(agents)/2))))
        else:
            nearest = nearest_n_units(center(agents), enemies, 1)[0]
            if nearest:
                if distance_to(nearest, center(agents)) > 7:
                    for i, m in enumerate(agents):
                        # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                        actions.append(move(m, (25, 16+ 0.5 * (i-len(agents)/2))))
                else:
                    for i, m in enumerate(agents):
                        # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                        actions.append(attack(m, nearest, visible_matrix))
        
        return actions

