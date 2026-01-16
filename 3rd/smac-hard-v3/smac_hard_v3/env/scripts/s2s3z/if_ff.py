import math
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name
        self.init = True
        self.init_center = None

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):

        actions = []
        # Change from dict to list
        agents = [agent for _, agent in agents.items() if agent.health != 0]
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]
        if not agents or not enemies:
            return []
        stalkers = [unit for unit in agents if unit.unit_type==UnitTypeId.STALKER.value]
        zealots = [unit for unit in agents if unit.unit_type==UnitTypeId.ZEALOT.value]

        enemy_zealots = sorted([unit for unit in enemies if unit.unit_type==UnitTypeId.STALKER.value], key=lambda u:u.tag)
        enemy_stalkers = sorted([unit for unit in enemies if unit.unit_type==UnitTypeId.STALKER.value], key=lambda u:u.tag)

        if self.init:
            self.init = False
            self.init_center = center(agents)

        if iteration < 5:
            for i, s in enumerate(stalkers):
                # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                actions.append(move(s, (self.init_center[0]+1, self.init_center[1] + (i-len(stalkers)/2))))
            for i, s in enumerate(zealots):
                # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                actions.append(move(s, (self.init_center[0], self.init_center[1] + (i-len(zealots)/2))))
        else:
            nearest = nearest_n_units(center(agents), enemies, 1)[0]
            if nearest:
                if distance_to(nearest, center(agents)) > 7:
                    for i, s in enumerate(stalkers):
                        # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                        actions.append(move(s, (self.init_center[0]+1, self.init_center[1] + (i-len(stalkers)/2))))
                    for i, s in enumerate(zealots):
                        # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                        actions.append(move(s, (self.init_center[0], self.init_center[1] + (i-len(zealots)/2))))
                else:
                    for i, m in enumerate(agents):
                        # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                        actions.append(attack(m, nearest, visible_matrix))
        
        return actions

