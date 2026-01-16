import math
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name
        self.init = True
        self.target_dict = {}

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):


        agents = sorted([agent for _, agent in agents.items() if agent.health != 0], key=lambda a: a.tag)
        enemies = sorted([enemy for _, enemy in enemies.items() if enemy.health != 0], key=lambda e: e.tag)

        actions = []
        
        if not agents or not enemies:
            return []
        
        if self.init:
            for i, m in enumerate(agents):
                self.target_dict[m.tag] = enemies[i%len(enemies)]
            self.init = False


        
        
        # Allocate zealots to groups
        for i, a in enumerate(agents):
            target = self.target_dict[a.tag]
            if target.health==0:
                target = nearest_n_units(a, enemies, 1)[0]
                self.target_dict[a.tag] = target

            actions.append(attack(a, target, visible_matrix))

        return actions

