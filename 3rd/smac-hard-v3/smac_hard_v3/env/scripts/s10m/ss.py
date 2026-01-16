import math
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):

        self.init = True
        self.map_name = map_name
        self.engage = True

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):
        

        self.actions_list = []

        marines = [agent for _, agent in agents.items() if agent.health != 0]
        enemy_marines = [enemy for _, enemy in enemies.items() if enemy.health != 0]

        if not marines or not enemy_marines:
            return []

        
        if self.init:
            self.pre_health = {}
            self.cur_health = {}
            for m in marines:
                self.pre_health[m.tag] = 1
                self.cur_health[m.tag] = 1
            self.init = False

        if not marines or not enemy_marines:
            return []
        
        for m in marines:
            self.cur_health[m.tag] = m.health/m.health_max

        # Form marines according to a line on (25, 16) through 5 iterations
        if iteration < 5:
            for i, m in enumerate(marines):
                # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                self.actions_list.append(move(m, (25, 16+0.5 * (i-len(marines)/2))))
        else:
            self.engage = False
            target = nearest_n_units(center(marines), enemy_marines, 1)[0]
            
            for i, m in enumerate(marines):

                if self.pre_health[m.tag] != self.cur_health[m.tag] and m.health/m.health_max < 0.2:
                    self.actions_list.append(move(m, (m.pos.x+1, m.pos.y)))
                else:
                    # marine.attack(target)
                    self.actions_list.append(attack(m, target, visible_matrix))
            
        for m in marines:
            self.pre_health[m.tag] = self.cur_health[m.tag]

        return self.actions_list

