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
        self.init_center = None

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):
        

        self.actions_list = []

        agents = [agent for _, agent in agents.items() if agent.health != 0]
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]
        if not agents or not enemies:
            return []

        
        if self.init:
            self.pre_health = {}
            self.cur_health = {}
            for a in agents:
                self.pre_health[a.tag] = 1
                self.cur_health[a.tag] = 1
            self.init_center = center(agents)
            self.init = False

        
        for a in agents:
            self.cur_health[a.tag] = a.health/a.health_max

        # Form marines according to a line on (25, 16) through 5 iterations
        stalkers = [unit for unit in agents if unit.unit_type==UnitTypeId.STALKER.value]
        zealots = [unit for unit in agents if unit.unit_type==UnitTypeId.ZEALOT.value]

        enemy_zealots = sorted([unit for unit in enemies if unit.unit_type==UnitTypeId.STALKER.value], key=lambda u:u.tag)
        enemy_stalkers = sorted([unit for unit in enemies if unit.unit_type==UnitTypeId.STALKER.value], key=lambda u:u.tag)

        if iteration < 5:
            for i, s in enumerate(stalkers):
                # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                self.actions_list.append(move(s, (self.init_center[0]+1, self.init_center[1] + (i-len(stalkers)/2))))
            for i, s in enumerate(zealots):
                # m.move(self.start_location + (-3, (i-len(marines)/2)*1))
                self.actions_list.append(move(s, (self.init_center[0], self.init_center[1] + (i-len(zealots)/2))))

        else:
            self.engage = False
            target = nearest_n_units(center(agents), enemies, 1)[0]
            
            for i, a in enumerate(agents):

                if self.pre_health[a.tag] != self.cur_health[a.tag] and a.health/a.health_max < 0.3:
                    self.actions_list.append(move(a, (a.pos.x+1, a.pos.y)))
                else:
                    # marine.attack(target)
                    self.actions_list.append(attack(a, target, visible_matrix))
            
        for a in agents:
            self.pre_health[a.tag] = self.cur_health[a.tag]

        return self.actions_list

