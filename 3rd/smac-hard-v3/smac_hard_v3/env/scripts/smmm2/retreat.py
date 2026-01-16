import math
import random
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        self.map_name = map_name
        self.enemy_start = (9, 16)
        self.my_start = (23, 16)


        
    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):


        self.units = [agent for _, agent in agents.items() if agent.health != 0]
        self.enemy_units = [enemy for _, enemy in enemies.items() if enemy.health != 0]

        self.marines = sorted([a for a in self.units if a.unit_type==UnitTypeId.MARINE.value], key=lambda a: a.tag)
        self.marauders = sorted([a for a in self.units if a.unit_type==UnitTypeId.MARAUDER.value], key=lambda a: a.tag)
        self.medivacs = sorted([a for a in self.units if a.unit_type==UnitTypeId.MEDIVAC.value], key=lambda a: a.tag)

        self.enemy_marines = sorted([a for a in self.enemy_units if a.unit_type==UnitTypeId.MARINE.value], key=lambda a: a.tag)
        self.enemy_marauders = sorted([a for a in self.enemy_units if a.unit_type==UnitTypeId.MARAUDER.value], key=lambda a: a.tag)
        self.enemy_medivacs = sorted([a for a in self.enemy_units if a.unit_type==UnitTypeId.MEDIVAC.value], key=lambda a: a.tag)

        if not self.units or not self.enemy_units:
            return []
        
        actions_list = []

        if not self.marines and not self.marauders:
            # Only Medivac Left
            for m in self.medivacs:
                actions_list.append(move(m, (32, 32)))
            return actions_list

        for unit in self.marines + self.marauders:
            target = min(self.enemy_units, key=lambda x: x.health+x.shield)
            if unit.health/unit.health_max < 0.35:
                retreat_point = toward(unit, self.my_start, 3)
                actions_list.append(move(unit, retreat_point))
            else:
                actions_list.append(attack(unit, target, visible_matrix))

        for m in self.medivacs:
            injured = [unit for unit in self.marines+self.marauders if unit.health/unit.health_max < 0.8]
            if injured:
                lowest = min(injured, key=lambda u:u. health)
                actions_list.append(heal(m, lowest))
            else:
                actions_list.append(move(m, center(self.marines + self.marauders)))

        return actions_list