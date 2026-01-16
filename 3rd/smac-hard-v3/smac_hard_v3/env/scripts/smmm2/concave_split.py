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
        self.defense_center = (23, 16)

        
    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):


        units = [agent for _, agent in agents.items() if agent.health != 0]
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]

        marines = sorted([a for a in units if a.unit_type==UnitTypeId.MARINE.value], key=lambda a: a.tag)
        marauders = sorted([a for a in units if a.unit_type==UnitTypeId.MARAUDER.value], key=lambda a: a.tag)
        medivacs = sorted([a for a in units if a.unit_type==UnitTypeId.MEDIVAC.value], key=lambda a: a.tag)

        enemy_marines = sorted([a for a in enemies if a.unit_type==UnitTypeId.MARINE.value], key=lambda a: a.tag)
        enemy_marauders = sorted([a for a in enemies if a.unit_type==UnitTypeId.MARAUDER.value], key=lambda a: a.tag)
        enemy_medivacs = sorted([a for a in enemies if a.unit_type==UnitTypeId.MEDIVAC.value], key=lambda a: a.tag)

        if not units or not enemies:
            return []
        
        actions = []

        if not marines and not marauders:
            # Only Medivac Left
            for m in medivacs:
                actions_list.append(move(m, (32, 32)))
            return actions_list
        
        all_units = marines + marauders
        closest = nearest_n_units(center(all_units), enemies, 1)[0]

        if closest and distance_to(closest, center(all_units)) < 8:
            # Cloest
            def threat_score(u):
                if u.unit_type == UnitTypeId.MARAUDER.value:
                    return 3
                if u.unit_type == UnitTypeId.MARINE.value:
                    return 2
                return 1
            target = sorted(enemies, key=lambda u: (threat_score(u), u.health + u.shield), reverse=True)[0]
            for marine in marines:
                actions.append(attack(marine, target, visible_matrix))

            for mara in marauders:
                forward = toward(mara, self.enemy_start, 1.5)
                actions.append(move(mara, forward))
                actions.append(attack(mara, target, visible_matrix))

            for med in medivacs:
                injured = [u for u in all_units if u.health/u.health_max < 1.0]
                if injured:
                    lowest = min(injured, key=lambda u:u.health/u.health_max)
                    actions.append(heal(med, lowest))
                else:
                    actions.append(move(med, center(all_units)))
        
        else:
            # Concave
            offsets = [-3, -2, -1, 0, 1, 2, 3]
            concave_positions = [
                (toward(self.defense_center, self.enemy_start, -3)[0]+offset, toward(self.defense_center, self.enemy_start, -3)[1])
                for offset in offsets
            ]

            # Assign marines to concave positions
            for i, marine in enumerate(marines):
                assigned = concave_positions[i % len(concave_positions)]
                actions.append(move(marine, assigned))

            # Marauders stay slightly forward
            for mara in marauders:
                forward = toward(self.defense_center, self.enemy_start, -1.3)
                actions.append(move(mara, forward))

            # Medivac stays behind center
            for med in medivacs:
                target_pos = toward(self.defense_center, self.enemy_start, -4)
                actions.append(move(med, target_pos))

                
        return actions