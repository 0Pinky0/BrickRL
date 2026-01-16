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
        self.push_started = False

        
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

        all_units = marines + marauders

        if not all_units:
            # Medivac Left
            for m in medivacs:
                actions.append(move(m, (30, 30)))
            return actions

        if iteration > 120 and not self.push_started:
            self.push_started = True
            for unit in all_units:
                actions.append(attack(unit, self.enemy_start, visible_matrix))

        closest = nearest_n_units(center(all_units), enemies, 1)[0]

        if closest and distance_to(closest, center(all_units)) < 8:
            def priority(u):
                if u.unit_type == UnitTypeId.MARAUDER.value:
                    return 3
                if u.unit_type == UnitTypeId.MARINE.value:
                    return 2
                return 1

            target = sorted(enemies, key=lambda e: (priority(e), -(e.health + e.shield)), reverse=True)[0]

            for marine in marines:
                if marine.health/marine.health_max < 0.3:
                    if medivacs:
                        actions.append(move(marine, toward(marine, center(medivacs), 1)))
                    else:
                        actions.append(move(marine, self.my_start))

                else:
                    actions.append(attack(marine, target, visible_matrix))
                    backward = toward(marine, self.my_start, 0.25)
                    actions.append(move(marine, backward))

            for mara in marauders:
                if mara.health/mara.health_max < 0.35:
                    if medivacs:
                        actions.append(move(mara, toward(mara, center(medivacs), 1)))
                    else:
                        actions.append(move(mara, self.my_start))

                else:
                    actions.append(attack(mara, target, visible_matrix))
                    backward = toward(mara, self.my_start, 0.2)
                    actions.append(move(mara, backward))
            
            for med in medivacs:
                injured = [u for u in all_units if u.health/u.health_max < 1.0]
                if injured:
                    lowest = min(injured, key=lambda u:u.health/u.health_max)
                    actions.append(heal(med, lowest))
                else:
                    actions.append(move(med, center(all_units)))
            return actions
        
        else:

            if self.push_started:
                for unit in all_units:
                    actions.append(attack(unit, self.enemy_start, visible_matrix))

                if not all_units and medivacs:
                    retreat_point = [(32, 32), (32, 0)]
                    for i, med in enumerate(medivacs):
                        actions.append(move(med, retreat_point[i % 2]))
                
                if all_units and medivacs:
                    for i, med in enumerate(medivacs):
                        actions.append(move(med, center(all_units)))

            else:
                for unit in all_units:
                    actions.append(move(unit, self.my_start))

                if not all_units and medivacs:
                    retreat_point = [(32, 32), (32, 0)]
                    for i, med in enumerate(medivacs):
                        actions.append(move(med, retreat_point[i % 2]))
                
                if all_units and medivacs:
                    for i, med in enumerate(medivacs):
                        actions.append(move(med, center(all_units)))

        

                
        return actions