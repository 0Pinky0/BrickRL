import math
import random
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

        zealots = sorted([unit for unit in agents if unit.unit_type==UnitTypeId.ZEALOT.value], key=lambda u:u.tag)
        enemy_stalkers = sorted([unit for unit in enemies if unit.unit_type==UnitTypeId.STALKER.value], key=lambda u:u.tag)


        start_location = (32, 32)

        target_stalker = sorted(enemies, key=lambda e: e.health + e.shield)[0]
        enemy_center = center(enemies)
        
        front_wave = zealots[:3]
        rear_wave = zealots[3:]

        for zealot in front_wave:
            # If health low, retreat temporarily
            if zealot.health/zealot.health_max < 0.4:
                retreat_point = toward(zealot, start_location, 3)
                if zealot.shield/zealot.shield_max < 0.1:
                    actions.append(move(zealot, retreat_point))
                elif zealot.shield/zealot.shield_max > 0.6:
                    actions.append(attack(zealot, target_stalker, visible_matrix))
                else:
                    if distance_to(zealot, target_stalker) < 6:
                        actions.append(attack(zealot, target_stalker, visible_matrix))
                    else:
                        actions.append(move(zealot, retreat_point))
            else:   
                # Move or attack the weakest stalker
                if distance_to(zealot, target_stalker) > 1.3:
                    actions.append(move(zealot, target_stalker))
                else:
                    actions.append(attack(zealot, target_stalker, visible_matrix))

        # --- REAR WAVE: wait and flank slightly ---
        for zealot in rear_wave:
            offset = (random.uniform(-1.5, 1.5), random.uniform(-1.5, 1.5))
            target_dir = toward(offset, start_location, -1)
            flank_position = (enemy_center[0]+target_dir[0], enemy_center[1]+target_dir[1])

            # If close enough or enemy engaged, charge in
            if distance_to(zealot, enemy_center) < 6 or iteration % 30 > 15:
                actions.append(attack(zealot, target_stalker, visible_matrix))
            else:
                actions.append(move(zealot, flank_position))


        return actions