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

        enemy_center = center(enemy_stalkers)
        enemy_base = (9, 16)
        agent_base = (32, 16)

        front_group = zealots[: len(zealots)// 2]
        flank_group = zealots[len(zealots)//2 : ]

        for zealot in front_group:
            target = nearest_n_units(zealot, enemy_stalkers, 1)[0]
            if distance_to(target, zealot) > 2:
                move_point = toward(target, agent_base, -2)
                actions.append(move(zealot, move_point))
            else:
                actions.append(attack(zealot, target, visible_matrix))

        for zealot in flank_group:
            target = nearest_n_units(zealot, enemy_stalkers, 1)[0]

            offset_dir = [-(enemy_center[1] - zealot.pos.y), enemy_center[0] - zealot.pos.x]
            offset_length = math.sqrt(offset_dir[0]**2 + offset_dir[1] **2)

            offset_dir[0] /= max(1e-6, offset_length)
            offset_dir[1] /= max(1e-6, offset_length)

            flank_position = (enemy_center[0] + offset_dir[0] * 4.0, enemy_center[1] + offset_dir[1] * 4.0 )

            if distance_to(zealot, enemy_center) > 6.0:
                actions.append(move(zealot, flank_position))
            else:
                actions.append(attack(zealot, target, visible_matrix))

        
        return actions