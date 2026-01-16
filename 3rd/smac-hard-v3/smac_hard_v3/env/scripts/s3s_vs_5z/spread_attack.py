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
                
        if distance_to(center(zealots), center(enemy_stalkers)) > 8:
            # Engage
            for zealot in zealots:
                actions.append(move(zealot, (9, 16)))
        else:
            for zealot in zealots:
                target = nearest_n_units(zealot, enemy_stalkers, 1)[0]
                offset_angle = random.uniform(-0.2, 0.2)
                offset_vector = (math.cos(offset_angle) * 0.5, math.sin(offset_angle) * 0.5)
                attack_point = (target.pos.x + offset_vector[0], target.pos.y + offset_vector[1])

                if distance_to(zealot, attack_point) > 1.5:
                    actions.append(move(zealot, attack_point))
                else:
                    actions.append(attack(zealot, target, visible_matrix))
        
        return actions