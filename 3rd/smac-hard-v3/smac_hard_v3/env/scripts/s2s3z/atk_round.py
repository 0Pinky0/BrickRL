import math
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

MOVE_AMOUNT = 2
SHOOT_RANGE = 6

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name
        self.target = None

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):
        
        # Change from dict to list
        agents = [agent for _, agent in agents.items() if agent.health != 0]
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]

        self.actions_list = []


        stalkers = [unit for unit in agents if unit.unit_type==UnitTypeId.STALKER.value]
        zealots = [unit for unit in agents if unit.unit_type==UnitTypeId.ZEALOT.value]

        enemy_zealots = sorted([unit for unit in enemies if unit.unit_type==UnitTypeId.STALKER.value], key=lambda u:u.tag)
        enemy_stalkers = sorted([unit for unit in enemies if unit.unit_type==UnitTypeId.STALKER.value], key=lambda u:u.tag)

        

        if self.target == None or self.target != farthest_enemy:

            enemy_center = center(enemies)
            if enemy_zealots:
                farthest_enemy = nearest_n_units(enemy_center, enemy_zealots, len(enemy_zealots))[-1]
            elif enemy_stalkers:
                farthest_enemy = nearest_n_units(enemy_center, enemy_stalkers, len(enemy_stalkers))[-1]
            else:
                farthest_enemy = nearest_n_units(center(agents), enemies, 1)[0]

            target_positions = [(farthest_enemy.pos.x-1, farthest_enemy.pos.y),
                                (farthest_enemy.pos.x+1, farthest_enemy.pos.y),
                                (farthest_enemy.pos.x, farthest_enemy.pos.y-1),
                                (farthest_enemy.pos.x, farthest_enemy.pos.y+1),]

        for i, zealot in enumerate(zealots):
            self.actions_list.append(attack(zealot, target_positions[i % 4], visible_matrix))
        
        for i, stalker in enumerate(stalkers):
            self.actions_list.append(attack(stalker, farthest_enemy, visible_matrix))



        return self.actions_list

