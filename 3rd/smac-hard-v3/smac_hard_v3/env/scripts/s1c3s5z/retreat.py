import math
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *

from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name
        self.retreat_points = [(29, 25), (29, 7)]

    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):

        self.actions = []
        # Change from dict to list
        agents = [agent for _, agent in agents.items() if agent.health != 0]
        enemies = [enemy for _, enemy in enemies.items() if enemy.health != 0]

        stalkers = [unit for unit in agents if unit.unit_type==UnitTypeId.STALKER.value]
        zealots = [unit for unit in agents if unit.unit_type==UnitTypeId.ZEALOT.value]
        colossi = [unit for unit in agents if unit.unit_type==UnitTypeId.COLOSSUS.value]


        if not agents or not enemies:
            return []
                

        if iteration < 10:
            self.wedge_form(zealots, stalkers, colossi[0])
        else:

            nearest = nearest_n_units(center(agents), enemies, 1)[0]
            for i, m in enumerate(agents):
                if m.health / m.health_max >=0.2:
                    self.actions.append(attack(m, nearest, visible_matrix))
                else:
                    self.actions.append(move(m, self.retreat_points[i % len(self.retreat_points)]))
        
        return self.actions
    

    def wedge_form(self, zealots, stalkers, col):
        """Before combat, form a wedge shape:
           Z
         Z   Z
        S S S S S
              C
        """

        # Zealots form the tip
        z_targets = [(22, 16), (22.5, 16.8), (22.5, 15.2), (23, 17.2), (23, 14.8), (23, 16)]


        for idx, z in enumerate(zealots):
            pos = z_targets[idx]
            self.actions.append(move(z, pos))
            
        # Stalkers spread in an arc behind zealots
        s_targets = [(23.5, 17.2), (23.5, 16), (23.5, 14.8)]
        for idx, s in enumerate(stalkers):
            pos = s_targets[idx]
            self.actions.append(move(s, pos))


        # Colossus at back-center
        if col:
            self.actions.append(move(col, (24, 16)))

