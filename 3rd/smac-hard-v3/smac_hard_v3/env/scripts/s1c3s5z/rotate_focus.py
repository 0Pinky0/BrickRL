import math
from ..utils.distance_api import *
from ..utils.actions_api import *
from ..utils.units_api import *
from ..unit_typeid import UnitTypeId

class DecisionTreeScript():

    def __init__(self, map_name):
        
        self.map_name = map_name


    def script(self, agents, enemies, agent_ability, visible_matrix, iteration):


        self.actions = []

        units = [agent for _, agent in agents.items() if agent.health != 0]
        enemy_units = [enemy for _, enemy in enemies.items() if enemy.health != 0]

        
        stalkers = [unit for unit in units if unit.unit_type==UnitTypeId.STALKER.value]
        zealots = [unit for unit in units if unit.unit_type==UnitTypeId.ZEALOT.value]
        colossi = [unit for unit in units if unit.unit_type==UnitTypeId.COLOSSUS.value]


        self.enemy_stalkers = [enemy for enemy in enemy_units if enemy.unit_type==UnitTypeId.STALKER.value]
        self.enemy_zealots = [enemy for enemy in enemy_units if enemy.unit_type==UnitTypeId.ZEALOT.value]
        self.enemy_colossi = [enemy for enemy in enemy_units if enemy.unit_type==UnitTypeId.COLOSSUS.value]

        if not units or not enemy_units:
            return []

        start_location = (23, 16)
        pivot = (23, 16)

        if iteration <= 10:
            self.wedge_form(zealots, stalkers, colossi[0], pivot)
            return self.actions
        
        
        self.micro_zealots(zealots, enemy_units, pivot, visible_matrix)
        self.micro_stalkers(stalkers, enemy_units, pivot, visible_matrix)
        if colossi:
            self.micro_colossus(colossi[0], enemy_units, pivot, visible_matrix)
        
        return self.actions



    def wedge_form(self, zealots, stalkers, col, pivot):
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

    def micro_zealots(self, zealots, enemies, pivot, visible_matrix):
        """Zealots rush enemy stalkers first, rotate if surrounded."""
        if not zealots:
            return

        # Priority target: enemy stalkers → enemy colossus → enemy zealots
        prio = self.enemy_stalkers
        if not prio:
            prio = self.enemy_colossi
        if not prio:
            prio = self.enemy_zealots

        target = nearest_n_units(center(zealots), prio, 1)[0]
        
        if target:

            for z in zealots:
                # If too many enemies nearby → rotate clockwise around pivot
                nearby = closer_than(z, enemies, 2.3)
                
                if len(nearby) >= 3:

                    rotated = self.rotate_point((z.pos.x, z.pos.y), pivot, 18)  # rotate 18 degrees
                    self.actions.append(move(z, rotated))
                    
                else:
                    self.actions.append(attack(z, target, visible_matrix))



    def micro_stalkers(self, stalkers, enemies, pivot, visible_matrix):
        """Stalkers focus enemy Colossus first, spread to avoid splash, rotate under pressure."""
        if not stalkers:
            return

        # Always target enemy colossus first
        prio = self.enemy_colossi
        if not prio:
            prio = self.enemy_stalkers
        if not prio:
            prio = self.enemy_zealots

        target = nearest_n_units(center(stalkers), prio, 1)[0]

        if target:
            for s in stalkers:
                # Under pressure from Zealots → rotate clockwise
                melee_near = closer_than(s, self.enemy_zealots, 2.5)
                if len(melee_near) >= 2:
                    rotated = self.rotate_point((s.pos.x, s.pos.y), pivot, 12)
                    self.actions.append(move(s, rotated))
                    continue

                # Normal attack
                if s.weapon_cooldown == 0:
                    self.actions.append(attack(s, target, visible_matrix))
                else:
                    # Slight side-step while cooling down
                    sidestep = self.rotate_point((s.pos.x, s.pos.y), pivot, 6)
                    self.actions.append(move(s, sidestep))


    def micro_colossus(self, col, enemies, pivot, visible_matrix):
        """Colossus orbits clockwise to avoid enemy colossus LOS and maintain firing angle."""

        closest = nearest_n_units(col, enemies, 1)[0]

        # If enemy zealots close → rotate more aggressively
        if closest.unit_type == UnitTypeId.ZEALOT.value and distance_to(col, closest) < 5:
            new_pos = self.rotate_point((col.pos.x, col.pos.y), pivot, 20)
            self.actions.append(move(col, new_pos))
            self.actions.append(move(col, new_pos))

        # Prioritize firing on enemy stalker clusters
        prio = self.enemy_stalkers
        if not prio:
            prio = self.enemy_zealots
        if not prio:
            prio = self.enemy_colossi

        target = nearest_n_units(col, prio, 1)[0]
        self.actions.append(attack(col, target, visible_matrix))


    def rotate_point(self, p, pivot, degrees):
        """Rotate a point around a pivot by X degrees clockwise."""
        angle = math.radians(degrees)
        ox, oy = pivot[0], pivot[1]
        px, py = p[0], p[1]

        qx = ox + math.cos(angle) * (px - ox) + math.sin(angle) * (py - oy)
        qy = oy - math.sin(angle) * (px - ox) + math.cos(angle) * (py - oy)

        return (qx, qy)
