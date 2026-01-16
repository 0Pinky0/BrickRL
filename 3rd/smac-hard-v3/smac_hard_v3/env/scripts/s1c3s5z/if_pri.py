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

        enemy_start = (9, 16)
        self.start_location = (23, 16)
        defense_line = (21, 16)   # Slightly in front of your army
        stalker_line = (22.5, 16)
        colossus_line = (23.5, 16)

        if iteration < 10:
            # init forming
            for z in zealots:
                if distance_to(z, defense_line) > 0.5:
                    self.actions.append(move(z, defense_line))
            
            for s in stalkers:
                if distance_to(s, stalker_line) > 0.5:
                    self.actions.append(move(s, stalker_line))

            for c in colossi:
                if distance_to(c, colossus_line) > 0.5:
                    self.actions.append(move(c, colossus_line))

            return self.actions

        if enemy_units:
        
            self.micro_zealots(zealots, enemy_units, visible_matrix)
            self.micro_stalkers(stalkers, enemy_units, visible_matrix)
            self.micro_colossus(colossi, enemy_units, visible_matrix)

        return self.actions



    def micro_zealots(self, zealots, enemy_units, visible_matrix):
        """Zealots hold the frontline and stick onto the nearest enemy."""
        if not zealots:
            return

        for z in zealots:
            target = nearest_n_units(z, enemy_units, 1)[0]
            if not target:
                continue
            if distance_to(z, target) > 1.3:
                self.actions.append(attack(z, target, visible_matrix))
            else:
                self.actions.append(move(z, z))


    def micro_stalkers(self, stalkers, enemy_units, visible_matrix):
        """Stalkers prioritize kiting and focus firing enemy Stalkers → Colossus → Zealots."""

        if not stalkers:
            return

        # Target priorities
        prio = self.enemy_stalkers
        if not prio:
            prio = self.enemy_colossi
        if not prio:
            prio = self.enemy_zealots
        if not prio:
            return

        target = nearest_n_units(center(stalkers), prio, 1)[0]
        if not target:
            return

        for s in stalkers:
            # Kite if shields low
            if s.shield < 20 and s.weapon_cooldown > 0:
                retreat_pos = toward(s, self.start_location, 3)
                self.actions.append(move(s, retreat_pos))
                continue

            # Attack normally
            if s.weapon_cooldown == 0:
                self.actions.append(attack(s, target, visible_matrix))
            else:
                # Step back to avoid damage (simple kite)
                back = toward(s, self.start_location, 1)
                self.actions.append(move(s, back))


    def micro_colossus(self, colossi, enemy_units, visible_matrix):
        """Colossus stays back, kites melee, shoots from maximum range."""
        if not colossi:
            return
        colossus = colossi[0]

        # Keep max distance
        closest = nearest_n_units(colossus, enemy_units, 1)[0]


        # If melee too close → step back
        if closest.unit_type == UnitTypeId.ZEALOT.value and distance_to(colossus, closest) < 4:
            retreat = toward(colossus, self.start_location, 2)
            self.actions.append(move(colossus, retreat))
            return

        # Attack best target
        prio = self.enemy_stalkers
        if not prio:
            prio = self.enemy_colossi
        if not prio:
            prio = self.enemy_zealots
        if not prio:
            return

        target = nearest_n_units(colossus, prio, 1)[0]
        self.actions.append(attack(colossus, target, visible_matrix))
