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

        col = colossi[0] if colossi else None

        # ---- INITIAL PIVOT POINT ----
        lure_point = (25, 16)  # fallback lure location
        split_left = (21, 18)
        split_right = (21, 14)
        collapse_center = (20, 16)

        # ---- NO ENEMY VISIBLE: PREPARE TO LURE ----
        if iteration <= 10:
            self.form_initial_line(zealots, stalkers, col, lure_point)
            return

        # ---- PHASE 1: LURE ----
        enemy_center = center(enemy_units)
        if distance_to(enemy_center, (23, 16)) < 10:
            self.lure_backward(zealots, stalkers, col, lure_point)
            return

        # ---- PHASE 2: SPLIT ----
        self.split_wings(zealots, stalkers, col, split_left, split_right)

        # ---- PHASE 3: COLLAPSE ----
        self.collapse_attack(zealots, stalkers, col, enemies, collapse_center, visible_matrix)

        return self.actions


    # ================================
    # Phase 0: Initial form-up
    # ================================
    def form_initial_line(self, zealots, stalkers, col, lure_point):
        """Form a horizontal line before luring the enemy."""
        # Zealots form front line
        for i, z in enumerate(zealots):
            pos = (lure_point[0], lure_point[1]-2+i )
            if distance_to(z, pos) > 0.3:
                self.actions.append(move(z, pos))

        # Stalkers form second line
        for i, s in enumerate(stalkers):
            pos = (lure_point[0]+1, lure_point[1]-2 + i * 1.2)
            if distance_to(s, pos) > 0.3:
                self.actions.append(move(s, pos))

        # Colossus behind
        if col:
            cpos = (lure_point[0]+2, lure_point[1])
            if distance_to(col, cpos) > 0.3:
                self.actions.append(move(col, cpos))


    # ================================
    # Phase 1: Lure backward
    # ================================
    def lure_backward(self, zealots, stalkers, col, lure_point):
        """Step backward to separate enemy zealots from their ranged units."""
        for z in zealots:
            self.actions.append(move(z, (lure_point[0]+1, lure_point[1])))
        for s in stalkers:
            self.actions.append(move(s, (lure_point[0]+2, lure_point[1])))
        if col:
            self.actions.append(move(col, (lure_point[0]+3, lure_point[1])))

    # ================================
    # Phase 2: Split into two wings
    # ================================
    def split_wings(self, zealots, stalkers, col, split_left, split_right):
        """Split army into two halves for a pincer movement."""
        zealots_sorted = sorted(zealots, key=lambda z: z.tag)
        stalkers_sorted = sorted(stalkers, key=lambda s: s.tag)

        # Left wing: 2 Zealots + 1 Stalker
        left_zealots = zealots_sorted[:2]
        left_stalkers = stalkers_sorted[:1]

        # Right wing: rest + Colossus
        right_zealots = zealots_sorted[2:]
        right_stalkers = stalkers_sorted[1:]

        # Move units
        for z in left_zealots:
            self.actions.append(move(z, split_left))
        for s in left_stalkers:
            self.actions.append(move(s, (split_left[0] - 1, split_left[1])))

        for z in right_zealots:
            self.actions.append(move(z, split_right))
        for s in right_stalkers:
            self.actions.append(move(s, (split_right[0] - 1, split_right[1])))

        if col:
            self.actions.append(move(col, (split_right[0]-1, split_right[1])))

    # ================================
    # Phase 3: Collapse on enemies
    # ================================
    def collapse_attack(self, zealots, stalkers, col, enemies, collapse_center, visible_matrix):
        """Converge both wings onto the enemy core."""
        if not enemies:
            return

        # Target priorities
        prio_col = self.enemy_colossi
        prio_stalker = self.enemy_stalkers
        prio_zealot = self.enemy_zealots

        # Collapse center
        for z in zealots:
            if prio_stalker:

                self.actions.append(attack(z, nearest_n_units(z, prio_stalker, 1)[0], visible_matrix=visible_matrix))
            else:
                self.actions.append(attack(z, collapse_center, visible_matrix))

        for s in stalkers:
            if prio_col:
                self.actions.append(attack(s, nearest_n_units(s, prio_col, 1)[0], visible_matrix))

            elif prio_stalker:
                self.actions.append(attack(s, nearest_n_units(s, prio_stalker, 1)[0], visible_matrix))
            else:
                self.actions.append(attack(s, nearest_n_units(s, prio_zealot, 1)[0] if prio_zealot else collapse_center, visible_matrix))

        if col:
            if prio_stalker:
                self.actions.append(attack(col, center(prio_stalker), visible_matrix))
            else:
                self.actions.append(attack(col, center(prio_col) if prio_col else collapse_center, visible_matrix))









                